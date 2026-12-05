"""End-to-end fine-tuning: LoRA on the backbone, trained jointly with the relevance head.

Each step takes `queries_per_step` training queries, samples a group of
`group_size` BM25 candidates for each (retrieved positives plus hard negatives
from ranks 1..negative_depth), encodes every query-passage pair through the
adapted backbone, and scores the group with the chosen head. With the
candidate head, attention runs across the group in the same forward pass, so
the backbone learns representations that are useful in context.

    loss = listwise softmax CE over the group + bce_weight * per-passage BCE (+ set_weight * [SET] BCE)

Empty pools for the [SET] head are *added* to the batch (an extra negatives-only group for a share
`empty_rate` of the step's queries), so every query keeps its ranking group. With
`empty_teacher_filter`, passages the teacher ensemble finds likely relevant are kept out of empty pools,
since MS MARCO leaves most relevant passages unjudged.

A resume checkpoint (`resume.pt`: adapter, head, optimizer, schedule, sampler and RNG states, best so
far) is written every `ckpt_every` steps; a job stopped by its time limit continues from it when it is
submitted again, and the file is removed when training ends.

The listwise term is what fine-tuned cross-encoder rerankers are usually
trained with; BCE keeps the sigmoid output a per-passage probability.

Output directory (`work/models/ft-<variant>-s<seed>/`):
    adapter.pt   LoRA tensors and their rank/alpha
    best.pt      head checkpoint in the same format as the frozen trainer,
                 plus "adapter" pointing at adapter.pt
`rerank live <best.pt> <splits>` then scores any split end to end.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from rerank.config import Config
from rerank.data import io
from rerank.data.groups import sample_group
from rerank.data.splits import split_spec
from rerank.eval import metrics
from rerank.models.backbone import PairEncoder, load_backbone, make_pair_encoder, pick_device, pick_dtype
from rerank.models.head import Reranker
from rerank.models.lora import DEFAULT_TARGETS, add_lora, load_lora, lora_state_dict
from rerank.train import losses, teacher
from rerank.train.trainer import seed_everything


def score_queries(encoder: PairEncoder, head: Reranker, queries: dict[str, str],
                  candidates: dict[str, list[io.Candidate]], passages: dict[str, str],
                  depth: int, batch_size: int) -> dict[str, list[tuple[str, float]]]:
    """Score each query's pool end to end: encode all pairs, then run the head over the whole pool."""
    head.eval()
    encoder.model.eval()
    run = {}
    with torch.inference_mode():
        for qid, cands in candidates.items():
            cands = cands[:depth]
            if not cands:
                run[qid] = []
                continue
            texts = [passages[c.pid] for c in cands]
            vecs = torch.cat([encoder.pooled([queries[qid]] * len(texts[i:i + batch_size]), texts[i:i + batch_size])
                              for i in range(0, len(texts), batch_size)])
            valid = torch.ones(1, len(cands), dtype=torch.bool, device=vecs.device)
            logits = head.relevance_logits(head(vecs[None], valid))[0].float().cpu().tolist()
            run[qid] = sorted(zip((c.pid for c in cands), logits), key=lambda t: -t[1])
    return run


def finetune(cfg: Config, variant: str = "candidate", seed: int | None = None,
             steps: int | None = None, out_dir: Path | None = None, encoder: PairEncoder | None = None,
             max_train_queries: int | None = None) -> Path:
    f = cfg.finetune
    seed = f.seed if seed is None else seed
    steps = f.steps if steps is None else steps
    seed_everything(seed)
    rng = random.Random(seed)

    if encoder is None:
        bb = cfg.backbone
        device = pick_device()
        dtype = pick_dtype(bb.dtype, device)
        if dtype == torch.float16:
            dtype = torch.bfloat16      # fp16 training without loss scaling is fragile
        if f.full_ft:
            dtype = torch.float32       # full fine-tuning keeps fp32 master weights; compute runs in bf16 (below)
        encoder = make_pair_encoder(bb, device, dtype)
    device = encoder.device
    if f.full_ft:
        encoder.model.requires_grad_(True)
        if device.type == "cuda":
            encoder.amp_dtype = torch.bfloat16
    else:
        add_lora(encoder.model, f.lora_rank, f.lora_alpha, f.lora_dropout,
                 targets=getattr(encoder, "lora_targets", DEFAULT_TARGETS))
    encoder.model.to(device)
    if f.grad_checkpointing:
        kwargs = {"use_reentrant": False}
        if hasattr(encoder.model, "activation_checkpointing_enable"):          # transformers >= 5
            encoder.model.activation_checkpointing_enable(activation_checkpointing_kwargs=kwargs)
        else:
            encoder.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)

    train_spec, val_spec = split_spec(cfg, "train"), split_spec(cfg, "val")
    train_cands = io.read_candidates(cfg.candidates_dir / f"{f.train_split}.tsv")
    inserted = 0
    if f.insert_positives:
        for q, cs in io.read_candidates(cfg.candidates_dir / f"{f.train_split}.inserted.tsv").items():
            pool = train_cands.get(q, [])
            if not any(c.grade >= train_spec.threshold for c in pool):
                train_cands[q] = pool + cs
                inserted += 1
    likely = (teacher.likely_relevant(cfg, f.train_split, f.empty_teacher_max)
              if f.empty_teacher_filter and head_uses_set(variant, cfg) else {})
    dense = io.read_candidates(cfg.candidates_dir / f"{f.train_split}.dense.tsv") if f.dense_negatives else {}
    train_qids = [q for q, cs in train_cands.items() if any(c.grade >= train_spec.threshold for c in cs)]
    if max_train_queries is not None:
        train_qids = train_qids[:max_train_queries]
    val_cands = dict(list(io.read_candidates(cfg.candidates_dir / "val.tsv").items())[: f.eval_queries])
    queries = io.load_queries(cfg.data.queries_train, set(train_qids)) | val_spec.queries()
    val_qrels = {q: j for q, j in val_spec.qrels().items() if q in val_cands}
    passages = io.load_collection(cfg.data.collection_train or cfg.data.collection,   # full collection: same text for course pids
                                  {c.pid for q in train_qids for c in train_cands[q]}
                                  | {c.pid for q in train_qids for c in dense.get(q, [])[: f.negative_depth]}
                                  | {c.pid for cs in val_cands.values() for c in cs[: f.eval_depth]})

    head = Reranker(encoder.hidden_size, variant, cfg.model).to(device)
    head.init_prior(1.0 / f.group_size)
    lora_params = [p for p in encoder.model.parameters() if p.requires_grad]   # LoRA adapters, or every weight
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": f.lr_backbone if f.full_ft else f.lr_lora},
        {"params": head.parameters(), "lr": f.lr_head},
    ], weight_decay=f.weight_decay)
    total = steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / max(f.warmup_steps, 1), max(0.0, (total - s) / max(total - f.warmup_steps, 1))))

    out_dir = out_dir or cfg.models_dir / f"ft-{variant}-s{seed}"
    tag = out_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{tag}] {len(train_qids):,} training queries with a positive ({inserted:,} inserted); "
          f"{sum(p.numel() for p in lora_params) / 1e6:.1f}M {'backbone (full fine-tuning)' if f.full_ft else 'LoRA'} + "
          f"{sum(p.numel() for p in head.parameters()) / 1e6:.2f}M head parameters", flush=True)

    best = {"mrr@10": -math.inf}
    best_head = best_lora = None
    order: list[str] = []
    first, elapsed0 = 1, 0.0
    resume = out_dir / "resume.pt"
    if resume.exists():
        st = torch.load(resume, map_location="cpu", weights_only=False)
        load_trainable(encoder.model, st["lora"], f.full_ft)
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        order, best, best_head, best_lora = st["order"], st["best"], st["best_head"], st["best_lora"]
        rng.setstate(st["rng"])
        np.random.set_state(st["np_rng"])
        torch.set_rng_state(st["torch_rng"])
        if torch.cuda.is_available() and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        first, elapsed0 = st["step"] + 1, st["elapsed"]
        lines = (out_dir / "log.jsonl").read_text().splitlines() if (out_dir / "log.jsonl").exists() else []
        (out_dir / "log.jsonl").write_text("".join(l + "\n" for l in lines if json.loads(l)["step"] <= st["step"]))
        print(f"[{tag}] resumed after step {st['step']}", flush=True)
    start = time.time() - elapsed0
    with open(out_dir / "log.jsonl", "a" if first > 1 else "w") as log:
        for step in range(first, steps + 1):
            encoder.model.train()
            head.train()
            if len(order) < f.queries_per_step:
                fresh = train_qids[:]
                rng.shuffle(fresh)
                order += fresh
            qids, order = order[: f.queries_per_step], order[f.queries_per_step:]
            groups = [sample_mixed(train_cands[q], dense.get(q, []), f.group_size, f.negative_depth, f.dense_skip,
                                   f.dense_share, rng, train_spec.threshold) if f.dense_negatives else
                      sample_group(train_cands[q], f.group_size, f.negative_depth, rng, train_spec.threshold)
                      for q in qids]
            owners = list(qids)
            if head.use_set and f.empty_rate > 0:
                # Extra empty pools for the set head, added to the batch: each query keeps its ranking group.
                for q in qids:
                    if rng.random() < f.empty_rate:
                        e = empty_group(train_cands[q], f.group_size, f.negative_depth, rng,
                                        train_spec.threshold, likely.get(q, set()))
                        if e:
                            groups.append(e)
                            owners.append(q)
            width = max(len(g) for g in groups)
            qs = [queries[q] for q, g in zip(owners, groups) for _ in g]
            ps = [passages[c.pid] for g in groups for c in g]
            pooled = encoder.pooled(qs, ps)

            feats = torch.zeros(len(groups), width, encoder.hidden_size, device=device)
            valid = torch.zeros(len(groups), width, dtype=torch.bool, device=device)
            labels = torch.zeros(len(groups), width, device=device)
            row = 0
            for i, g in enumerate(groups):
                feats[i, : len(g)] = pooled[row: row + len(g)]
                valid[i, : len(g)] = True
                labels[i, : len(g)] = torch.tensor([float(c.grade >= train_spec.threshold) for c in g])
                row += len(g)
            logits, set_logit = head.forward_full(feats, valid)
            ce = losses.listwise_ce(logits, labels, valid)
            bce = losses.group_bce(head.relevance_logits(logits), labels, valid)
            loss = ce + f.bce_weight * bce
            set_loss = None
            if set_logit is not None:
                any_rel = (labels.bool() & valid).any(1).float()
                set_loss = torch.nn.functional.binary_cross_entropy_with_logits(set_logit, any_rel)
                loss = loss + f.set_weight * set_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
            opt.step()
            sched.step()
            record = {"step": step, "loss": loss.item(), "ce": ce.item(), "bce": bce.item()}
            if set_loss is not None:
                record["set"] = set_loss.item()

            if step % f.eval_every == 0 or step == steps:
                run = score_queries(encoder, head, queries, val_cands, passages, f.eval_depth, cfg.backbone.batch_size)
                val = metrics.evaluate_run(run, val_qrels, val_spec.threshold)
                record |= {"val": val, "elapsed": round(time.time() - start, 1)}
                print(f"[{tag}] step {step}/{steps} loss {loss.item():.4f} "
                      f"val MRR@10 {val['mrr@10']:.4f} ({time.time() - start:.0f}s)", flush=True)
                if val["mrr@10"] > best["mrr@10"]:
                    best = val | {"step": step}
                    best_head = copy.deepcopy(head.state_dict())
                    best_lora = trainable_state(encoder.model, f.full_ft, keep="best")
            log.write(json.dumps(record) + "\n")
            log.flush()
            if step % f.ckpt_every == 0 and step < steps:
                tmp = resume.with_suffix(".tmp")
                torch.save({"step": step, "elapsed": time.time() - start, "lora": trainable_state(encoder.model, f.full_ft),
                            "head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "order": order, "best": best, "best_head": best_head, "best_lora": best_lora,
                            "rng": rng.getstate(), "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, tmp)
                tmp.replace(resume)

    if f.full_ft:
        torch.save(best_lora, out_dir / "backbone.pt")            # whole backbone, bf16
    else:
        torch.save({"state": best_lora, "rank": f.lora_rank, "alpha": f.lora_alpha}, out_dir / "adapter.pt")
    path = out_dir / "best.pt"
    torch.save({
        "state_dict": {k: v.cpu() for k, v in best_head.items()}, "variant": variant, "objective": "listwise_ce+bce",
        "seed": seed, "in_dim": encoder.hidden_size, "model_cfg": vars(cfg.model),
        "backbone": cfg.backbone.tag,
        "adapter": None if f.full_ft else "adapter.pt", "backbone_state": "backbone.pt" if f.full_ft else None, "finetune_cfg": vars(f) | {"steps": steps},
        "val": best,
    }, path)
    (out_dir / "best.json").write_text(json.dumps(best, indent=2))
    resume.unlink(missing_ok=True)
    return path


def trainable_state(model: torch.nn.Module, full: bool, keep: str = "resume") -> dict[str, torch.Tensor]:
    """What training changes: the LoRA adapters, or (full fine-tuning) every backbone tensor. Copies, never views.
    The kept best is stored in bf16 (it is what evaluation loads); resume points keep fp32 for an exact restart."""
    if not full:
        return {k: v.detach().cpu().clone() for k, v in lora_state_dict(model).items()}
    half = keep == "best"
    return {k: (v.detach().to("cpu", torch.bfloat16) if half and v.is_floating_point() else v.detach().cpu().clone())
            for k, v in model.state_dict().items()}


def load_trainable(model: torch.nn.Module, state: dict[str, torch.Tensor], full: bool) -> None:
    if full:
        model.load_state_dict(state)
    else:
        load_lora(model, state)


def sample_mixed(bm25: list[io.Candidate], dense: list[io.Candidate], size: int, depth: int, skip: int,
                 share: float, rng: random.Random, threshold: int) -> list[io.Candidate] | None:
    """A training group whose negatives come partly from the dense list (ranks skip+1..depth) and the rest from
    BM25 (ranks 1..depth). Judged positives of either list are never negatives; no passage appears twice."""
    positives = [c for c in bm25 if c.grade >= threshold][: size - 1]
    if not positives:
        return None
    n_neg = size - len(positives)
    taken = {c.pid for c in bm25 if c.grade >= threshold} | {c.pid for c in dense if c.grade >= threshold}
    pool_d = [c for c in dense if skip < c.rank <= depth and c.pid not in taken]
    chosen_d = rng.sample(pool_d, min(round(n_neg * share), len(pool_d)))
    taken |= {c.pid for c in chosen_d}
    pool_b = [c for c in bm25 if c.grade < threshold and c.rank <= depth and c.pid not in taken]
    chosen_b = rng.sample(pool_b, min(n_neg - len(chosen_d), len(pool_b)))
    return positives + chosen_b + chosen_d


def head_uses_set(variant: str, cfg: Config) -> bool:
    return variant == "candidate" and bool(getattr(cfg.model, "set_token", False)) and cfg.finetune.empty_rate > 0


def empty_group(cands: list[io.Candidate], size: int, negative_depth: int, rng: random.Random, threshold: int,
                likely: set[str]) -> list[io.Candidate] | None:
    """A pool with no judged positive and (with the teacher filter) no passage the teacher finds likely relevant."""
    pool = [c for c in cands if c.grade < threshold and c.rank <= negative_depth and c.pid not in likely]
    if not pool:
        return None
    return sorted(rng.sample(pool, min(size, len(pool))), key=lambda c: c.rank)
