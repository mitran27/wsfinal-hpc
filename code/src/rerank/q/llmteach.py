"""Local LLM decision teacher (suggestions G3): Qwen3-14B, thinking off, reads one pool and answers "how many of these
passages answer the query?". Only the next-token distribution over the digits 0-9 is kept (9 = nine or more), so the
teacher gives a count distribution per pool and answerability = 1 - P(0). It never scores single passages: the student
may learn decision behaviour from it (how many, answer or abstain), never relevance or order.

Pools are the student's view: training pools as cached (<= 32 rows), every other split's top WINDOW rows by the
backbone's raw score. `shuffle=True` scores the same pools with the passages in a seeded random order (count drift).
Output work/teachers/qwen3-14b/<split>[-shuf].npz: qid, offs, pid (pool rows in prompt order), probs [pools, 10], meta.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from rerank.config import Config
from rerank.data import io
from rerank.data.extra import collection_path
from rerank.data.splits import split_spec

MODEL = __import__("os").environ.get("RERANK_Q_LLM", "Qwen/Qwen3-14B")   # override only for smoke runs
NAME = "qwen3-14b"
WINDOW = 32
PASSAGE_TOKENS = 200
PROMPT_VERSION = 1
QUESTION = ("How many of the passages above contain an answer to the query? "
            "Reply with a single digit from 0 to 9 (9 means nine or more).")


def pools_for(cfg: Config, split: str, backbone_tag: str, limit: int | None) -> list[tuple[str, list[str]]]:
    d = cfg.work / "features" / backbone_tag / split
    cands = io.read_candidates(d / "pairs.tsv")
    r = np.load(d / "scores.npy")
    out, i = [], 0
    for q, cs in cands.items():
        rows = np.arange(i, i + len(cs)); i += len(cs)
        top = rows if split.startswith("qtrain") else rows[np.argsort(-r[rows], kind="stable")[:WINDOW]]
        top = top[np.argsort(-r[top], kind="stable")]                # prompt order: best first
        out.append((q, [cs[j - rows[0]].pid for j in top]))
    return out[:limit] if limit else out


def _local_snapshot(snapshot_download) -> Path:
    """The cached model folder. A download restricted to the model files (no README/LICENSE) is 'incomplete' to
    huggingface_hub offline, so fall back to refs/main when the weights and configs are all there."""
    try:
        return Path(snapshot_download(MODEL, local_files_only=True))
    except Exception as e:                                               # noqa: BLE001 -- IncompleteSnapshotError etc.
        from huggingface_hub.constants import HF_HUB_CACHE
        repo = Path(HF_HUB_CACHE) / ("models--" + MODEL.replace("/", "--"))
        ref = repo / "refs" / "main"
        root = repo / "snapshots" / (ref.read_text().strip() if ref.exists() else "")
        idx = root / "model.safetensors.index.json"
        need = ["config.json", "tokenizer_config.json"]
        if idx.exists():
            need += sorted(set(json.loads(idx.read_text())["weight_map"].values()))
        else:
            need += ["model.safetensors"]
        missing = [f for f in need if not (root / f).exists()]
        if not ref.exists() or missing:
            raise RuntimeError(f"{MODEL} is not fully cached (missing: {missing[:5]})") from e
        print(f"[{NAME}] using cached weights in {root.name} (snapshot lacks only non-model files)", flush=True)
        return root


class Teacher:
    def __init__(self, device: torch.device) -> None:
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
        root = _local_snapshot(snapshot_download)                        # fetched beforehand (compute nodes are offline)
        self.revision = root.name                                       # snapshot folder = commit hash
        self.tok = AutoTokenizer.from_pretrained(root)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32   # bf16 is very slow on CPU (smoke runs)
        self.model = AutoModelForCausalLM.from_pretrained(root, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        self.device = device
        self.digits = [self.tok.convert_tokens_to_ids(str(k)) for k in range(10)]
        if len(set(self.digits)) != 10 or self.tok.unk_token_id in self.digits:
            raise ValueError(f"digit tokens not single tokens: {self.digits}")

    def prompt(self, query: str, passages: list[str]) -> list[int]:
        body = []
        for k, p in enumerate(passages, 1):
            ids = self.tok.encode(p, add_special_tokens=False)[:PASSAGE_TOKENS]
            body.append(f"[{k}] {self.tok.decode(ids)}")
        text = (f"<|im_start|>user\nQuery: {query}\n\nPassages:\n" + "\n".join(body) + f"\n\n{QUESTION}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return self.tok.encode(text, add_special_tokens=False)

    @torch.inference_mode()
    def score(self, prompts: list[list[int]]) -> np.ndarray:
        width = max(map(len, prompts))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=self.device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        h = self.model.model(input_ids=ids, attention_mask=mask).last_hidden_state[:, -1, :]
        logits = (h @ self.model.lm_head.weight[self.digits].T).float()
        return torch.softmax(logits, -1).cpu().numpy()


def score_split(cfg: Config, teacher: Teacher, split: str, backbone_tag: str, shuffle: bool = False,
                limit: int | None = None, batch_tokens: int = 24000) -> dict:
    pools = pools_for(cfg, split, backbone_tag, limit)
    if shuffle:
        rng = random.Random(13)
        pools = [(q, rng.sample(p, len(p))) for q, p in pools]
    spec = split_spec(cfg, split)
    queries = spec.queries()
    text = io.load_collection(collection_path(cfg, split), {p for _, ps in pools for p in ps})
    out_dir = cfg.work / "teachers" / NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    name = split + ("-shuf" if shuffle else "") + (f"-n{limit}" if limit else "")
    part = out_dir / f"{name}.partial.npy"
    probs = np.load(part) if part.exists() else np.full((len(pools), 10), np.nan, np.float32)
    todo = [i for i in range(len(pools)) if np.isnan(probs[i, 0])]
    prompts = {i: teacher.prompt(queries[pools[i][0]], [text[p] for p in pools[i][1]]) for i in todo}
    todo.sort(key=lambda i: len(prompts[i]))                     # similar lengths per batch: little padding
    start, done, b = time.time(), 0, 0
    while b < len(todo):
        n = 1                                                    # ascending lengths: the last is the longest
        while b + n < len(todo) and len(prompts[todo[b + n]]) * (n + 1) <= batch_tokens:
            n += 1
        idx = todo[b:b + n]
        try:
            probs[idx] = teacher.score([prompts[i] for i in idx])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if n == 1:
                raise
            batch_tokens //= 2
            continue
        b += len(idx); done += len(idx)
        if done % 200 < len(idx) or b == len(todo):
            np.save(part, probs)
            print(f"[{NAME} {name}] {done:,}/{len(todo):,} pools ({time.time() - start:.0f}s)", flush=True)
    offs = np.cumsum([0] + [len(p) for _, p in pools])
    meta = {"model": MODEL, "revision": teacher.revision, "prompt_version": PROMPT_VERSION, "window": WINDOW,
            "passage_tokens": PASSAGE_TOKENS, "pools_from": backbone_tag, "split": split, "shuffle": shuffle,
            "pools": len(pools), "seconds": round(time.time() - start, 1),
            "pools_per_second": round(done / max(time.time() - start, 1e-9), 3)}
    np.savez_compressed(out_dir / f"{name}.npz", meta=json.dumps(meta), qid=np.array([q for q, _ in pools]),
                        offs=offs, pid=np.array([p for _, ps in pools for p in ps]), probs=probs)
    part.unlink(missing_ok=True)
    # quick quality read against human judgments (TREC splits: relevant = grade >= 2; unjudged counted as 0)
    qrels, thr = spec.qrels(), spec.threshold
    if qrels:
        n_rel = np.array([sum(qrels.get(q, {}).get(p, 0) >= thr for p in ps) for q, ps in pools], float)
        exp = probs @ np.arange(10)
        meta["count_mae_vs_judged"] = round(float(np.mean(np.abs(exp - np.minimum(n_rel, 9)))), 3)
        meta["answerability_brier"] = round(float(np.mean(((1 - probs[:, 0]) - (n_rel > 0)) ** 2)), 4)
        meta["mean_expected_count"], meta["mean_judged_count"] = round(float(exp.mean()), 2), round(float(n_rel.mean()), 2)
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2))
    return meta


def export_pools(cfg: Config, splits: list[str], backbone_tag: str, shuffle: list[str], path: Path) -> dict:
    """Pools with their text for an off-cluster teacher (experiments/A100/modal/teach.py): one JSON line per pool
    {split, qid, query, pids, passages, n_rel}, the same pools and prompt order as score_split. n_rel = judged relevant
    passages in the pool (TREC: grade >= threshold), so the teacher's quality can be read without the qrels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = {}
    with open(path, "w") as f:
        for split in list(splits) + [s + "-shuf" for s in shuffle]:
            base = split.removesuffix("-shuf")
            pools = pools_for(cfg, base, backbone_tag, None)
            if split.endswith("-shuf"):
                rng = random.Random(13)
                pools = [(q, rng.sample(p, len(p))) for q, p in pools]
            spec = split_spec(cfg, base)
            queries, qrels, thr = spec.queries(), spec.qrels() or {}, spec.threshold
            text = io.load_collection(collection_path(cfg, base), {p for _, ps in pools for p in ps})
            for q, ps in pools:
                f.write(json.dumps({"split": split, "qid": q, "query": queries[q], "pids": ps,
                                    "passages": [text[p] for p in ps],
                                    "n_rel": int(sum(qrels.get(q, {}).get(p, 0) >= thr for p in ps))}) + "\n")
            n[split] = len(pools)
    return {"path": str(path), "pools": n, "pools_from": backbone_tag, "bytes": path.stat().st_size}
