"""Decision teachers scored in their native typed-question format (proposal section 3, stage 2).

Laya English and Laya Typed Decisions are System One decision models: a state (here: the passage) plus typed
questions, answered with temperature-calibrated option probabilities in one encoder pass. We ask two questions
per (query, passage) pair, using the model's own code (rl_common.py from the pinned Laya repo):

    noul   "Does the passage answer the web search query?"           -> P(true)  (binary relevance target)
    score  4 levels written from the TREC DL grading rubric           -> grade distribution over 0..3

Screening (frozen before any TREC DL evaluation): each teacher's P(true) is Platt-calibrated on `calib`
(judged positive vs the rest of the pool). A teacher is eligible when, on `seldev`, its calibrated Brier beats the
constant-rate baseline and its AUC is at least 0.6. Eligible teachers' calibrated outputs are averaged per pair.
Kev (jaredpalmer/kev-4b, a LoRA on Qwen3.5-4B-Base with Gated DeltaNet layers) is not included: its local
scoring format and throughput were not verified (the proposal's rule), and no 8B version exists.
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rerank.config import Config
from rerank.data import io
from rerank.data.splits import split_spec

LAYA_CODE = ("convaiinnovations/laya", "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5")
TEACHERS = {
    "laya": ("convaiinnovations/laya", "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"),
    "laya-typed": ("convaiinnovations/laya-typed-decisions", "4d97aac55f30519d9a992818523e81cd33eedc94"),
}
NOUL = {"type": "noul",
        "instructions": "Does the passage answer the web search query? Query: {q}",
        "criteria": {"true": "yes, the passage contains information that answers the query",
                     "false": "no, the passage does not answer the query"}}
SCORE = {"type": "score",
         "instructions": "How relevant is the passage to the web search query? Query: {q}",
         "criteria": ["irrelevant: the passage has nothing to do with the query",
                      "related: the passage seems related to the query but does not answer it",
                      "highly relevant: the passage has some answer for the query, but it may be unclear",
                      "perfectly relevant: the passage is dedicated to the query and contains the exact answer"]}
CKPT_EVERY = 500                                                     # batches between scoring checkpoints
FILES = ["rl_agent_config.json", "model.safetensors", "encoder/config.json", "tokenizer/*"]


def _rl_common():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(LAYA_CODE[0], "rl_common.py", revision=LAYA_CODE[1])
    spec = importlib.util.spec_from_file_location("laya_rl_common", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LayaTeacher:
    def __init__(self, name: str, device: torch.device) -> None:
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        repo, rev = TEACHERS[name]
        root = Path(snapshot_download(repo, revision=rev, allow_patterns=FILES))
        self.rl = _rl_common()
        self.cfg = json.loads((root / "rl_agent_config.json").read_text())
        self.tok = AutoTokenizer.from_pretrained(root / "tokenizer")
        self.model = self.rl.build_model(self.cfg, encoder_dir=str(root / "encoder"))
        self.model.load_state_dict(load_file(root / "model.safetensors"), strict=True)
        self.model.encoder.config.reference_compile = False
        self.model.to(device).eval()
        self.device = device
        self.name = name

    def _temp(self, qtype: int, k: int) -> float:
        rl = self.rl
        bucket = rl.temp_bucket(qtype, k) if hasattr(rl, "temp_bucket") else None
        return float(self.cfg.get("temperature_by_options", {}).get(bucket, self.cfg["temperature"][qtype]))

    def _items(self, question: dict, queries: list[str], passages: list[str]) -> list[dict]:
        rl = self.rl
        out = []
        for q, p in zip(queries, passages):
            crit = question["criteria"]
            internal = {"t": question["type"], "ins": question["instructions"].format(q=q), "crit": crit}
            ids, markers = rl.build_sequence(self.tok, p, internal, self.cfg["max_len"], self.cfg["head_max_len"])
            k = len(rl.render_options(internal))
            if len(markers) != k:
                raise ValueError(f"{self.name}: options did not fit in head_max_len for query {q[:60]!r}")
            out.append({"ids": ids, "markers": markers, "qtype": rl.QTYPES[internal["t"]], "target": [0.0] * k,
                        "label": -1, "episode": 0, "ep_step": 0, "ep_len": 1, "src": "teacher"})
        return out

    @torch.inference_mode()
    def _probs(self, items: list[dict]) -> np.ndarray:
        b = self.rl.collate_items([items], self.tok.pad_token_id)
        cuda = self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=cuda):
            logits, _ = self.model(b["input_ids"].to(self.device), b["attention_mask"].to(self.device),
                                   b["marker_pos"].to(self.device), b["marker_mask"].to(self.device),
                                   b["qtype"].to(self.device))
        logits = logits.float().cpu().numpy()
        k = len(items[0]["markers"])
        z = logits[:, :k] / self._temp(items[0]["qtype"], k)
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def score(self, queries: list[str], passages: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """(P(relevant) [B], grade distribution [B, 4]) per pair."""
        p_true = self._probs(self._items(NOUL, queries, passages))[:, 1]       # noul options: [false, true]
        grades = self._probs(self._items(SCORE, queries, passages))
        return p_true, grades


def score_split(cfg: Config, teacher: LayaTeacher, split: str, batch_size: int = 64, limit: int | None = None) -> Path:
    """Score every pair of a split's candidate file (the same rows, in the same order, as its feature cache)."""
    from rerank.features import source_candidates
    cands = io.read_candidates(source_candidates(cfg, split))
    if limit:
        cands = dict(list(cands.items())[:limit])
    flat = [(q, c) for q, cs in cands.items() for c in cs]
    queries = split_spec(cfg, split).queries()
    from rerank.data.extra import collection_path
    passages = io.load_collection(collection_path(cfg, split), {c.pid for _, c in flat})
    out = cfg.work / "teachers" / teacher.name / f"{split}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    if limit is None and out.exists() and out.with_suffix(".json").exists() \
            and json.loads(out.with_suffix(".json").read_text()).get("pairs") == len(flat):
        print(f"[teacher {teacher.name} {split}] already scored, skipping", flush=True)
        return out
    part = out.with_name(f"{split}.partial.npz")
    key = {"pairs": len(flat), "batch_size": batch_size}
    p_rel = np.zeros(len(flat), dtype=np.float32)
    grades = np.zeros((len(flat), 4), dtype=np.float32)
    first = 0
    if limit is None and part.exists():
        z = np.load(part)
        if int(z["pairs"]) == len(flat) and int(z["batch_size"]) == batch_size:   # continue where it stopped
            p_rel, grades, first = z["p_rel"].copy(), z["grades"].copy(), int(z["next"])
            print(f"[teacher {teacher.name} {split}] resuming at pair {first:,}/{len(flat):,}", flush=True)
    order = sorted(range(len(flat)), key=lambda i: len(passages[flat[i][1].pid]))
    start = time.time()
    for b in range(first, len(order), batch_size):
        idx = order[b:b + batch_size]
        pr, gr = teacher.score([queries[flat[i][0]] for i in idx], [passages[flat[i][1].pid] for i in idx])
        p_rel[idx], grades[idx] = pr, gr
        if (b // batch_size) % 200 == 0:
            print(f"[teacher {teacher.name} {split}] {b + len(idx):,}/{len(flat):,} ({time.time() - start:.0f}s)", flush=True)
        if limit is None and (b // batch_size) % CKPT_EVERY == CKPT_EVERY - 1:             # checkpoint (atomic rename)
            tmp = out.with_name(f"{split}.partial.tmp.npz")
            np.savez(tmp, p_rel=p_rel, grades=grades, next=b + batch_size, **key)
            tmp.replace(part)
    np.savez(out, p_rel=p_rel, grades=grades, qid=np.array([q for q, _ in flat]), pid=np.array([c.pid for _, c in flat]),
             grade=np.array([c.grade for _, c in flat]))
    (out.with_suffix(".json")).write_text(json.dumps({"pairs": len(flat), "seconds": round(time.time() - start, 1)}))
    part.unlink(missing_ok=True)
    return out


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


RR = "rr-"                                                           # reranker teachers: rr-<feature tag>
# Pre-registered teacher pool: the six rerankers screened on seldev before this experiment (all cached on Torch before
# any extension job runs, so every student sees the same teachers whatever the job order); bgem3 / gtemb are students only.
RR_POOL = ("ettin-reranker-400m-v1-L512", "qwen3-reranker-4b-L512", "ettin-reranker-1b-v1-L512",
           "ettin-reranker-150m-v1-L512", "qwen3-reranker-0.6b-L512", "qwen3-reranker-8b-L512")


def build_reranker_teachers(cfg: Config, tags=RR_POOL, splits=("qtrain", "qtrain58", "calib", "seldev")) -> dict:
    """The screened frozen rerankers as a second teacher of decision behaviour for the decision head, next to Laya: from
    their calibrated probabilities (MS MARCO marks about one relevant passage per query while many unmarked ones are
    relevant; RocketQA, Qu et al. 2021) the head learns when to abstain, how many passages are relevant and where to cut
    (losses.behaviour_loss), never a passage-level target. p_rel = sigmoid of the score standardised on calib; screen() Platt-fits it on calib
    labels. CPU only, from work/features/<tag>/<split>/{scores.npy,pairs.tsv} of the pool (RR_POOL); splits already
    written are skipped; writes are atomic (ext jobs of several backbones run at once)."""
    done = {}
    for tag in tags:
        fdir = cfg.work / "features" / tag
        cal = fdir / "calib" / "scores.npy"
        if not (fdir / "calib" / "meta.json").exists() or not (fdir / "seldev" / "meta.json").exists():
            done[f"{RR}{tag}"] = "not cached"
            continue
        rc = np.load(cal).astype(np.float64)
        mu, sd = float(rc.mean()), float(rc.std()) or 1.0
        out = cfg.work / "teachers" / f"{RR}{fdir.name}"
        for split in splits:
            sp = fdir / split
            if not (sp / "meta.json").exists() or (out / f"{split}.npz").exists():
                continue
            r = np.load(sp / "scores.npy").astype(np.float64)
            qid, pid, grade = [], [], []
            for q, cands in io.read_candidates(sp / "pairs.tsv").items():
                for c in cands:
                    qid.append(q); pid.append(c.pid); grade.append(c.grade)
            if len(pid) != len(r):
                raise ValueError(f"{sp}: {len(pid)} pairs vs {len(r)} scores")
            out.mkdir(parents=True, exist_ok=True)
            tmp = out / f".{split}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, p_rel=(1 / (1 + np.exp(-(r - mu) / sd))).astype(np.float32),
                                grades=np.full((len(r), 4), np.nan, np.float32), grade=np.asarray(grade),
                                pid=np.asarray(pid), qid=np.asarray(qid))
            os.replace(tmp, out / f"{split}.npz")
            done.setdefault(out.name, []).append(split)
    return done


def screen(cfg: Config, names=None) -> dict:
    """Calibrate each teacher on calib, test it on seldev, decide eligibility. Writes teachers/screen.json.
    names: the Laya teachers plus every reranker teacher in work/teachers (build_reranker_teachers)."""
    from rerank.train.calibrate import PlattCalibrator
    if names is None:
        names = tuple(TEACHERS) + tuple(sorted(d.name for d in (cfg.work / "teachers").glob(f"{RR}*") if d.is_dir()))
    out = {}
    for n in names:
        d = cfg.work / "teachers" / n
        if not (d / "calib.npz").exists() or not (d / "seldev.npz").exists():
            out[n] = {"eligible": False, "reason": "not scored"}
            continue
        c, s = np.load(d / "calib.npz"), np.load(d / "seldev.npz")
        yc, ys = (c["grade"] >= 1).astype(float), (s["grade"] >= 1).astype(float)
        try:
            cal = PlattCalibrator.fit(_logit(c["p_rel"]), yc)
        except ValueError as e:                                   # too few positives to calibrate: not eligible
            out[n] = {"eligible": False, "reason": str(e)}
            continue
        ps = cal.apply(_logit(s["p_rel"]))
        rate = float(yc.mean())
        from rerank.q.report import auroc
        res = {"platt_a": cal.a, "platt_b": cal.b, "brier": float(np.mean((ps - ys) ** 2)),
               "brier_const": float(np.mean((rate - ys) ** 2)), "auc": auroc(s["p_rel"], ys),
               "auc_grade": auroc(s["grades"] @ np.arange(4), ys) if np.isfinite(s["grades"]).all() else None}
        res["eligible"] = bool(res["brier"] < res["brier_const"] and res["auc"] >= 0.6)
        out[n] = res
    from rerank.q.store import write_json
    write_json(cfg.work / "teachers" / "screen.json", out)          # atomic: ext jobs of several backbones run at once
    return out


def targets(cfg: Config, split: str = "qtrain", family: str = "laya", exclude: tuple = ()) -> dict | None:
    """Averaged calibrated P(rel) and grade distribution of the eligible teachers of one family, per row of the split's
    cache. family "laya": the proposal's Laya teachers; "rr": the reranker teachers (minus the student's own)."""
    path = cfg.work / "teachers" / "screen.json"
    if not path.exists():
        return None
    scr = json.loads(path.read_text())
    names = [n for n, r in scr.items() if r.get("eligible") and n.startswith(RR) == (family == "rr")
             and n not in exclude and (cfg.work / "teachers" / n / f"{split}.npz").exists()]
    if not names:
        return None
    ps, gs, used, pid0 = [], [], [], None
    for n in names:
        d = np.load(cfg.work / "teachers" / n / f"{split}.npz")
        if pid0 is None:
            pid0, qid0 = d["pid"], d["qid"]
        elif not np.array_equal(d["pid"], pid0):
            print(f"teacher {n}: its {split} rows differ from {used[0]}'s, left out")
            continue
        used.append(n)
        a, b = scr[n]["platt_a"], scr[n]["platt_b"]
        ps.append(1 / (1 + np.exp(-(a * _logit(d["p_rel"]) + b))))
        gs.append(d["grades"])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)                 # reranker teachers carry no grades
            t_grade = np.nanmean(gs, 0).astype(np.float32)
    return {"t_rel": np.mean(ps, 0).astype(np.float32), "t_grade": t_grade, "teachers": used, "pid": pid0, "qid": qid0}
