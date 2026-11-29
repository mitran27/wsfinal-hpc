"""Teacher scores from a cross-encoder ensemble: distillation targets, and the filter for empty pools.

The ensemble uses Part 1's encoder families: bge-reranker-large, gte-reranker-modernbert-base and
ms-marco-MiniLM-L12-v2. Each is a sequence-classification cross-encoder with one logit per pair.
Raw logits are written, one column per model; the ensemble probability is the mean of their sigmoids.

Which pairs are scored (`depth`):
  each query's BM25 top `depth` + its judged positives + its inserted positives (`<split>.inserted.tsv`).
  depth 100 scores every pair a training group can draw; a smaller depth (e.g. 32) is the subset fallback
  when the throughput test says all 100 do not fit the budget.

    rerank teacher bench [--pairs N]                         pairs/s per model and projected A100 hours
    rerank teacher score <split> [--depth K] [--shard i/n]   ->  work/teacher/<split>.d<K>.<i>of<n>.tsv

Scoring runs in chunks of `chunk` queries, each written atomically, so a job that hits its time limit
resumes where it stopped when it is submitted again.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rerank.config import Config
from rerank.data import io

TEACHERS = {
    "bge-large": ("BAAI/bge-reranker-large", 256),
    "gte-mbert": ("Alibaba-NLP/gte-reranker-modernbert-base", 256),
    "minilm-l12": ("cross-encoder/ms-marco-MiniLM-L12-v2", 1024),
}
MAX_LENGTH = 512          # passages reach 327 Laya tokens; nothing is truncated short of the models' limit


def load_teachers(device: torch.device, names=tuple(TEACHERS)) -> dict:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out = {}
    for name in names:
        repo, batch = TEACHERS[name]
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForSequenceClassification.from_pretrained(repo, torch_dtype=dtype).to(device).eval()
        out[name] = (tok, model, batch if device.type == "cuda" else 16,
                     getattr(model.config, "_commit_hash", None))
    return out


@torch.inference_mode()
def score_pairs(tok, model, batch: int, qs: list[str], ps: list[str]) -> np.ndarray:
    """One logit per (query, passage), batched by passage length so padding stays small."""
    order = np.argsort([len(p) for p in ps], kind="stable")
    out = np.empty(len(ps), dtype=np.float32)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([qs[j] for j in idx], [ps[j] for j in idx], truncation="only_second",
                  max_length=MAX_LENGTH, padding=True, return_tensors="pt").to(model.device)
        logits = model(**enc).logits.float()
        out[idx] = (logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]).cpu().numpy()
    return out


def _pairs(cfg: Config, split: str, depth: int, qids: list[str] | None = None) -> dict[str, list[str]]:
    """qid -> pids to score: BM25 top `depth`, judged positives, inserted positives."""
    cands = io.read_candidates(cfg.candidates_dir / f"{split}.tsv")
    inserted = cfg.candidates_dir / f"{split}.inserted.tsv"
    extra = io.read_candidates(inserted) if inserted.exists() else {}
    keep = set(qids) if qids is not None else None
    out = {}
    for q, cs in cands.items():
        if keep is not None and q not in keep:
            continue
        pids = [c.pid for c in cs if c.rank <= depth or c.grade >= 1] + [c.pid for c in extra.get(q, [])]
        out[q] = list(dict.fromkeys(pids))
    for q, cs in extra.items():                  # queries whose pool held no positive at all
        if q not in out and (keep is None or q in keep):
            out[q] = [c.pid for c in cs]
    return out


def bench(cfg: Config, pairs: int = 20_000) -> dict:
    """Throughput of each teacher on real validation pairs, and the A100 hours for the training pools."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = _pairs(cfg, "val", 100)
    qs, pids = [], []
    for q, ps in pool.items():
        qs += [q] * len(ps); pids += ps
        if len(pids) >= pairs:
            break
    qs, pids = qs[:pairs], pids[:pairs]
    text = io.load_queries(cfg.data.queries_train, set(qs))
    passages = io.load_collection(cfg.data.collection, set(pids))
    qt, pt = [text[q] for q in qs], [passages[p] for p in pids]
    report = {"device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu", "pairs": len(pt), "models": {}}
    for name, (tok, model, batch, rev) in load_teachers(device).items():
        score_pairs(tok, model, batch, qt[: batch * 2], pt[: batch * 2])          # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        score_pairs(tok, model, batch, qt, pt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        report["models"][name] = {"pairs_per_s": round(len(pt) / (time.time() - t), 1), "revision": rev}
    per_pair = sum(1 / m["pairs_per_s"] for m in report["models"].values())     # seconds per pair, all models
    # training pairs: 308,826 pools × depth (+ 192,094 inserted-positive queries × the same depth)
    for depth in (100, 32):
        n = 308_826 * depth + 192_094 * depth
        report[f"hours_all_queries_depth{depth}"] = round(n * per_pair / 3600, 1)
        report[f"hours_retrieved_only_depth{depth}"] = round(308_826 * depth * per_pair / 3600, 1)
    out = cfg.work / "teacher" / "bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return report


def score(cfg: Config, split: str, depth: int = 100, shard: tuple[int, int] = (0, 1), chunk: int = 2_000,
          limit: int | None = None) -> dict:
    """Score this shard's queries with every teacher; chunk files make the job resumable."""
    i, n = shard
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = _pairs(cfg, split, depth)
    qids = sorted(pool, key=io.qid_sort_key)[i::n][:limit]
    name = f"{split}.d{depth}.{i}of{n}"
    parts = cfg.work / "teacher" / name
    parts.mkdir(parents=True, exist_ok=True)
    teachers = load_teachers(device)
    cols = list(teachers)
    text = io.load_queries(cfg.data.queries_train, set(qids))
    start, done_pairs = time.time(), 0
    todo = [(c, lo) for c, lo in enumerate(range(0, len(qids), chunk)) if not (parts / f"chunk-{c:05d}.tsv").exists()]
    # one pass over the collection for every passage this shard still needs
    passages = io.load_collection(cfg.data.collection_train or cfg.data.collection,
                                  {p for _, lo in todo for q in qids[lo:lo + chunk] for p in pool[q]})
    for c, lo in todo:
        part = parts / f"chunk-{c:05d}.tsv"
        block = qids[lo:lo + chunk]
        rows = [(q, p) for q in block for p in pool[q]]
        qt, pt = [text[q] for q, _ in rows], [passages[p] for _, p in rows]
        scores = np.stack([score_pairs(tok, model, batch, qt, pt) for tok, model, batch, _ in teachers.values()], 1)
        tmp = part.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for (q, p), s in zip(rows, scores):
                f.write(f"{q}\t{p}\t" + "\t".join(f"{v:.4f}" for v in s) + "\n")
        tmp.rename(part)
        done_pairs += len(rows)
        el = time.time() - start
        print(f"[teacher {name}] chunk {c + 1}/{-(-len(qids) // chunk)}: {done_pairs:,} pairs, "
              f"{done_pairs / el:.0f} pairs/s", flush=True)
    out = cfg.work / "teacher" / f"{name}.tsv"
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write("qid\tpid\t" + "\t".join(cols) + "\n")
        for part in sorted(parts.glob("chunk-*.tsv")):
            f.write(part.read_text())
    tmp.rename(out)
    stats = {"split": split, "depth": depth, "shard": f"{i}/{n}", "queries": len(qids), "models": cols,
             "revisions": {k: v[3] for k, v in teachers.items()}}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def ensemble_prob(logits) -> float:
    return sum(1.0 / (1.0 + math.exp(-float(v))) for v in logits) / len(logits)


def likely_relevant(cfg: Config, split: str, max_prob: float) -> dict[str, set[str]]:
    """qid -> pids the ensemble thinks may be relevant (mean sigmoid ≥ max_prob).

    Used to keep unjudged-but-relevant passages out of constructed empty pools (MS MARCO judges ≈ 1.1
    passages per query, so many relevant passages are unlabelled)."""
    out: dict[str, set[str]] = {}
    files = sorted((cfg.work / "teacher").glob(f"{split}.d*.*of*.tsv"))
    if not files:
        raise FileNotFoundError(f"no teacher scores for {split} in {cfg.work / 'teacher'}")
    for path in files:
        with open(path) as f:
            next(f)
            for line in f:
                q, p, *s = line.rstrip("\n").split("\t")
                if ensemble_prob(s) >= max_prob:
                    out.setdefault(q, set()).add(p)
    return out
