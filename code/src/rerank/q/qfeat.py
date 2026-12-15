"""Query features for the query-conditioning ablation (Q1-Q3; CPU, minutes).

The head never sees the query on its own: it enters through the frozen cross-encoder, inside every pair vector h_i.
This ablation asks whether an explicit query input adds anything. Per split, work/qfeat/<split>.npz holds, by qid:

    emb   frozen bge-base-en-v1.5 query embedding (CLS, L2-normalised, with its retrieval instruction), 768-d
    scal  pre-retrieval query statistics (Cronen-Townsend / He & Ounis QPP family): number of terms, mean / max / min
          IDF, fraction of rare terms (df <= 100) and of unseen terms, all from the 1M-passage course collection
    emb_x emb of another query of the same split under a fixed derangement (no query keeps its own; seed 13): the
          capacity-matched control, same per-query constancy, no semantic link to the pools

Scalars are standardised with the qtrain mean / std (never DL data). Query text is read on Torch only and never leaves it.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from rerank.config import Config
from rerank.data import io
from rerank.data.splits import split_spec

ENCODER = ("BAAI/bge-base-en-v1.5", "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a")
PREFIX = "Represent this sentence for searching relevant passages: "
SCALARS = ("n_terms", "idf_mean", "idf_max", "idf_min", "rare_frac", "unseen_frac")
RARE_DF = 100
TOKEN = re.compile(r"[a-z0-9]+")


def qfeat_dir(cfg: Config) -> Path:
    return cfg.work / "qfeat"


def derangement(n: int, seed: int = 13) -> np.ndarray:
    """A fixed permutation with no fixed point (shift a random order by one)."""
    if n < 2:
        raise ValueError("a derangement needs at least two queries")
    order = np.random.default_rng(seed).permutation(n)
    perm = np.empty(n, dtype=np.int64)
    perm[order] = np.roll(order, -1)
    return perm


def _df(cfg: Config) -> tuple[Counter, int]:
    df, n = Counter(), 0
    with open(cfg.data.collection, encoding="utf-8") as f:
        for line in f:
            _, _, text = line.partition("\t")
            df.update(set(TOKEN.findall(text.lower())))
            n += 1
    return df, n


def _scalars(text: str, df: Counter, n: int) -> list[float]:
    terms = TOKEN.findall(text.lower()) or ["<empty>"]
    idf = [math.log((n + 1) / (df.get(t, 0) + 1)) for t in terms]
    return [float(len(terms)), float(np.mean(idf)), float(max(idf)), float(min(idf)),
            float(np.mean([df.get(t, 0) <= RARE_DF for t in terms])), float(np.mean([df.get(t, 0) == 0 for t in terms]))]


def _encode(texts: list[str], batch_size: int = 64) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODER[0], revision=ENCODER[1])
    model = AutoModel.from_pretrained(ENCODER[0], revision=ENCODER[1]).eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            b = tok([PREFIX + t for t in texts[i:i + batch_size]], padding=True, truncation=True, max_length=64,
                    return_tensors="pt")
            v = model(**b).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(v, dim=-1).float().numpy())
    return np.concatenate(out)


def build(cfg: Config, splits: list[str]) -> dict:
    out = qfeat_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in splits if not (out / f"{s}.npz").exists()]
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    if not todo:
        print(f"[qfeat] every split done: {splits}", flush=True)
        return summary
    print(f"[qfeat] document frequencies over {cfg.data.collection} ...", flush=True)
    df, n = _df(cfg)
    raw = {}
    for s in todo + ([] if "qtrain" in todo or (out / "scal_norm.json").exists() else ["qtrain"]):
        q = split_spec(cfg, s).queries()
        qids = sorted(q)
        raw[s] = (qids, [q[x] for x in qids], np.array([_scalars(q[x], df, n) for x in qids], np.float32))
    if not (out / "scal_norm.json").exists():
        tr = raw["qtrain"][2]
        (out / "scal_norm.json").write_text(json.dumps({"mean": tr.mean(0).tolist(), "std": tr.std(0).tolist(),
                                                         "names": SCALARS}))
    norm = json.loads((out / "scal_norm.json").read_text())
    mu, sd = np.array(norm["mean"], np.float32), np.maximum(np.array(norm["std"], np.float32), 1e-6)
    for s in todo:
        qids, texts, scal = raw[s]
        emb = _encode(texts)
        perm = derangement(len(qids))
        np.savez(out / f"{s}.npz", qids=np.array(qids), emb=emb.astype(np.float32), emb_x=emb[perm].astype(np.float32),
                 scal=((scal - mu) / sd).astype(np.float32))
        summary[s] = {"queries": len(qids), "emb_dim": int(emb.shape[1]),
                      "scal_mean_raw": dict(zip(SCALARS, np.round(scal.mean(0), 3).tolist()))}
        print(f"[qfeat] {s}: {len(qids)} queries", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load(cfg: Config, split: str) -> dict | None:
    """{qid: row} plus the three arrays of one split, or None if not built."""
    p = qfeat_dir(cfg) / f"{split}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {"row": {str(q): i for i, q in enumerate(z["qids"])}, "emb": z["emb"], "emb_x": z["emb_x"], "scal": z["scal"]}
