"""Dense hard negatives for training: a bi-encoder retrieves the top-K course passages for every training query.

    rerank densemine train58      ->  candidates/train58.dense.tsv  (+ train58.dense.json with coverage stats)

Same file format as the BM25 candidates (rank, score = cosine similarity, grade from the training qrels, -1 when
unjudged), so `finetune.dense_negatives=true` can mix them into the training groups. Only training queries are
mined; validation, calibration and every reported split keep their BM25 pools.
"""

from __future__ import annotations

import json
import time

import torch

from rerank.config import Config
from rerank.data import io
from rerank.models.backbone import pick_device

PREFIXES = {"BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: "}


def _embed(model, tok, texts: list[str], max_length: int, batch: int, device, dtype) -> torch.Tensor:
    """L2-normalised [CLS] vectors, float16, in input order (length-sorted batches)."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = torch.empty(len(texts), model.config.hidden_size, dtype=torch.float16, device=device)
    with torch.inference_mode():
        for b in range(0, len(order), batch):
            idx = order[b: b + batch]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt").to(device)
            with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
                h = model(**enc).last_hidden_state[:, 0].float()
            out[torch.tensor(idx, device=device)] = torch.nn.functional.normalize(h, dim=-1).half()
    return out


def mine(cfg: Config, split: str, model_name: str = "BAAI/bge-base-en-v1.5", depth: int = 100,
         limit_queries: int | None = None, limit_passages: int | None = None) -> dict:
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    bm25 = io.read_candidates(cfg.candidates_dir / f"{split}.tsv")
    qids = list(bm25)[:limit_queries]
    queries = io.load_queries(cfg.data.queries_train, set(qids))
    qids = [q for q in qids if q in queries]
    qrels = io.load_qrels(cfg.data.qrels_train)
    passages = io.load_collection(cfg.data.collection)                  # the course 1M subset
    pids = list(passages)[:limit_passages]
    device = pick_device()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    P = _embed(model, tok, [passages[p] for p in pids], 256, 512, device, dtype)
    Q = _embed(model, tok, [PREFIXES.get(model_name, "") + queries[q] for q in qids], 64, 1024, device, dtype)
    if device.type != "cuda":
        P, Q = P.float(), Q.float()                                    # half matmul is slow or missing on CPU
    out: dict[str, list[io.Candidate]] = {}
    for b in range(0, len(qids), 2048):
        scores, idx = (Q[b: b + 2048] @ P.T).topk(min(depth, len(pids)), dim=1)
        for qi, (row_s, row_i) in enumerate(zip(scores.float().cpu().tolist(), idx.cpu().tolist())):
            q = qids[b + qi]
            out[q] = [io.Candidate(pids[i], r, s, qrels.get(q, {}).get(pids[i], -1))
                      for r, (s, i) in enumerate(zip(row_s, row_i), start=1)]
    path = cfg.candidates_dir / f"{split}.dense.tsv"
    tmp = path.with_suffix(".tsv.tmp")
    io.write_candidates(out, tmp)
    tmp.replace(path)
    has_pos = lambda cs: any(c.grade >= 1 for c in cs)
    stats = {"split": split, "model": model_name, "depth": depth, "queries": len(out), "passages": len(pids),
             "queries_with_positive_dense": sum(has_pos(cs) for cs in out.values()),
             "queries_with_positive_bm25": sum(has_pos(bm25[q][:depth]) for q in out),
             "seconds": round(time.time() - t0, 1)}
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    return stats
