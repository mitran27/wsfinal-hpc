"""Cost axis for the course question (suggestions G13/G14): what each frozen reranker costs per query at reranking depth
20 / 50 / 100 on one A100, and what the decision head adds on top.

Reranker: TREC DL 2019 BM25 candidates, one query at a time, all of its `depth` pairs in batches of the reranker's
cache batch size, dtype as cached; 3 warm-up queries, then CUDA-synchronised wall time per query (median, p95) and
peak GPU memory. Quality by depth needs no GPU: it comes from the cached raw scores (report, CPU).
Head: forward pass on a 32-candidate window, batch 1, for every head size, on the GPU and on one CPU thread.
"""

from __future__ import annotations

import json
import statistics
import time

import numpy as np
import torch

from rerank.config import Config
from rerank.data import io
from rerank.data.extra import collection_path
from rerank.data.splits import split_spec

DEPTHS = (20, 50, 100)
WARMUP = 3
HEADS = {"anchor 64x1": (64, 2, 256, 1), "default 256x1": (256, 4, 1024, 1), "M 256x2": (256, 4, 1024, 2),
         "L 512x2": (512, 8, 2048, 2), "XL 512x3": (512, 8, 2048, 3)}


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_reranker(cfg: Config, encoder, device, split: str = "dl19") -> dict:
    cands = io.read_candidates(cfg.candidates_dir / f"{split}.tsv")
    queries = split_spec(cfg, split).queries()
    text = io.load_collection(collection_path(cfg, split), {c.pid for cs in cands.values() for c in cs})
    bs = cfg.backbone.batch_size
    out = {}
    for depth in DEPTHS:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        ms = []
        for n, (q, cs) in enumerate(cands.items()):
            ps = [text[c.pid] for c in cs[:depth]]
            _sync(device); t = time.perf_counter()
            for i in range(0, len(ps), bs):
                encoder.score_pairs([queries[q]] * len(ps[i:i + bs]), ps[i:i + bs])
            _sync(device)
            if n >= WARMUP:
                ms.append(1000 * (time.perf_counter() - t))
        out[depth] = {"queries": len(ms), "ms_median": round(statistics.median(ms), 1),
                      "ms_p95": round(float(np.percentile(ms, 95)), 1),
                      "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None}
        print(f"[latency {cfg.backbone.tag}] depth {depth}: {out[depth]}", flush=True)
    return out


def time_heads(in_dim: int, device, reps: int = 200) -> dict:
    from rerank.models.head import CandidateBlock
    res = {}
    for name, (w, h, ff, blocks) in HEADS.items():
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Linear(in_dim + 3, w),
                                  *[_Block(CandidateBlock(w, h, ff, 0.0)) for _ in range(blocks)]).to(device).eval()
        x = torch.randn(1, 33, in_dim + 3, device=device)
        params = sum(p.numel() for p in net.parameters())
        with torch.inference_mode():
            for _ in range(10):
                net(x)
            _sync(device); t = time.perf_counter()
            for _ in range(reps):
                net(x)
            _sync(device)
        res[name] = {"params_m": round(params / 1e6, 2), "ms_per_query": round(1000 * (time.perf_counter() - t) / reps, 3)}
    return res


class _Block(torch.nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, x):
        return self.blk(x, torch.ones(x.shape[:2], dtype=torch.bool, device=x.device))


def run(cfg: Config, encoder, device, split: str = "dl19") -> dict:
    res = {"backbone": cfg.backbone.tag, "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
           "dtype": str(next(iter(encoder.model.parameters())).dtype), "batch_size": cfg.backbone.batch_size,
           "split": split, "reranker": time_reranker(cfg, encoder, device, split)}
    res["head_gpu" if device.type == "cuda" else "head_cpu"] = time_heads(encoder.hidden_size, device)
    torch.set_num_threads(1)
    res["head_cpu_1thread"] = time_heads(encoder.hidden_size, torch.device("cpu"), reps=50)
    out = cfg.work / "latency" / f"{cfg.backbone.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    return res
