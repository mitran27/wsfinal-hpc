"""Stacked features of two frozen rerankers: one LayaRanker-Q head reads both.

A stack is a virtual frozen reranker. Per (query, passage) pair it has

    h = [h_A ; h_B ; z_B]      the two rerankers' pair vectors and B's score standardised on calib
    r = r_A                    reranker A's score: the ranking, the pools and the Platt start stay A's

so a stacked decision head differs from A's own heads only in what it reads (report tests S1, S2), while the ranker
heads (attn_rank*) may reorder with both models. Pre-registered pair: A = the best seldev ranker (Ettin-400m,
MRR@10 0.670), B = the best of the other family (Qwen3-Reranker-4B, 0.637): an encoder and an LLM reranker.
Built from the two cached feature folders on CPU (work/features/<stack>/<split>/, same files as any reranker).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from rerank.config import Config

STACKS = {"stack-ettin400-qwen4b": ("ettin-reranker-400m-v1-L512", "qwen3-reranker-4b-L512"),
          # added after wave 3 phase 1-2: BGE-M3 was the best single backbone for decisions (seldev F1 0.617, hurdle
          # Brier 0.00520) while Qwen3-4B added ~nothing to Ettin in the first stack; Ettin keeps the ranking
          "stack-ettin400-bgem3": ("ettin-reranker-400m-v1-L512", "bge-reranker-v2-m3-L512")}
CHUNK = 65536
SKIP = ("qtrain58",)            # stacks train on qtrain only (qtrain58 stacked would be ~42 GB of features)


def parts(cfg: Config, tag: str) -> tuple[str, str] | None:
    """The two rerankers of a stack (its stack.json, else the registry); None for an ordinary reranker."""
    name = tag.split("+")[0]
    p = cfg.work / "features" / name / "stack.json"
    if p.exists():
        return tuple(json.loads(p.read_text())["parts"])
    return STACKS.get(name)


def build(cfg: Config, name: str, pair: tuple[str, str] | None = None) -> dict:
    """Write every split both rerankers have finished caching, except SKIP (already built splits are skipped)."""
    from rerank.q.store import write_json
    a, b = pair or STACKS[name]
    fa, fb, out = (cfg.work / "features" / t for t in (a, b, name))
    rb = np.load(fb / "calib" / "scores.npy").astype(np.float64)
    dims = [int(np.load(f / "calib" / "vectors.npy", mmap_mode="r").shape[1]) for f in (fa, fb)] + [1]
    info = {"parts": [a, b], "score": a, "z_mean": float(rb.mean()), "z_std": float(rb.std()) or 1.0, "dims": dims}
    old = out / "stack.json"
    if old.exists() and json.loads(old.read_text()) != info:
        raise ValueError(f"{out} was built from other parts or calib statistics; remove it to rebuild")
    built = []
    for sp in sorted(d.name for d in fa.iterdir() if d.name not in SKIP and (d / "meta.json").exists()
                     and (fb / d.name / "meta.json").exists()):
        o = out / sp
        if (o / "meta.json").exists():
            continue
        if (fa / sp / "pairs.tsv").read_bytes() != (fb / sp / "pairs.tsv").read_bytes():
            raise ValueError(f"{sp}: {a} and {b} cached different pairs")
        va, vb = np.load(fa / sp / "vectors.npy", mmap_mode="r"), np.load(fb / sp / "vectors.npy", mmap_mode="r")
        ra = np.load(fa / sp / "scores.npy").astype(np.float32)
        zb = ((np.load(fb / sp / "scores.npy").astype(np.float64) - info["z_mean"]) / info["z_std"]).astype(np.float16)
        n, ha, hb = len(ra), va.shape[1], vb.shape[1]
        if not (len(va) == len(vb) == len(zb) == n):
            raise ValueError(f"{sp}: row counts differ")
        o.mkdir(parents=True, exist_ok=True)
        tmp = o / f"vectors.{os.getpid()}.partial.npy"
        v = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, ha + hb + 1))
        for i in range(0, n, CHUNK):
            j = min(n, i + CHUNK)
            v[i:j, :ha], v[i:j, ha:ha + hb], v[i:j, -1] = va[i:j], vb[i:j], zb[i:j]
        v.flush()
        del v
        os.replace(tmp, o / "vectors.npy")
        np.save(o / "scores.npy", ra)
        shutil.copy(fa / sp / "pairs.tsv", o / "pairs.tsv")
        write_json(o / "meta.json", {"backbone": name, "hidden": ha + hb + 1, "pairs": n, "parts": [a, b],
                                     "queries": json.loads((fa / sp / "meta.json").read_text()).get("queries"),
                                     "seconds": json.loads((fa / sp / "meta.json").read_text())["seconds"]
                                     + json.loads((fb / sp / "meta.json").read_text())["seconds"]})
        built.append(sp)
    write_json(old, info)
    return {"stack": name, "built": built, **info}


class StackedFrozen:
    """Live encoder for a stacked model folder: both frozen rerankers on the same pairs, h = [h_A ; h_B ; z_B], r = r_A
    (h is rounded to float16 by the caller, exactly as the caches were written)."""

    def __init__(self, enc_a, enc_b, z_mean: float, z_std: float) -> None:
        self.a, self.b, self.z_mean, self.z_std = enc_a, enc_b, z_mean, z_std
        self.hidden_size = enc_a.hidden_size + enc_b.hidden_size + 1

    def score_pairs(self, queries: list[str], passages: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        ha, ra = self.a.score_pairs(queries, passages)
        hb, rb = self.b.score_pairs(queries, passages)
        zb = torch.from_numpy(((rb.double().cpu().numpy() - self.z_mean) / self.z_std)    # the cache's own rounding
                              .astype(np.float16).astype(np.float32)).to(ha.device)
        return torch.cat([ha.float(), hb.float(), zb[:, None]], 1), ra.float()
