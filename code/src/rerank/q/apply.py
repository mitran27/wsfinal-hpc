"""Apply every trained LayaRanker-Q head, unchanged, to pools it was not trained or selected on (proposal section 4).

For one backbone, and for each training sample whose heads exist (work/q/<tag> and work/q/<tag>+qtrain58):
    extra splits   every cached split from rerank.data.extra (BEIR / FreshStack / BRIGHT transfer, dense and hybrid
                   first-stage pools for dev / dl19 / dl20)
    depth          dev / dl19 / dl20 BM25 pools cut to the first-stage top 20 and 50 (`<split>@<depth>`)
    shuffle        dl19 pools in 3 random orders: max |change| of every passage logit and set logit (should be ~0)
    cost           head forward time per query (pool of 100) at batch 1 and 128, and peak GPU memory
Exports go next to the head's other splits (<model>/<split>.npz); finished files are skipped, so a rerun resumes.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from rerank.config import Config
from rerank.data.extra import EXTRA_SPLITS, is_external
from rerank.q.head import QCOND, QHead
from rerank.q.store import Cache, Pool, write_json
from rerank.q.train import head_outputs, save_export, to_export

DEPTHS = (20, 50)
DEPTH_SPLITS = ("dev", "dl19", "dl20")


def _pools(cache: Cache, split: str, depth: int = 100) -> list[Pool]:
    pools = cache.eval_pools(depth)
    base = split.split("@")[0].split("-")[0]
    if base in ("dl19", "dl20") or is_external(split):
        thr = 2 if base in ("dl19", "dl20") else 1
        if depth < 100:                       # judged subpools of the cut pool only
            keep = {p.qid: set(p.rows.tolist()) for p in pools}
            sub = [Pool(p.qid, p.kind, np.array([r for r in p.rows if r in keep[p.qid]], dtype=p.rows.dtype))
                   for p in cache.dl_subpools(thr) if p.kind == "sub"]
            pools += [p for p in sub if len(p.rows)]
        else:
            pools += cache.dl_subpools(thr)
    return pools


def _heads(cfg: Config, tag: str):
    for d in sorted(cfg.work.glob(f"q/{tag}*")):
        if d.name != tag and not d.name.startswith(f"{tag}+"):
            continue
        for m in sorted(d.iterdir()):
            if (m / "head.pt").exists() and (m / "meta.json").exists():
                if json.loads((m / "meta.json").read_text()).get("variant") in QCOND:
                    continue                                     # query-conditioning ablation: in-domain splits only
                yield m


def _load(mdir, device) -> tuple[QHead, dict]:
    ck = torch.load(mdir / "head.pt", map_location="cpu")
    h = QHead(ck["in_dim"], ck["variant"])
    h.load_state_dict(ck["state_dict"])
    return h.to(device).eval(), json.loads((mdir / "meta.json").read_text())


@torch.no_grad()
def _shuffle_gap(head: QHead, cache: Cache, device, seeds=(1, 2, 3)) -> float:
    pools = cache.eval_pools()
    ref = head_outputs(head, cache, pools, device)
    gap = 0.0
    for s in seeds:
        rng = np.random.default_rng(s)
        perms = [rng.permutation(len(p.rows)) for p in pools]
        out = head_outputs(head, cache, [Pool(p.qid, p.kind, p.rows[pm]) for p, pm in zip(pools, perms)], device)
        for i, pm in enumerate(perms):
            back = np.empty_like(out["z"][i])
            back[pm] = out["z"][i]
            gap = max(gap, float(np.abs(back - ref["z"][i]).max()))
        gap = max(gap, float(np.abs(out["set_logit"] - ref["set_logit"]).max()))
    return gap


@torch.no_grad()
def _cost(head: QHead, cache: Cache, device) -> dict:
    pools = cache.eval_pools()[:256]
    res = {}
    for bs in (1, 128):
        if device.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        head_outputs(head, cache, pools[:bs], device, bs=bs)                  # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        head_outputs(head, cache, pools, device, bs=bs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        res[f"ms_per_query_b{bs}"] = 1000 * (time.perf_counter() - t) / len(pools)
        if device.type == "cuda":
            res[f"peak_mb_b{bs}"] = torch.cuda.max_memory_allocated() / 2 ** 20
    return res


def stage_apply(cfg: Config, tag: str, device) -> dict:
    root = cfg.work / "features" / tag
    caches = {s: Cache(root / s) for s in EXTRA_SPLITS if (root / s / "scores.npy").exists()}
    base = {s: Cache(root / s) for s in DEPTH_SPLITS if (root / s / "scores.npy").exists()}
    jobs = [(s, c, 100) for s, c in caches.items()] + [(f"{s}@{d}", c, d) for s, c in base.items() for d in DEPTHS]
    report = {"backbone": tag, "splits": [j[0] for j in jobs], "models": {}}
    for mdir in _heads(cfg, tag):
        head, meta = _load(mdir, device)
        done, info = 0, {}
        for split, cache, depth in jobs:
            out = mdir / f"{split}.npz"
            if out.exists():
                continue
            pools = _pools(cache, split, depth)
            ex = to_export(cache, pools, head_outputs(head, cache, pools, device), meta | {"split": split, "depth": depth})
            save_export(ex, out)
            done += 1
        if "dl19" in base:
            info["shuffle_max_abs"] = _shuffle_gap(head, base["dl19"], device)
        if "dev" in base and mdir.name.endswith("-s13"):
            info["cost"] = _cost(head, base["dev"], device)
        info["new_exports"] = done
        report["models"][f"{mdir.parent.name}/{mdir.name}"] = info
        print(f"[apply {mdir.parent.name}/{mdir.name}] {done} new exports {info.get('shuffle_max_abs', '')}", flush=True)
    for s, c in {**caches, **base}.items():
        m = root / s / "meta.json"
        if m.exists():
            report.setdefault("encode", {})[s] = json.loads(m.read_text())
    write_json(cfg.work / "q" / tag / "apply.json", report)
    return {"backbone": tag, "models": len(report["models"]), "splits": len(jobs),
            "shuffle_max_abs": max([v.get("shuffle_max_abs", 0) for v in report["models"].values()] or [0])}
