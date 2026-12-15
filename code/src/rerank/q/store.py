"""Cached pairs of one frozen reranker, grouped into pools.

A pool is a list of cache rows of one query. Pool kinds:
    ord   an ordinary pool (training: up to 32 or a nested 16; eval: the BM25 top 100)
    p0    positive-removed: the ordinary pool minus every judged positive (weak "nothing relevant" label)
    p1    depth-matched counterpart of p0: the ordinary pool minus as many distractors as p0 lost positives,
          so pool size cannot reveal which of the two had its positives removed
    sub   TREC DL fully judged subpool: the judged passages inside the BM25 top 100
    zero  TREC DL zero-relevant counterfactual: the 10 highest-r judged non-relevant (grade < 2) passages
    zpos  its matched positive pool: `zero` with its lowest-r member replaced by the highest-r relevant passage
The sub/zero/zpos rules are fixed here, before any head is evaluated on TREC DL (proposal section 4).
"""

from __future__ import annotations

import json
import os
import random
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from rerank.data import io

ZERO_SIZE = 10


@dataclass
class Pool:
    qid: str
    kind: str
    rows: np.ndarray          # cache row indices, in cache (BM25) order


class Cache:
    """vectors.npy + scores.npy + pairs.tsv of one split, loaded into memory (or memory-mapped, RERANK_Q_MMAP=1)."""

    mmap, nonfinite = False, 0                                   # defaults for in-memory caches built by hand (predict)
    qf = None                                                    # query features (rerank.q.qfeat.load), ablation only

    def __init__(self, directory: Path, device: torch.device | None = None) -> None:
        self.dir = Path(directory)
        # RERANK_Q_MMAP=1 (CPU nodes with little RAM): vectors stay on disk and are paged in as pools are read (a pool
        # is a contiguous block of rows, so reads are sequential); results are identical
        self.mmap = os.environ.get("RERANK_Q_MMAP") == "1" and (device is None or torch.device(device).type == "cpu")
        self.vec = np.load(self.dir / "vectors.npy", mmap_mode="r" if self.mmap else None)
        self.r = np.load(self.dir / "scores.npy").astype(np.float32)
        self.qids, self.pids, self.grades, self.by_qid = [], [], [], {}
        for qid, cands in io.read_candidates(self.dir / "pairs.tsv").items():
            start = len(self.pids)
            self.pids += [c.pid for c in cands]
            self.grades += [c.grade for c in cands]
            self.by_qid[qid] = np.arange(start, len(self.pids))
        self.grades = np.asarray(self.grades)
        if len(self.pids) != len(self.r) or len(self.r) != len(self.vec):
            raise ValueError(f"{self.dir}: pairs {len(self.pids)}, scores {len(self.r)}, vectors {len(self.vec)}")
        self.dim = int(self.vec.shape[1])
        bad = 0                                                  # float16 storage: activations > 65504 become inf
        for s in range(0, len(self.vec), 65536):
            chunk = self.vec[s:s + 65536]
            m = ~np.isfinite(chunk)
            if m.any():
                if not self.mmap and not self.vec.flags.writeable:
                    self.vec = np.array(self.vec)
                    chunk = self.vec[s:s + 65536]
                if not self.mmap:                                # memory-mapped: zeroed per batch in rows()
                    chunk[m] = 0
                bad += int(m.sum())
        if bad:
            print(f"[cache {self.dir.name}] {bad} non-finite feature values set to 0", flush=True)
        self.nonfinite = bad
        self.device = device
        if self.mmap:                                            # read-only map: torch only reads it
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self.tvec = torch.from_numpy(self.vec)
        else:
            self.tvec = torch.from_numpy(self.vec) if device is None else torch.from_numpy(self.vec).to(device)
        self.tr = torch.from_numpy(self.r) if device is None else torch.from_numpy(self.r).to(device)

    def rows(self, rows: np.ndarray) -> np.ndarray:
        """Feature rows as an array, non-finite values zeroed (memory-mapped caches are fixed here, not on load)."""
        v = np.asarray(self.vec[rows])
        return np.where(np.isfinite(v), v, 0).astype(v.dtype) if self.mmap and self.nonfinite else v

    # ------------------------------------------------------------------ pools
    def eval_pools(self, depth: int = 100) -> list[Pool]:
        return [Pool(q, "ord", rows[:depth]) for q, rows in self.by_qid.items()]

    def counterfactual_pools(self, threshold: int = 1, seed: int = 13) -> list[Pool]:
        """p0/p1 pairs for every query with a judged positive (used for post-hoc fitting on calib)."""
        rng = random.Random(seed)
        out = []
        for q, rows in self.by_qid.items():
            pair = make_p0_p1(rows, self.grades[rows], threshold, rng)
            if pair:
                out += [Pool(q, "p0", pair[0]), Pool(q, "p1", pair[1])]
        return out

    def dl_subpools(self, threshold: int = 2) -> list[Pool]:
        """Fully judged subpools and zero-relevant counterfactuals (frozen construction, see module doc)."""
        out = []
        for q, rows in self.by_qid.items():
            g = self.grades[rows]
            judged = rows[g >= 0]
            if len(judged):
                out.append(Pool(q, "sub", judged))
            nonrel = rows[(g >= 0) & (g < threshold)]
            rel = rows[g >= threshold]
            if len(nonrel) >= ZERO_SIZE:
                zero = nonrel[np.argsort(-self.r[nonrel], kind="stable")[:ZERO_SIZE]]
                out.append(Pool(q, "zero", np.sort(zero)))
                if len(rel):
                    top_rel = rel[np.argmax(self.r[rel])]
                    keep = zero[np.argsort(-self.r[zero], kind="stable")[:ZERO_SIZE - 1]]
                    out.append(Pool(q, "zpos", np.sort(np.append(keep, top_rel))))
        return out

    # ------------------------------------------------------------------ batches
    def batch(self, pools: list[Pool], device: torch.device, extra: dict | None = None) -> dict:
        width = max(len(p.rows) for p in pools)
        idx = torch.zeros(len(pools), width, dtype=torch.long)
        valid = torch.zeros(len(pools), width, dtype=torch.bool)
        for i, p in enumerate(pools):
            idx[i, :len(p.rows)] = torch.from_numpy(p.rows)
            valid[i, :len(p.rows)] = True
        idx_d = idx.to(self.tvec.device)
        feats = self.tvec[idx_d].float().to(device)
        if self.mmap and self.nonfinite:
            feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        r = self.tr[idx_d].float().to(device)
        grades = torch.from_numpy(self.grades)[idx].masked_fill(~valid, -1)
        out = {"feats": feats, "r": r, "valid": valid.to(device), "grades": grades.to(device), "idx": idx,
               "pools": pools}
        if self.qf is not None:                               # per-pool query features (query-conditioning ablation)
            missing = [p.qid for p in pools if p.qid not in self.qf["row"]]
            if missing:
                raise KeyError(f"{self.dir}: no query features for {len(missing)} pools, e.g. {missing[0]}")
            qi = np.array([self.qf["row"][p.qid] for p in pools])
            out["q"] = {k: torch.from_numpy(self.qf[k][qi]).to(device) for k in ("emb", "emb_x", "scal")}
        for name, arr in (extra or {}).items():               # per-row arrays (teacher targets etc.)
            t = torch.from_numpy(arr)[idx]
            out[name] = t.to(device)
        return out


def make_p0_p1(rows: np.ndarray, grades: np.ndarray, threshold: int, rng: random.Random):
    pos = rows[grades >= threshold]
    rest = rows[grades < threshold]
    if len(pos) == 0 or len(rest) <= len(pos):
        return None
    p0 = rest
    drop = set(rng.sample(list(rest), len(pos)))
    p1 = np.array([x for x in rows if x not in drop])
    return np.sort(p0), np.sort(p1)


class TrainSampler:
    """Training pools from the qtrain cache: ordinary pools at nested sizes 16/32, plus p0/p1 pairs."""

    def __init__(self, cache: Cache, threshold: int = 1, sizes=(16, 32), cf_rate: float = 0.5,
                 seed: int = 13) -> None:
        self.c, self.t, self.sizes, self.cf_rate = cache, threshold, sizes, cf_rate
        self.rng = random.Random(seed)
        self.qids = list(cache.by_qid)

    def pools(self, n_queries: int) -> list[Pool]:
        out = []
        for q in self.rng.sample(self.qids, n_queries):
            rows = self.c.by_qid[q]
            g = self.c.grades[rows]
            size = self.rng.choice(self.sizes)
            if len(rows) > size:                                 # nested: keep positives, sample distractors
                pos = rows[g >= self.t]
                rest = [x for x in rows if x not in set(pos)]
                keep = set(pos[:size]) | set(self.rng.sample(rest, size - min(len(pos), size)))
                rows = np.array([x for x in rows if x in keep])
                g = self.c.grades[rows]
            out.append(Pool(q, "ord", rows))
            if self.rng.random() < self.cf_rate:
                pair = make_p0_p1(rows, g, self.t, self.rng)
                if pair:
                    out += [Pool(q, "p0", pair[0]), Pool(q, "p1", pair[1])]
        return out


def write_json(path: Path, obj) -> None:
    """Atomic (temp file + rename): concurrent Slurm jobs share work/teachers and work/q."""
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)
