"""Candidate-aware ranking on dense graded labels (reviewer's plan, 14 Dec 2026): can a head over frozen rerankers
improve the ORDER once it learns from dense graded TREC DL labels and from two backbones at once?

Inputs per candidate (same 100 official candidates per query for every backbone, cache order): each backbone's
[CLS] vector and raw score r. Labels: TREC grades 0-3 (unjudged = 0 for ranking metrics; excluded from grade loss).
Fit DL22/23, select DL21, test DL19/DL20 (nDCG@10, trec_eval gain = grade, within the 100-candidate pool).

Rows
  frozen-<a>, frozen-<b>   each reranker's own order
  fuse-equal               z(r_a) + z(r_b)   (z = calib-free per-split standardisation over all pairs of DL22/23)
  fuse-global              z(r_a) + w z(r_b), w by grid on DL22/23 nDCG@10
  fuse-oracle              best w per query in hindsight (upper bound for adaptive fusion; analysis only)
  rank-ffn                 residual score on fuse-global from a per-candidate MLP (+ pool mean), no attention
  rank-att                 residual score from candidate attention (384 x 2, 8 heads, dropout 0.15)
  rank-att-<a>only         the same on backbone a alone, residual on its own score (is the second backbone needed?)
  rank-att-grade           rank-att ordered by its expected grade sum_g g P(g) instead of the residual score
Loss: 0.5 grade cross-entropy (judged rows) + 0.4 LambdaRank (|delta nDCG@10|-weighted pairwise logistic) +
0.1 binary BCE (grade >= 2), each per query. Residual and grade outputs start at zero (step 0 = fuse-global).
Seeds 13-17, steps 0/100/300/500, lr 3e-4; per row the step with the best seed-averaged DL21 nDCG@10 (ties:
earlier). Test metrics are averaged over seeds per query; paired bootstrap vs frozen-<a> and vs fuse-global.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
from torch import nn

from rerank.config import Config
from rerank.data import io

TRAIN, SELECT, TEST = ("dl22", "dl23"), "dl21", ("dl19", "dl20")
SEEDS, STEPS, LR, QPS, K = (13, 14, 15, 16, 17), (0, 100, 300, 500), 3e-4, 8, 10
WEIGHTS = np.round(np.arange(0, 3.01, 0.1), 2)


class Pools:
    """Aligned candidates of one split for several backbones."""

    def __init__(self, cfg: Config, tags: list[str], split: str) -> None:
        self.name = split
        feats, rs, ref = [], [], None
        for t in tags:
            d = cfg.work / "features" / t / split
            cands = io.read_candidates(d / "pairs.tsv")
            if ref is None:
                ref = cands
            elif [c.pid for v in cands.values() for c in v] != [c.pid for v in ref.values() for c in v]:
                raise ValueError(f"{t}/{split}: candidates differ from {tags[0]}")
            v = np.load(d / "vectors.npy", mmap_mode="r")
            feats.append(v); rs.append(np.load(d / "scores.npy").astype(np.float32))
        self.qids = list(ref)
        n, w = len(self.qids), max(len(v) for v in ref.values())
        self.valid = torch.zeros(n, w, dtype=torch.bool)
        self.g = torch.full((n, w), -1, dtype=torch.long)
        self.r = torch.zeros(len(tags), n, w)
        self.h = [torch.zeros(n, w, f.shape[1]) for f in feats]
        i0 = 0
        for i, q in enumerate(self.qids):
            k = len(ref[q])
            self.valid[i, :k] = True
            self.g[i, :k] = torch.tensor([c.grade for c in ref[q]])
            for b in range(len(tags)):
                self.r[b, i, :k] = torch.from_numpy(rs[b][i0:i0 + k])
                x = np.asarray(feats[b][i0:i0 + k], dtype=np.float32)
                self.h[b][i, :k] = torch.from_numpy(np.where(np.isfinite(x), x, 0))
            i0 += k
        self.gain = self.g.clamp(min=0).float() * self.valid
        ideal = torch.sort(self.gain, 1, descending=True).values[:, :K]
        self.idcg = (ideal / torch.log2(torch.arange(2, K + 2).float())).sum(1)


def ndcg(score: torch.Tensor, p: Pools) -> np.ndarray:
    s = score.masked_fill(~p.valid, -1e9)
    top = torch.argsort(s, 1, descending=True)[:, :K]
    dcg = (torch.gather(p.gain, 1, top) / torch.log2(torch.arange(2, K + 2).float())).sum(1)
    return torch.where(p.idcg > 0, dcg / p.idcg.clamp(min=1e-9), torch.zeros_like(dcg)).numpy()


def bootstrap(a, b, reps=2000, seed=13):
    d = np.asarray(a) - np.asarray(b)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975)),
            "p_le0": float((bs <= 0).mean())}


class Ranker(nn.Module):
    def __init__(self, dims: list[int], kind: str, width: int = 384, depth: int = 2) -> None:
        super().__init__()
        self.kind = kind
        self.proj = nn.ModuleList(nn.Sequential(nn.LayerNorm(d + 1), nn.Linear(d + 1, width)) for d in dims)
        self.mix = nn.Sequential(nn.GELU(), nn.Dropout(0.15))
        if kind == "att":
            layer = nn.TransformerEncoderLayer(width, 8, 4 * width, dropout=0.15, batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
            self.glob = nn.Linear(width, width)                      # global pool context added to every candidate
        else:
            self.body = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Dropout(0.15), nn.Linear(width, width), nn.GELU())
        self.delta, self.grade = nn.Linear(width, 1), nn.Linear(width, 4)
        for m in (self.delta, self.grade):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, hs, rs, valid):
        x = self.mix(sum(p(torch.cat([h, r.unsqueeze(-1)], -1)) for p, h, r in zip(self.proj, hs, rs)))
        m = valid.unsqueeze(-1).float()
        pooled = (x * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
        if self.kind == "att":
            x = self.body(x + self.glob(pooled), src_key_padding_mask=~valid)
        else:
            x = self.body(torch.cat([x, pooled.expand_as(x)], -1))
        return self.delta(x).squeeze(-1), self.grade(x)


def lambdarank(s: torch.Tensor, gain: torch.Tensor, valid: torch.Tensor, idcg: torch.Tensor) -> torch.Tensor:
    rank = torch.argsort(torch.argsort(s.detach().masked_fill(~valid, -1e9), 1, descending=True), 1)
    disc = torch.where(rank < K, 1 / torch.log2(rank.float() + 2), torch.zeros_like(rank, dtype=torch.float))
    dg = gain.unsqueeze(2) - gain.unsqueeze(1)
    w = (dg * (disc.unsqueeze(2) - disc.unsqueeze(1))).abs() / idcg.clamp(min=1e-9).view(-1, 1, 1)
    pair = (dg > 0) & valid.unsqueeze(2) & valid.unsqueeze(1)
    loss = nn.functional.softplus(-(s.unsqueeze(2) - s.unsqueeze(1))) * w * pair
    return (loss.sum((1, 2)) / pair.sum((1, 2)).clamp(min=1)).mean()


def z(r: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    return (r - mu) / sd


def run(cfg: Config, tags: tuple[str, str]) -> dict:
    name = "+".join(tags)
    out = cfg.work / "drank" / name
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    t0 = time.time()
    log(f"== dense candidate-aware ranking on {name} ({time.strftime('%F %T')})")
    sp = {n: Pools(cfg, list(tags), n) for n in TRAIN + (SELECT,) + TEST}
    log("queries: " + ", ".join(f"{n} {len(p.qids)}" for n, p in sp.items()))
    allr = torch.cat([torch.stack([p.r[b][p.valid] for b in range(2)], 1) for n, p in sp.items() if n in TRAIN])
    mu, sd = allr.mean(0), allr.std(0).clamp(min=1e-6)
    zr = {n: torch.stack([z(p.r[b], mu[b], sd[b]) for b in range(2)]) for n, p in sp.items()}
    fuse = lambda n, w: zr[n][0] + w * zr[n][1]
    tr_nd = {w: float(np.mean(np.concatenate([ndcg(fuse(n, w), sp[n]) for n in TRAIN]))) for w in WEIGHTS}
    wg = max(WEIGHTS, key=lambda w: (tr_nd[w], -abs(w - 1)))
    log(f"global fusion weight on DL22/23: {wg} (nDCG@10 {tr_nd[wg]:.4f}; equal {tr_nd[1.0]:.4f}; "
        f"{tags[0]} alone {tr_nd[0.0]:.4f})")
    per_q = {}                                                    # per-query nDCG@10 per row and split
    for n in sp:
        per_q.setdefault(f"frozen-{tags[0]}", {})[n] = ndcg(sp[n].r[0], sp[n])
        per_q.setdefault(f"frozen-{tags[1]}", {})[n] = ndcg(sp[n].r[1], sp[n])
        per_q.setdefault("fuse-equal", {})[n] = ndcg(fuse(n, 1.0), sp[n])
        per_q.setdefault("fuse-global", {})[n] = ndcg(fuse(n, wg), sp[n])
        per_q.setdefault("fuse-oracle", {})[n] = np.max(np.stack([ndcg(fuse(n, w), sp[n]) for w in WEIGHTS]), 0)
    base = {n: fuse(n, wg) for n in sp}
    rows = {"rank-ffn": ("ffn", (0, 1), "delta"), "rank-att": ("att", (0, 1), "delta"),
            f"rank-att-{tags[0]}only": ("att", (0,), "delta"), "rank-att-grade": ("att", (0, 1), "grade")}
    chosen = {}
    for row, (kind, use, mode) in rows.items():
        f = out / f"scores_{row}.pt"
        if f.exists():
            scores = torch.load(f)
        else:
            scores = {}
            for seed in SEEDS:
                scores[seed] = train(row, kind, use, mode, sp, base, zr, seed, log)
            torch.save(scores, f)
        sel = {st: float(np.mean([ndcg(scores[s][st][SELECT], sp[SELECT]).mean() for s in SEEDS])) for st in STEPS}
        best = max(STEPS, key=lambda st: (round(sel[st], 6), -st))
        chosen[row] = {"step": best, "dl21_by_step": {st: round(v, 4) for st, v in sel.items()}}
        log(f"{row}: chosen step {best} (DL21 nDCG@10 by step {chosen[row]['dl21_by_step']})")
        per_q[row] = {n: np.mean([ndcg(scores[s][best][n], sp[n]) for s in SEEDS], 0) for n in (SELECT,) + TEST}
    res = {"backbones": list(tags), "global_weight": float(wg), "train_ndcg_by_weight": {str(w): round(v, 4) for w, v in tr_nd.items()},
           "chosen": chosen, "rows": {}}
    ref_a, ref_g = f"frozen-{tags[0]}", "fuse-global"
    for row, d in per_q.items():
        r = {n: float(d[n].mean()) for n in (SELECT,) + TEST if n in d}
        pooled = np.concatenate([d[n] for n in TEST])
        r["pooled"] = float(pooled.mean())
        for ref in (ref_a, ref_g):
            rp = np.concatenate([per_q[ref][n] for n in TEST])
            r[f"vs_{ref}"] = {**{n: bootstrap(d[n], per_q[ref][n]) for n in TEST}, "pooled": bootstrap(pooled, rp)}
        res["rows"][row] = r
    res["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "tables.md").write_text(tables(res, ref_a, ref_g))
    log(f"== done in {res['seconds']}s -> {out}/results.json, tables.md")
    return {k: v["pooled"] for k, v in res["rows"].items()}


def train(row, kind, use, mode, sp, base, zr, seed, log) -> dict:
    torch.manual_seed(seed)
    m = Ranker([sp[TRAIN[0]].h[b].shape[-1] for b in use], kind)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    tq = [(n, i) for n in TRAIN for i in range(len(sp[n].qids))]
    snaps = {}

    def score(n, ids=None):
        p = sp[n]; ids = torch.arange(len(p.qids)) if ids is None else ids
        d, g = m([p.h[b][ids] for b in use], [zr[n][b][ids] for b in use], p.valid[ids])
        s = (base[n] if len(use) == 2 else zr[n][use[0]])[ids] + d     # single-backbone rows: that backbone's score
        return s, g

    def snap(st):
        m.eval()
        with torch.no_grad():
            out = {}
            for n in (SELECT,) + TEST:
                s, g = score(n)
                if mode == "grade":                               # expected grade, fused score breaks ties
                    s = (torch.softmax(g, -1) * torch.arange(4.0)).sum(-1) + 1e-3 * s
                out[n] = s
            snaps[st] = out
        m.train()
    snap(0)
    t0 = time.time()
    for step in range(1, STEPS[-1] + 1):
        pick = rng.choice(len(tq), QPS, replace=False)
        tot, parts = 0.0, {}
        for n in TRAIN:
            ids = torch.tensor([tq[k][1] for k in pick if tq[k][0] == n], dtype=torch.long)
            if not len(ids):
                continue
            p = sp[n]
            s, g = score(n, ids)
            v, j = p.valid[ids], (p.g[ids] >= 0) & p.valid[ids]
            ce = nn.functional.cross_entropy(g.reshape(-1, 4), p.g[ids].clamp(min=0).reshape(-1), reduction="none").view_as(v)
            l_g = ((ce * j).sum(1) / j.sum(1).clamp(min=1)).mean()
            l_r = lambdarank(s, p.gain[ids], v, p.idcg[ids])
            y = (p.g[ids] >= 2).float()
            bce = nn.functional.binary_cross_entropy_with_logits(s, y, reduction="none")
            l_b = ((bce * j).sum(1) / j.sum(1).clamp(min=1)).mean()
            frac = len(ids) / QPS
            tot = tot + frac * (0.5 * l_g + 0.4 * l_r + 0.1 * l_b)
            for k, val in (("grade", l_g), ("lambda", l_r), ("bce", l_b)):
                parts[k] = parts.get(k, 0.0) + frac * float(val.detach())
        opt.zero_grad(); tot.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step in STEPS:
            snap(step)
            log(f"  {row} s{seed} step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                + f" ({time.time() - t0:.0f}s)")
    return snaps


def tables(res: dict, ref_a: str, ref_g: str) -> str:
    L = [f"# Dense candidate-aware ranking: {' + '.join(res['backbones'])}", "",
         f"nDCG@10 within the 100 official candidates (gain = grade). Fit DL22/23, select DL21, test DL19/DL20; "
         f"global fusion weight {res['global_weight']}. fuse-oracle = best weight per query in hindsight (upper bound). "
         "Differences: seed-averaged per query, 95% paired bootstrap.", "",
         f"| row | step | DL21 (sel.) | DL19 | DL20 | pooled | vs {ref_a} [95% CI] | vs {ref_g} [95% CI] |",
         "|---|---|---|---|---|---|---|---|"]
    ci = lambda x: f"{x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
    for row, r in res["rows"].items():
        st = res["chosen"].get(row, {}).get("step", "-")
        L.append(f"| {row} | {st} | {r.get('dl21', float('nan')):.4f} | {r['dl19']:.4f} | {r['dl20']:.4f} | "
                 f"{r['pooled']:.4f} | {ci(r[f'vs_{ref_a}']['pooled'])} | {ci(r[f'vs_{ref_g}']['pooled'])} |")
    return "\n".join(L) + "\n"
