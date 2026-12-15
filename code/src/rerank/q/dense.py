"""Main experiment (suggestions.md section 6): does a candidate-attention decision head earn its size once dense human
labels (TREC DL 2021-23) are available, and does a decision teacher add anything on top?

Every model outputs one probability per candidate of a natural pool (the backbone's 100 candidates, ranked by the
backbone's raw score r, which is never changed). From those: expected count = sum p, answerability = 1 - prod(1 - p),
and the cutoff k in 0..10 that maximises expected F1 (E[F1] ~ 2 sum_{i<=k} p_i / (k + sum p); k = 0 is worth
prod(1 - p)). Rows:

  platt        Platt scaling of r fitted on calib (sparse MS MARCO marks)                         reference 0
  offset       platt + one global logit offset fitted on DL22/23 (dense calibration alone)        reference 1
  scoreglm     offset + a pool-level shift from score statistics only (top r, gaps, reference count)
  ffn          matched pooled FFN: per-candidate MLP on [h, r] + the pool mean, no attention
  att-256x2 / att-512x2 / att-512x3   candidate attention (transformer blocks), width x depth
  att-512x3-nocount   the flagship without its pool-level count branch
  att-512x3+<teacher> the flagship + a teacher's expected count on its top-32 window (decision behaviour only)

Neural rows start exactly at `offset` (zero-initialised outputs), train with lr 1e-4 on DL22/23 (8 queries per
step; passage BCE on judged rows + log-count + answerability, each averaged per query), seeds 13-15, checkpoints
at steps 0/100/300/500. Selection on DL21 only: per row the checkpoint with the lowest seed-averaged count MAE
among those whose DL21 and seldev passage Brier stay within 2% of `offset`'s and whose DL21 answerability Brier is
at most 0.005 above it (ties: lower passage Brier, then earlier step); if none qualifies the row stays at step 0.
(Revised after the first run: requiring "no worse" on both Briers admitted no checkpoint on any backbone.)
Every trained row is also reported at its last step without selection (`<row>@500`), so the effect of training
is visible whatever the rule picks.
Test: DL19 and DL20 (never used for fitting or selection), paired query bootstrap vs `offset`, seeds averaged per
query first. Output work/dense/<backbone>/{results.json, tables.md, preds_<row>.npz}.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rerank.config import Config
from rerank.data.splits import split_spec
from rerank.q.decide import fit_platt_raw
from rerank.q.store import Cache

TRAIN, SELECT, TEST, GUARD = ("dl22", "dl23"), "dl21", ("dl19", "dl20"), "seldev"
SEEDS, STEPS, LR, QPS, KMAX, WINDOW = (13, 14, 15), (0, 100, 300, 500), 1e-4, 8, 10, 32
TOL_PASS, TOL_ANS = 1.02, 0.005   # selection slack vs offset: passage Brier x1.02 (DL21 and seldev), ans. Brier +0.005
SIZES = {"att-256x2": (256, 2), "att-512x2": (512, 2), "att-512x3": (512, 3)}
W_COUNT, W_ANS, W_TEACH = 1.0, 1.0, 0.5


# ----------------------------------------------------------------------------------------------------- data
class Split:
    """One split's natural pools as padded tensors: features, raw score, labels, validity."""

    def __init__(self, cfg: Config, tag: str, split: str, depth: int = 100) -> None:
        c = Cache(cfg.work / "features" / tag / split)
        self.name, self.thr = split, split_spec(cfg, split).threshold
        self.qids = list(c.by_qid)
        rows = [c.by_qid[q] for q in self.qids]
        rows = [rw[np.argsort(-c.r[rw], kind="stable")[:depth]] for rw in rows]     # ranked by r (never changed)
        n, w = len(rows), max(len(rw) for rw in rows)
        self.feats = torch.zeros(n, w, c.dim)
        self.r = torch.zeros(n, w)
        self.g = torch.full((n, w), -1, dtype=torch.long)
        self.valid = torch.zeros(n, w, dtype=torch.bool)
        self.pids = []
        for i, rw in enumerate(rows):
            k = len(rw)
            self.feats[i, :k] = torch.from_numpy(c.rows(rw).astype(np.float32))
            self.r[i, :k] = torch.from_numpy(c.r[rw])
            self.g[i, :k] = torch.from_numpy(c.grades[rw])
            self.valid[i, :k] = True
            self.pids.append([c.pids[j] for j in rw])
        self.rel = (self.g >= self.thr) & self.valid
        self.judged = (self.g >= 0) & self.valid
        self.n_rel = self.rel.sum(1).float()
        self.dim = c.dim

    def teacher(self, cfg: Config, name: str) -> torch.Tensor | None:
        """Teacher expected count per pool (its top-32 window mapped to our rows by pid), NaN where missing."""
        f = cfg.work / "teachers" / name / f"{self.name}.npz"
        if not f.exists():
            return None
        z = np.load(f, allow_pickle=False)
        offs, pid, probs = z["offs"], z["pid"], z["probs"]
        by_q = {str(q): (set(pid[offs[i]:offs[i + 1]].tolist()), probs[i]) for i, q in enumerate(z["qid"])}
        exp = torch.full((len(self.qids),), float("nan"))
        self.twin = torch.zeros_like(self.valid)                 # teacher window: rows the teacher saw
        for i, q in enumerate(self.qids):
            if q in by_q and not np.isnan(by_q[q][1][0]):
                exp[i] = float(by_q[q][1] @ np.arange(10))
                seen = by_q[q][0]
                for j, p in enumerate(self.pids[i]):
                    self.twin[i, j] = p in seen
        return exp


# ----------------------------------------------------------------------------------------------------- models
class Head(nn.Module):
    """Logit correction on top of the reference: per-candidate delta (+ a pool-level count shift)."""

    def __init__(self, dim: int, kind: str, width: int = 256, depth: int = 1, count: bool = True) -> None:
        super().__init__()
        self.kind, self.count = kind, count
        self.inp = nn.Sequential(nn.LayerNorm(dim + 1), nn.Linear(dim + 1, width), nn.GELU())
        if kind == "att":
            layer = nn.TransformerEncoderLayer(width, 8, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        else:                                                    # pooled FFN: candidate + pool mean, no attention
            self.body = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        self.delta = nn.Linear(width, 1)
        self.shift = nn.Linear(width, 1)
        for m in (self.delta, self.shift):                       # start exactly at the reference
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, feats, r, valid):
        x = self.inp(torch.cat([feats, r.unsqueeze(-1)], -1))
        m = valid.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        if self.kind == "att":
            x = self.body(x, src_key_padding_mask=~valid)
            pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        else:
            x = self.body(torch.cat([x, pooled.unsqueeze(1).expand_as(x)], -1))
        out = self.delta(x).squeeze(-1)
        if self.count:
            out = out + self.shift(pooled)
        return out


def pool_stats(logit: torch.Tensor, r: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Score-only pool features: top r, r1 - r2, r1 - r10, log reference count."""
    rr = r.masked_fill(~valid, -1e4)
    top = rr[:, :10]
    cnt = (torch.sigmoid(logit) * valid).sum(1)
    return torch.stack([top[:, 0], top[:, 0] - top[:, 1], top[:, 0] - top[:, 9], torch.log1p(cnt)], 1)


# ----------------------------------------------------------------------------------------------------- outputs
def outputs(logit: torch.Tensor, valid: torch.Tensor) -> dict:
    p = torch.sigmoid(logit) * valid
    log1m = torch.where(valid, torch.nn.functional.logsigmoid(-logit), torch.zeros_like(logit))
    return {"p": p, "count": p.sum(1), "ans": 1 - torch.exp(log1m.sum(1)), "log_none": log1m.sum(1)}


def losses(o: dict, logit: torch.Tensor, s: Split, idx: torch.Tensor, teach: torch.Tensor | None = None) -> dict:
    j, y = s.judged[idx], s.rel[idx].float()
    bce = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
    l_pass = ((bce * j).sum(1) / j.sum(1).clamp(min=1)).mean()
    l_cnt = ((torch.log1p(o["count"]) - torch.log1p(s.n_rel[idx])) ** 2).mean()
    has = (s.n_rel[idx] > 0).float()
    l_ans = nn.functional.binary_cross_entropy(o["ans"].clamp(1e-6, 1 - 1e-6), has)
    out = {"pass": l_pass, "count": l_cnt, "ans": l_ans}
    if teach is not None:
        t = teach[idx]
        ok = ~torch.isnan(t)
        if ok.any():
            cw = (o["p"] * s.twin[idx]).sum(1)                   # expected count on the teacher's window
            out["teach"] = ((torch.log1p(cw[ok]) - torch.log1p(t[ok])) ** 2).mean()
    return out


def cutoff(p: np.ndarray) -> int:
    """k in 0..KMAX maximising expected F1 (p in rank order)."""
    tot = p.sum()
    best, kb = float(np.prod(1 - p)), 0
    cs = np.cumsum(p)
    for k in range(1, min(KMAX, len(p)) + 1):
        v = 2 * cs[k - 1] / (k + tot)
        if v > best:
            best, kb = v, k
    return kb


def metrics(p: torch.Tensor, s: Split) -> dict:
    """Per-query metrics (arrays) for probabilities p [queries, width] in rank order."""
    p = p * s.valid
    cnt = p.sum(1)
    ans = 1 - torch.prod(1 - p, 1)
    j = s.judged
    pb = (((p - s.rel.float()) ** 2) * j).sum(1) / j.sum(1).clamp(min=1)
    f1 = []
    for i in range(len(s.qids)):
        pi = p[i][s.valid[i]].numpy()
        k = cutoff(pi)
        n = float(s.n_rel[i])
        hit = float(s.rel[i, :k].sum())
        f1.append((1.0 if n == 0 else 0.0) if k == 0 else 2 * hit / (k + n))
    return {"count_err": (cnt - s.n_rel).numpy(), "count_ae": (cnt - s.n_rel).abs().numpy(),
            "pass_brier": pb.numpy(), "ans_brier": ((ans - (s.n_rel > 0).float()) ** 2).numpy(),
            "f1": np.array(f1), "k": np.array([cutoff((p[i][s.valid[i]]).numpy()) for i in range(len(s.qids))])}


def summary(m: dict) -> dict:
    return {"count_mae": float(m["count_ae"].mean()), "count_signed": float(m["count_err"].mean()),
            "pass_brier": float(m["pass_brier"].mean()), "ans_brier": float(m["ans_brier"].mean()),
            "f1": float(m["f1"].mean()), "mean_k": float(m["k"].mean()), "abstain": float((m["k"] == 0).mean())}


def bootstrap(a: np.ndarray, b: np.ndarray, reps: int = 2000, seed: int = 13) -> dict:
    d = a - b
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (reps, len(d)))].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975))}


# ----------------------------------------------------------------------------------------------------- fitting
def fit_offset(ref: dict, splits: dict) -> float:
    """One global logit offset on DL22/23 judged passages (BCE, per-query averaged)."""
    d = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([d], max_iter=100)

    def closure():
        opt.zero_grad()
        tot = 0
        for n in TRAIN:
            s = splits[n]
            bce = nn.functional.binary_cross_entropy_with_logits(ref[n] + d, s.rel.float(), reduction="none")
            tot = tot + ((bce * s.judged).sum(1) / s.judged.sum(1).clamp(min=1)).mean()
        tot.backward()
        return tot
    opt.step(closure)
    return float(d.detach())


def fit_glm(ref: dict, splits: dict) -> tuple:
    feats = {n: pool_stats(ref[n], splits[n].r, splits[n].valid) for n in ref}
    x = torch.cat([feats[n] for n in TRAIN])
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    w = torch.zeros(4, requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)

    def closure():
        opt.zero_grad()
        tot = 0
        for n in TRAIN:
            s = splits[n]
            lg = ref[n] + (((feats[n] - mu) / sd) @ w + b).unsqueeze(1)
            o = outputs(lg, s.valid)
            ls = losses(o, lg, s, torch.arange(len(s.qids)))
            tot = tot + ls["pass"] + W_COUNT * ls["count"] + W_ANS * ls["ans"]
        tot = tot + 1e-3 * (w ** 2).sum()
        tot.backward()
        return tot
    opt.step(closure)
    return {n: ref[n] + (((feats[n] - mu) / sd) @ w.detach() + b.detach()).unsqueeze(1) for n in ref}


def train_head(row: str, splits: dict, ref: dict, teach: dict | None, seed: int, log) -> dict:
    """Returns {step: {split: probabilities}} for the checkpoint steps."""
    torch.manual_seed(seed)
    dim = splits[TRAIN[0]].dim
    if row.startswith("ffn"):
        head = Head(dim, "ffn", 512, 1)
    else:
        width, depth = SIZES[row.split("+")[0].replace("-nocount", "")]
        head = Head(dim, "att", width, depth, count="-nocount" not in row)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.01)
    rng = np.random.default_rng(seed)                           # same query batches for every row of a seed
    tq = [(n, i) for n in TRAIN for i in range(len(splits[n].qids))]
    snaps = {}

    def snap(step):
        head.eval()
        with torch.no_grad():
            snaps[step] = {n: torch.sigmoid(ref[n] + _apply(head, splits[n])) * splits[n].valid for n in splits
                           if n not in TRAIN}
        head.train()
    snap(0)
    t0 = time.time()
    for step in range(1, STEPS[-1] + 1):
        pick = rng.choice(len(tq), QPS, replace=False)
        tot, parts = 0.0, {}
        for n in TRAIN:
            ids = torch.tensor([tq[k][1] for k in pick if tq[k][0] == n], dtype=torch.long)
            if not len(ids):
                continue
            s = splits[n]
            lg = ref[n][ids] + head(s.feats[ids], s.r[ids], s.valid[ids])
            o = outputs(lg, s.valid[ids])
            ls = losses(o, lg, s, ids, teach.get(n) if teach else None)
            frac = len(ids) / QPS
            loss = ls["pass"] + W_COUNT * ls["count"] + W_ANS * ls["ans"] + W_TEACH * ls.get("teach", 0.0)
            tot = tot + frac * loss
            for k, v in ls.items():
                parts[k] = parts.get(k, 0.0) + frac * float(v)
        opt.zero_grad(); tot.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if step in STEPS:
            snap(step)
            log(f"  {row} s{seed} step {step}: " + " ".join(f"{k} {v:.4f}" for k, v in parts.items())
                + f" ({time.time() - t0:.0f}s)")
    return snaps


def _apply(head: Head, s: Split, bs: int = 64) -> torch.Tensor:
    return torch.cat([head(s.feats[i:i + bs], s.r[i:i + bs], s.valid[i:i + bs]) for i in range(0, len(s.qids), bs)])


# ----------------------------------------------------------------------------------------------------- driver
def run(cfg: Config, tag: str, teachers: tuple = (), rows: tuple | None = None) -> dict:
    out = cfg.work / "dense" / tag
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    t0 = time.time()
    log(f"== dense decision experiment on {tag} ({time.strftime('%F %T')})")
    calib = Cache(cfg.work / "features" / tag / "calib")
    cthr = split_spec(cfg, "calib").threshold
    A, B = fit_platt_raw(calib.r, (calib.grades >= cthr).astype(np.float32))   # judged positive vs the rest
    splits = {n: Split(cfg, tag, n) for n in TRAIN + (SELECT,) + TEST + (GUARD,)}
    log("pools: " + ", ".join(f"{n} {len(s.qids)}" for n, s in splits.items()))
    ref0 = {n: A * s.r + B for n, s in splits.items()}
    d = fit_offset(ref0, splits)
    ref1 = {n: v + d for n, v in ref0.items()}
    log(f"platt A={A:.4f} B={B:.4f}; DL22/23 offset {d:+.4f}")
    glm = fit_glm(ref1, splits)
    probs = {"platt": {n: torch.sigmoid(v) * splits[n].valid for n, v in ref0.items()},
             "offset": {n: torch.sigmoid(v) * splits[n].valid for n, v in ref1.items()},
             "scoreglm": {n: torch.sigmoid(v) * splits[n].valid for n, v in glm.items()}}
    teach = {}
    for t in teachers:
        tt = {n: splits[n].teacher(cfg, t) for n in TRAIN}
        if all(v is not None for v in tt.values()):
            teach[t] = tt
            log(f"teacher {t}: " + ", ".join(f"{n} {int((~torch.isnan(v)).sum())} pools" for n, v in tt.items()))
        else:
            log(f"teacher {t}: no DL22/23 scores, row skipped")
    rows = rows or (("ffn",) + tuple(SIZES) + ("att-512x3-nocount",) + tuple(f"att-512x3+{t}" for t in teach))
    sel_ref = {k: summary(metrics(probs["offset"][k], splits[k])) for k in (SELECT, GUARD)}
    chosen, seldetail, fixed = {}, {}, {}
    for row in rows:
        tname = row.split("+")[1] if "+" in row else None
        cache = out / f"snaps_{row}.pt"
        if cache.exists():
            snaps = torch.load(cache)
        else:
            snaps = {sd: train_head(row, splits, ref1, teach.get(tname) if tname else None, sd, log) for sd in SEEDS}
            torch.save(snaps, cache)
        cand = []
        for st in STEPS:
            ms = {k: [summary(metrics(snaps[sd][st][k], splits[k])) for sd in SEEDS] for k in (SELECT, GUARD)}
            avg = {k: {m: float(np.mean([x[m] for x in v])) for m in v[0]} for k, v in ms.items()}
            ok = (avg[SELECT]["pass_brier"] <= TOL_PASS * sel_ref[SELECT]["pass_brier"]
                  and avg[SELECT]["ans_brier"] <= sel_ref[SELECT]["ans_brier"] + TOL_ANS
                  and avg[GUARD]["pass_brier"] <= TOL_PASS * sel_ref[GUARD]["pass_brier"])
            cand.append((st, ok, avg[SELECT]["count_mae"], avg[SELECT]["pass_brier"], avg[GUARD]["pass_brier"]))
        good = [c for c in cand if c[1]]
        best = min(good, key=lambda c: (c[2], c[3], c[0])) if good else cand[0]
        chosen[row] = best[0]
        seldetail[row] = [{"step": c[0], "eligible": c[1], "dl21_count_mae": round(c[2], 4),
                           "dl21_pass_brier": round(c[3], 5), "seldev_pass_brier": round(c[4], 5)} for c in cand]
        probs[row] = {k: torch.stack([snaps[sd][best[0]][k] for sd in SEEDS]).mean(0) for k in TEST + (SELECT, GUARD)}
        fixed[row] = {k: torch.stack([snaps[sd][STEPS[-1]][k] for sd in SEEDS]).mean(0) for k in TEST + (SELECT, GUARD)}
        log(f"{row}: chosen step {best[0]} ({'eligible' if good else 'no eligible checkpoint: reference kept'})")
    for row, pr in fixed.items():                                # no selection: every head at its last step
        probs[f"{row}@{STEPS[-1]}"] = pr
        chosen[f"{row}@{STEPS[-1]}"] = STEPS[-1]
    # ------------------------------------------------------------- test (DL19, DL20, pooled), paired vs offset
    res = {"backbone": tag, "platt": [A, B], "offset": d, "chosen_step": chosen, "selection": seldetail,
           "selection_reference": sel_ref, "teachers": list(teach), "rows": {}}
    base = {k: metrics(probs["offset"][k], splits[k]) for k in TEST}
    for row, pr in probs.items():
        ms = {k: metrics(pr[k], splits[k]) for k in TEST}
        r = {k: summary(ms[k]) for k in TEST}
        pooled = {m: np.concatenate([ms[k][m] for k in TEST]) for m in ms[TEST[0]]}
        bpooled = {m: np.concatenate([base[k][m] for k in TEST]) for m in base[TEST[0]]}
        r["pooled"] = summary(pooled)
        r["vs_offset"] = {m: {**{k: bootstrap(ms[k][m], base[k][m]) for k in TEST},
                              "pooled": bootstrap(pooled[m], bpooled[m])}
                          for m in ("count_ae", "pass_brier", "ans_brier", "f1")}
        r["dl21"] = summary(metrics(pr[SELECT], splits[SELECT]))
        twin = row.split("+")[0] + (row[row.index("@"):] if "@" in row else "") if "+" in row else None
        if twin in probs:                                        # teacher row vs the same head without the teacher
            tm = {k: metrics(probs[twin][k], splits[k]) for k in TEST}
            r["vs_twin"] = {"twin": twin, **{m: bootstrap(pooled[m], np.concatenate([tm[k][m] for k in TEST]))
                                             for m in ("count_ae", "pass_brier", "ans_brier", "f1")}}
        res["rows"][row] = r
        np.savez_compressed(out / f"preds_{row}.npz", **{k: pr[k].numpy() for k in TEST})
    res["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "tables.md").write_text(tables(res))
    log(f"== done in {res['seconds']}s -> {out}/results.json, tables.md")
    return {"backbone": tag, "rows": {k: v["pooled"] for k, v in res["rows"].items()}}


def tables(res: dict) -> str:
    L = [f"# Dense decision experiment: {res['backbone']}", "",
         f"Platt on calib A={res['platt'][0]:.4f} B={res['platt'][1]:.4f}; DL22/23 global offset {res['offset']:+.4f}. "
         "Test = DL19 + DL20 (pooled), seeds averaged per query; differences vs `offset` with 95% paired bootstrap.", "",
         "| row | step | count MAE | signed | passage Brier | ans. Brier | F1 | mean k | ΔMAE [95% CI] | ΔF1 [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    ci = lambda x: f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    for row, r in res["rows"].items():
        p, v = r["pooled"], r["vs_offset"]
        L.append(f"| {row} | {res['chosen_step'].get(row, '-')} | {p['count_mae']:.3f} | {p['count_signed']:+.3f} | "
                 f"{p['pass_brier']:.4f} | {p['ans_brier']:.4f} | {p['f1']:.3f} | {p['mean_k']:.2f} | "
                 f"{ci(v['count_ae']['pooled'])} | {ci(v['f1']['pooled'])} |")
    tw = {row: r["vs_twin"] for row, r in res["rows"].items() if "vs_twin" in r}
    if tw:
        L += ["", "Teacher vs the same head without it (pooled DL19+20, 95% paired bootstrap; negative ΔMAE = better):", "",
              "| row | twin | ΔMAE [95% CI] | ΔF1 [95% CI] | Δpassage Brier [95% CI] |", "|---|---|---|---|---|"]
        ci4 = lambda x: f"{x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]"
        for row, v in tw.items():
            L.append(f"| {row} | {v['twin']} | {ci(v['count_ae'])} | {ci(v['f1'])} | {ci4(v['pass_brier'])} |")
    L += ["", "Per year (count MAE / F1):", "", "| row | DL19 | DL20 | DL21 (selection) |", "|---|---|---|---|"]
    for row, r in res["rows"].items():
        L.append(f"| {row} | {r['dl19']['count_mae']:.3f} / {r['dl19']['f1']:.3f} | "
                 f"{r['dl20']['count_mae']:.3f} / {r['dl20']['f1']:.3f} | {r['dl21']['count_mae']:.3f} / {r['dl21']['f1']:.3f} |")
    return "\n".join(L) + "\n"
