"""Probabilities, post-hoc intercepts and return policies from exported head outputs (numpy, CPU).

An export (`*.npz`, written by rerank.q.train.export) holds, per pool, the pre-calibration auxiliary logits
z_i = alpha r_i + beta and the set logit. Calibration adds two intercepts (delta_b to every z_i, delta_a to the set
logit), fitted jointly on `calib` (ordinary + p0/p1 pools) by the passage and pool losses, so p_i = a b_i / u keeps
its identities. Every policy uses at most CAP results. fit_intercepts(scale=True) also fits a scale on each logit
(two-parameter recalibration: shift and temperature, which removes most decision-model miscalibration in Beyond
Ranking, arXiv 2611.11480); scale_export applies it, and the intercepts are then refit on the scaled logits.

Policies
- ef1        hurdle expected utility: U(0) = 1 - a; U(k) = (a / u) * E_ind[F1(k)] with inputs b_i (prefix of r order)
- threshold  return passages with p_i >= t (t chosen on calib), at most CAP
- top10      always CAP
Abstention confidence for risk-coverage: max_k>0 U(k) - U(0).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rerank.decision import expected_f1_curve, set_scores

CAP = 10


@dataclass
class Export:
    meta: dict
    qid: np.ndarray        # [P] per pool
    kind: np.ndarray       # [P]
    offs: np.ndarray       # [P+1]
    pid: np.ndarray        # [R]
    r: np.ndarray          # [R]
    z: np.ndarray          # [R]
    grade: np.ndarray      # [R]
    set_logit: np.ndarray  # [P]
    glog: np.ndarray | None

    @classmethod
    def load(cls, path: Path) -> "Export":
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        return cls(meta, d["qid"], d["kind"], d["offs"], d["pid"], d["r"], d["z"], d["grade"], d["set_logit"],
                   d["glog"] if "glog" in d.files else None)

    def pools(self, kind: str | None = None):
        for i in range(len(self.qid)):
            if kind is None or self.kind[i] == kind:
                yield i, slice(self.offs[i], self.offs[i + 1])


def average_exports(exs: list) -> "Export":
    """Deep ensemble (Lakshminarayanan et al. 2017; Ovadia et al. 2019) of heads exported on the same pools: mean
    passage logits, set logits, ranker scores and grade logits."""
    e0 = exs[0]
    for e in exs[1:]:
        if not (np.array_equal(e.offs, e0.offs) and np.array_equal(e.pid, e0.pid)):
            raise ValueError("ensemble members were exported on different pools")
    glog = np.mean([e.glog for e in exs], 0) if all(e.glog is not None for e in exs) else None
    return Export(dict(e0.meta, ensemble=len(exs)), e0.qid, e0.kind, e0.offs, e0.pid, np.mean([e.r for e in exs], 0),
                  np.mean([e.z for e in exs], 0), e0.grade, np.mean([e.set_logit for e in exs], 0), glog)


def scale_export(ex: "Export", sb: float, sa: float = 1.0) -> "Export":
    """Passage logits times sb and set logits times sa (a fitted temperature)."""
    return Export(ex.meta, ex.qid, ex.kind, ex.offs, ex.pid, ex.r, ex.z * sb, ex.grade, ex.set_logit * sa, ex.glog)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def pool_probs(z: np.ndarray, set_logit: float, hurdle: bool, db: float = 0.0, da: float = 0.0) -> dict:
    zz = np.asarray(z, dtype=np.float64) + db
    b = sigmoid(zz)
    log_empty = np.sum(-np.logaddexp(0, zz))                   # sum log(1 - b)
    u = -np.expm1(log_empty)
    a = sigmoid(set_logit + da) if hurdle else u
    p = a * b / max(u, 1e-300)
    return {"b": b, "u": u, "a": float(a), "p": np.minimum(p, 1.0)}


def utilities(order_b: np.ndarray, a: float, u: float, cap: int = CAP) -> np.ndarray:
    """U(k), k = 0..min(cap, n), for b sorted in ranking order."""
    curve = expected_f1_curve(order_b, p_none=0.0, max_k=cap)  # curve[k>=1] = E_ind[F1(k)]
    out = (a / max(u, 1e-300)) * curve
    out[0] = 1.0 - a
    return out


def ranking(r: np.ndarray, pid: np.ndarray) -> np.ndarray:
    """Positions sorted by raw score, ties broken by descending passage id (as rerank.eval.metrics does)."""
    order = sorted(range(len(r)), key=lambda i: pid[i], reverse=True)
    return np.array(sorted(order, key=lambda i: -round(float(r[i]), 6)), dtype=int)


def decide_pool(ex: Export, i: int, sl: slice, hurdle: bool, db: float, da: float, t: float | None) -> dict:
    pr = pool_probs(ex.z[sl], float(ex.set_logit[i]), hurdle, db, da)
    order = ranking(ex.r[sl], ex.pid[sl])
    U = utilities(pr["b"][order], pr["a"], pr["u"])
    k = int(np.argmax(U))
    conf = float(U[1:].max() - U[0]) if len(U) > 1 else -U[0]
    k_t = int(min((pr["p"] >= t).sum(), CAP)) if t is not None else None
    return {"order": order, "p": pr["p"], "a": pr["a"], "u": pr["u"], "k": k, "U": U, "conf": conf,
            "k_t": k_t, "k_best_nonempty": int(np.argmax(U[1:]) + 1) if len(U) > 1 else 0,
            "exp_count": float(pr["p"].sum())}


# ---------------------------------------------------------------- post-hoc fitting on calib
def fit_intercepts(ex: Export, hurdle: bool, threshold: int = 1, weak: float = 0.2, mask_top: int = 3,
                   scale: bool = False) -> dict:
    """delta_b (and delta_a for hurdle arms) minimising passage BCE + pool BCE on calib exports; scale=True also fits
    scale_b (and scale_a) multiplying the logits first (1.0 otherwise, the same computation exactly)."""
    import torch
    from torch.nn import functional as F

    rows_z, rows_y, rows_w, pool_of, set_l, set_y, set_w = [], [], [], [], [], [], []
    for j, (i, sl) in enumerate(ex.pools()):
        g = ex.grade[sl]
        y = (g >= threshold).astype(float)
        w = np.where(g >= 0, 1.0, weak)
        rank = np.argsort(np.argsort(-ex.r[sl], kind="stable"), kind="stable")
        w = np.where((rank < mask_top) & (g < 0), 0.0, w)
        rows_z += list(ex.z[sl]); rows_y += list(y); rows_w += list(w); pool_of += [j] * len(y)
        kind = str(ex.kind[i])
        has = y.any()
        set_l.append(float(ex.set_logit[i]))
        set_y.append(1.0 if has else 0.0)
        set_w.append(0.2 if kind == "p0" else (1.0 if has else 0.0))
    z = torch.tensor(rows_z, dtype=torch.float64); y = torch.tensor(rows_y, dtype=torch.float64)
    w = torch.tensor(rows_w, dtype=torch.float64); po = torch.tensor(pool_of)
    sl_ = torch.tensor(set_l, dtype=torch.float64); sy = torch.tensor(set_y, dtype=torch.float64)
    sw = torch.tensor(set_w, dtype=torch.float64)
    P = len(set_l)
    db = torch.zeros((), dtype=torch.float64, requires_grad=True)
    da = torch.zeros((), dtype=torch.float64, requires_grad=True)
    lb = torch.zeros((), dtype=torch.float64, requires_grad=True)          # log scales
    la = torch.zeros((), dtype=torch.float64, requires_grad=True)
    params = [db, da] if hurdle else [db]
    if scale:
        params += [lb, la] if hurdle else [lb]
    opt = torch.optim.LBFGS(params, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        zz = z * torch.exp(lb) + db
        log1mb = -F.softplus(zz)
        log_empty = torch.zeros(P, dtype=torch.float64).index_add(0, po, log1mb)
        log_u = torch.log(-torch.expm1(log_empty.clamp(max=-1e-12)))
        if hurdle:
            sa_ = sl_ * torch.exp(la) + da
            log_a, log_1ma = F.logsigmoid(sa_), F.logsigmoid(-sa_)
        else:
            log_a, log_1ma = log_u, log_empty
        log_p = (log_a - log_u)[po] + F.logsigmoid(zz)
        log_1mp = torch.log(-torch.expm1(log_p.clamp(max=-1e-12)))
        bce = -(y * log_p + (1 - y) * log_1mp)
        per_pool_num = torch.zeros(P, dtype=torch.float64).index_add(0, po, bce * w)
        per_pool_den = torch.zeros(P, dtype=torch.float64).index_add(0, po, w)
        keep = per_pool_den > 0
        lp = (per_pool_num[keep] / per_pool_den[keep]).mean()
        ls = (-(sy * log_a + (1 - sy) * log_1ma) * sw).sum() / sw.sum().clamp(min=1e-9)
        loss = lp + 0.5 * ls
        loss.backward()
        return loss

    opt.step(closure)
    out = {"delta_b": float(db.detach()), "delta_a": float(da.detach()) if hurdle else 0.0}
    if scale:
        out.update(scale_b=float(torch.exp(lb).detach()), scale_a=float(torch.exp(la).detach()) if hurdle else 1.0)
    return out


def fit_platt_raw(r: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Global Platt on raw scores (the raw-reranker decision baseline), y = judged positive vs the rest."""
    from rerank.train.calibrate import PlattCalibrator
    c = PlattCalibrator.fit(r, y)
    return c.a, c.b


def choose_threshold(probs_by_pool: list[np.ndarray], rel_by_pool: list[np.ndarray]) -> float:
    """Global probability threshold maximising mean set F1 (cap CAP) on calib."""
    grid = np.unique(np.quantile(np.concatenate(probs_by_pool), np.linspace(0.5, 0.9999, 200)))
    best, best_t = -1.0, 0.5
    for t in grid:
        f = []
        for p, rel in zip(probs_by_pool, rel_by_pool):
            order = np.argsort(-p, kind="stable")
            k = int(min((p >= t).sum(), CAP))
            f.append(set_scores(list(order[:k]), set(np.flatnonzero(rel)))["f1"])
        m = float(np.mean(f))
        if m > best:
            best, best_t = m, float(t)
    return best_t
