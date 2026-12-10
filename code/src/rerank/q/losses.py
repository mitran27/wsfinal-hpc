"""Objectives for the LayaRanker-Q head (proposal section 3).

Labels-only (stage 1), losses averaged within each pool, then across pools:
    1.0  x BCE of marginal p_i   judged positives weight 1; unjudged = weak negatives at WEAK (0.2);
                                 unjudged passages in a pool's raw top MASK_TOP are masked (kept visible to attention)
    0.5  x BCE of a               known-positive pools (ord, p1) weight 1; positive-removed pools (p0) label 0 at 0.2;
                                 ordinary pools without a judged positive get no pool label
    0.25 x NLL of the observed positive set under the hurdle model:  -(log a - log u + sum_{i in J+} log b_i)
Ranker variant (attn_rank) adds W_RANK x listwise softmax cross-entropy of the judged positives over the pool,
on the standardised residual-adjusted score r'_i.
Distillation (stage 2) replaces the weak-negative term on rows that carry a teacher target with soft cross-entropy
toward it (weight SOFT), keeps judged positives as hard targets, and adds RPS on grades when targets exist.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from rerank.q.head import hurdle_terms

WEAK, MASK_TOP, SOFT = 0.2, 3, 0.5
W_PASS, W_SET, W_NLL, W_RPS = 1.0, 0.5, 0.25, 0.25
W_RANK = 1.0                                                     # listwise loss of the attn_rank residual
W_DEC, DEC_TAU = 1.0, 0.05                                       # decision loss of attn_indep_dec


def targets(batch: dict, threshold: int) -> dict:
    g, valid = batch["grades"], batch["valid"]
    y = (g >= threshold) & valid
    judged = (g >= 0) & valid
    w = torch.where(judged, torch.ones_like(g, dtype=torch.float), torch.full_like(g, WEAK, dtype=torch.float))
    w = w.masked_fill(~valid, 0.0)
    r = batch["r"].masked_fill(~valid, float("-inf"))
    rank = torch.argsort(torch.argsort(-r, dim=1), dim=1)           # 0 = top raw score in the pool
    w = w.masked_fill((rank < MASK_TOP) & ~judged, 0.0)
    kinds = [p.kind for p in batch["pools"]]
    has_pos = y.any(1)
    ys = torch.tensor([1.0 if k in ("ord", "p1") else 0.0 for k in kinds], device=g.device)
    ws = torch.tensor([0.2 if k == "p0" else 1.0 for k in kinds], device=g.device)
    ws = torch.where((ys == 1) & ~has_pos, torch.zeros_like(ws), ws)  # ordinary pool, no judged positive: no label
    ys = torch.where(has_pos, torch.ones_like(ys), ys)
    return {"y": y.float(), "w": w, "y_set": ys, "w_set": ws, "has_pos": has_pos}


def bce_logp(log_p: torch.Tensor, log_1mp: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return -(y * log_p + (1 - y) * log_1mp)


def pool_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    per = (x * w).sum(1) / w.sum(1).clamp(min=1e-9)
    keep = w.sum(1) > 0
    return per[keep].mean() if keep.any() else x.sum() * 0


def grade_probs(log_p: torch.Tensor, grade_logits: torch.Tensor) -> torch.Tensor:
    """Four-grade distribution ((1-p)(1-d), (1-p)d, p(1-e), pe)."""
    p = log_p.exp()
    d, e = torch.sigmoid(grade_logits[..., 0]), torch.sigmoid(grade_logits[..., 1])
    return torch.stack([(1 - p) * (1 - d), (1 - p) * d, p * (1 - e), p * e], -1)


def objective(out: dict, batch: dict, threshold: int, hurdle: bool, teacher: bool = False) -> tuple:
    t = targets(batch, threshold)
    h = hurdle_terms(out["z"], out["set_logit"] if hurdle else None, out["valid"])
    y, w = t["y"], t["w"].clone()
    pass_terms = bce_logp(h["log_p"], h["log_1mp"], y)
    logs = {}
    loss = 0.0
    if teacher and "t_rel" in batch:
        tt = batch["t_rel"].float()
        has_t = ~torch.isnan(tt) & out["valid"] & (y == 0)
        w = torch.where(has_t, torch.zeros_like(w), w)              # no weak-negative loss where a teacher speaks
        soft = bce_logp(h["log_p"], h["log_1mp"], torch.nan_to_num(tt))
        loss_soft = pool_mean(soft, has_t.float() * SOFT)
        loss = loss + W_PASS * loss_soft
        logs["soft"] = float(loss_soft.detach())
    loss_pass = pool_mean(pass_terms, w)
    log_a, log_1ma = h["log_a"], h["log_1ma"]
    set_terms = -(t["y_set"] * log_a + (1 - t["y_set"]) * log_1ma)
    loss_set = (set_terms * t["w_set"]).sum() / t["w_set"].sum().clamp(min=1e-9)
    hp = t["has_pos"]
    nll = -(h["log_a"] - h["log_u"] + (h["logb"] * y).sum(1))
    loss_nll = nll[hp].mean() if hp.any() else nll.sum() * 0
    loss = loss + W_PASS * loss_pass + W_SET * loss_set + W_NLL * loss_nll
    if teacher and "t_grade" in batch and out.get("grade_logits") is not None:
        q = batch["t_grade"].float()                                 # [B, N, 4], nan where none
        has_g = ~torch.isnan(q[..., 0]) & out["valid"]
        if has_g.any():
            P = grade_probs(h["log_p"], out["grade_logits"])
            rps = ((P.cumsum(-1) - torch.nan_to_num(q).cumsum(-1)) ** 2)[..., :3].sum(-1) / 3
            loss_rps = pool_mean(rps, has_g.float())
            loss = loss + W_RPS * loss_rps
            logs["rps"] = float(loss_rps.detach())
    if "r_eff" in out and hp.any():                              # listwise: -log sum_{pos} softmax(s)_i, per pool
        if out.get("rcr"):                                       # RCR: on log b_i, the calibrated scores themselves
            sc = h["logb"].masked_fill(~out["valid"], float("-inf"))
        else:
            sc = (out["r_eff"] / batch["r"].std().clamp(min=1e-6)).masked_fill(~out["valid"], float("-inf"))
        pos = sc.masked_fill(~(y > 0), float("-inf"))
        loss_rank = (torch.logsumexp(sc[hp], 1) - torch.logsumexp(pos[hp], 1)).mean()
        loss = loss + W_RANK * loss_rank
        logs["rank"] = float(loss_rank.detach())
    if out.get("dec"):
        loss_dec = decision_loss(h, y, out["valid"], out.get("r_eff", batch["r"]), t["w_set"])
        loss = loss + W_DEC * loss_dec
        logs["dec"] = float(loss_dec.detach())
    logs.update({"pass": float(loss_pass.detach()), "set": float(loss_set.detach()), "nll": float(loss_nll.detach())})
    return loss, logs, h, t


def decision_loss(h: dict, y: torch.Tensor, valid: torch.Tensor, order: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Choppy-style expected-metric loss on the head's own probabilities. Returning the top k (k = 0..n, by order) is
    scored by the model's expected F1, EF1_k = 2 sum_{i<=k} p_i / (k + sum_i p_i), and EF1_0 = P(no relevant passage);
    pi = softmax(EF1 / DEC_TAU) relaxes the argmax the decision layer takes; loss = -sum_k pi_k F1_true(k), per-pool
    weights w (positive-removed pools 0.2, as for the set loss)."""
    s = order.masked_fill(~valid, float("-inf"))
    idx = s.argsort(1, descending=True)
    p = (h["log_p"].exp() * valid).gather(1, idx)
    ys = y.gather(1, idx)
    vs = valid.gather(1, idx)
    k = vs.float().cumsum(1)
    ef1 = 2 * p.cumsum(1) / (k + p.sum(1, keepdim=True)).clamp(min=1e-6)
    ef1 = torch.cat([(1 - h["log_a"].exp())[:, None], ef1], 1)
    npos = ys.sum(1, keepdim=True)
    f1 = 2 * ys.cumsum(1) / (k + npos).clamp(min=1e-6)
    f1 = torch.cat([(npos == 0).float(), f1], 1)
    ok = torch.cat([torch.ones_like(vs[:, :1]), vs], 1)
    pi = (ef1 / DEC_TAU).masked_fill(~ok, float("-inf")).softmax(1)
    per = -(pi * f1).sum(1)
    return (per * w).sum() / w.sum().clamp(min=1e-9)


def brier_terms(h: dict, t: dict, valid: torch.Tensor) -> torch.Tensor:
    """Per-pool reward for RLCD: -(passage Brier + set Brier) on the training targets (higher is better)."""
    p = h["log_p"].exp()
    wb = t["w"] * valid
    pb = (((p - t["y"]) ** 2) * wb).sum(1) / wb.sum(1).clamp(min=1e-9)
    a = h["log_a"].exp()
    sb = ((a - t["y_set"]) ** 2) * (t["w_set"] > 0)
    return -(pb + sb)
