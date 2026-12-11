"""Objectives for the LayaRanker-Q head (proposal section 3).

Labels-only (stage 1), losses averaged within each pool, then across pools:
    1.0  x BCE of marginal p_i   judged positives weight 1; unjudged = weak negatives at WEAK (0.2);
                                 unjudged passages in a pool's raw top MASK_TOP are masked (kept visible to attention)
    0.5  x BCE of a               known-positive pools (ord, p1) weight 1; positive-removed pools (p0) label 0 at 0.2;
                                 ordinary pools without a judged positive get no pool label
    0.25 x NLL of the observed positive set under the hurdle model:  -(log a - log u + sum_{i in J+} log b_i)
Ranker variant (attn_rank) adds W_RANK x listwise softmax cross-entropy of the judged positives over the pool,
on the standardised residual-adjusted score r'_i.
Teaching (stage 2): Laya teaches how a decision model behaves, not what is relevant or in what order. The labels
objective is kept unchanged (passage relevance and the ranking come from the labels and the frozen reranker); from the
teacher's calibrated probabilities q_i (judged positives set to 1) only three decisions per pool are taught, all on
the student's own ranking (behaviour_loss):
    W_ANSWER x soft BCE of a toward the teacher's P(any relevant) = 1 - prod(1 - q_i)        answer or abstain
    W_COUNT  x (log(1 + sum p_i) - log(1 + sum q_i))^2                                        how many are relevant
    W_CUT    x KL(pi_T || pi_S), pi = softmax over k = 0..n of EF1(k) / DEC_TAU               where to cut (k = 0: abstain)
The same objective serves the other rerankers as teachers (distill_rr).
Ranking teacher (ranker heads only, batch["t_vote"]): the screened rerankers' vote (mean of their calib-standardised
scores) as a listwise target, W_VOTE x KL(softmax(vote / VOTE_T) || softmax(r'_i / std r)) per pool, next to the label
listwise loss: the ranking is learnt from the labels and from the rerankers' consensus (ensemble-teacher
distillation, Hofstaetter et al. 2020).
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from rerank.q.head import hurdle_terms

WEAK, MASK_TOP, SOFT = 0.2, 3, 0.5
W_PASS, W_SET, W_NLL, W_RPS = 1.0, 0.5, 0.25, 0.25
W_RANK = 1.0                                                     # listwise loss of the attn_rank residual
W_DEC, DEC_TAU = 1.0, 0.05                                       # decision loss of attn_indep_dec
W_ANSWER, W_COUNT, W_CUT = 0.5, 0.25, 1.0                         # decision behaviour taught by a teacher
W_VOTE, VOTE_T = 1.0, 1.0                                         # rerankers' vote as a listwise ranking teacher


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
    if teacher and "t_rel" in batch:                             # decision behaviour only (no passage targets)
        loss_beh, lg = behaviour_loss(h, batch["t_rel"].float(), y, out["valid"], out.get("r_eff", batch["r"]))
        loss = loss + loss_beh
        logs.update(lg)
    loss_pass = pool_mean(pass_terms, w)
    log_a, log_1ma = h["log_a"], h["log_1ma"]
    set_terms = -(t["y_set"] * log_a + (1 - t["y_set"]) * log_1ma)
    loss_set = (set_terms * t["w_set"]).sum() / t["w_set"].sum().clamp(min=1e-9)
    hp = t["has_pos"]
    nll = -(h["log_a"] - h["log_u"] + (h["logb"] * y).sum(1))
    loss_nll = nll[hp].mean() if hp.any() else nll.sum() * 0
    loss = loss + W_PASS * loss_pass + W_SET * loss_set + W_NLL * loss_nll
    if "r_eff" in out and hp.any():                              # listwise: -log sum_{pos} softmax(s)_i, per pool
        if out.get("rcr"):                                       # RCR: on log b_i, the calibrated scores themselves
            sc = h["logb"].masked_fill(~out["valid"], float("-inf"))
        else:
            sc = (out["r_eff"] / batch["r"].std().clamp(min=1e-6)).masked_fill(~out["valid"], float("-inf"))
        pos = sc.masked_fill(~(y > 0), float("-inf"))
        loss_rank = (torch.logsumexp(sc[hp], 1) - torch.logsumexp(pos[hp], 1)).mean()
        loss = loss + W_RANK * loss_rank
        logs["rank"] = float(loss_rank.detach())
    if "t_vote" in batch and "r_eff" in out:                     # ranking teacher: the rerankers' vote
        tv, val = batch["t_vote"].float(), out["valid"]
        hv = (~torch.isnan(tv) | ~val).all(1)
        if hv.any():
            ls = (out["r_eff"] / batch["r"].std().clamp(min=1e-6)).masked_fill(~val, -1e4).log_softmax(1)
            lt = (torch.nan_to_num(tv) / VOTE_T).masked_fill(~val, -1e4).log_softmax(1)
            loss_vote = (lt.exp() * (lt - ls)).sum(1)[hv].mean()
            loss = loss + W_VOTE * loss_vote
            logs["vote"] = float(loss_vote.detach())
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


def _ef1_curve(pr: torch.Tensor, a: torch.Tensor, vs: torch.Tensor) -> torch.Tensor:
    """[B, n+1] expected F1 of returning the top k (k = 0..n) of probabilities pr in ranking order; k = 0 scores 1 - a."""
    k = vs.float().cumsum(1)
    ef1 = 2 * pr.cumsum(1) / (k + pr.sum(1, keepdim=True)).clamp(min=1e-6)
    return torch.cat([(1 - a)[:, None], ef1], 1)


def behaviour_loss(h: dict, tq: torch.Tensor, y: torch.Tensor, valid: torch.Tensor, order: torch.Tensor) -> tuple:
    """The teacher's decisions on each pool, on the student's ranking: answer or abstain, how many relevant, where to
    cut. Pools where some passage has no teacher value are left out."""
    has = (~torch.isnan(tq) | ~valid).all(1) & valid.any(1)
    if not has.any():
        z = h["log_p"].sum() * 0
        return z, {}
    q = torch.maximum(torch.nan_to_num(tq), y).clamp(0.0, 1 - 1e-6) * valid      # judged positives are relevant
    idx = order.masked_fill(~valid, float("-inf")).argsort(1, descending=True)
    vs = valid.gather(1, idx)
    p = h["log_p"].exp() * valid
    a_t = -torch.expm1(torch.log1p(-q).sum(1))                       # teacher P(any relevant)
    l_answer = -(a_t * h["log_a"] + (1 - a_t) * h["log_1ma"])
    l_count = (torch.log1p(p.sum(1)) - torch.log1p(q.sum(1))) ** 2
    ok = torch.cat([torch.ones_like(vs[:, :1]), vs], 1)
    lt = (_ef1_curve(q.gather(1, idx), a_t, vs) / DEC_TAU).masked_fill(~ok, -1e4).log_softmax(1)
    ls = (_ef1_curve(p.gather(1, idx), h["log_a"].exp(), vs) / DEC_TAU).masked_fill(~ok, -1e4).log_softmax(1)
    l_cut = (lt.exp() * (lt - ls)).sum(1)                             # KL(teacher cut || student cut)
    m = has
    loss = (W_ANSWER * l_answer[m] + W_COUNT * l_count[m] + W_CUT * l_cut[m]).mean()
    return loss, {"t_answer": float(l_answer[m].mean().detach()), "t_count": float(l_count[m].mean().detach()),
                  "t_cut": float(l_cut[m].mean().detach())}


def brier_terms(h: dict, t: dict, valid: torch.Tensor) -> torch.Tensor:
    """Per-pool reward for RLCD: -(passage Brier + set Brier) on the training targets (higher is better)."""
    p = h["log_p"].exp()
    wb = t["w"] * valid
    pb = (((p - t["y"]) ** 2) * wb).sum(1) / wb.sum(1).clamp(min=1e-9)
    a = h["log_a"].exp()
    sb = ((a - t["y_set"]) ** 2) * (t["w_set"] > 0)
    return -(pb + sb)
