"""QHead: the decision head over a frozen reranker's pairs.

Input per pool: vectors h_i [N, H], raw scores r_i [N], valid mask. Output per pool: slope alpha > 0, shift beta,
the set logit (answerability), and optional conditional grade logits per passage.

    b_i  = sigmoid(alpha * r_i + beta)                  auxiliary independent Bernoulli model
    u    = 1 - prod_j (1 - b_j)                          P(nonempty) under that model
    a    = sigmoid(set logit)        (hurdle arms)      P(pool holds a relevant passage)
    p_i  = a * b_i / u                                   marginal relevance, <= a, same order as r_i

Variants
- attn_hurdle  [SET] + one candidate-attention block (no position embeddings), hurdle outputs
- attn_indep   same block, no hurdle: a := u, p_i := b_i
- ffn_hurdle   the same block with attention replaced by a parameter-matched FFN (each passage alone);
               the pool summary is the masked mean of the passage outputs (plus a learned [SET] vector)
- ffn_indep    attn_indep without candidate attention: the candidate-awareness control for the independent arm
- attn_rank_rcr  attn_rank whose listwise loss is -log(sum_pos b_i / sum_j b_j) on the same b_i = sigmoid(z_i) the
               calibration loss uses: regression-compatible ranking (Bai et al., CIKM 2023), so the two losses share a minimiser
- attn_indep_dec attn_indep plus a decision loss: a softmax over cut positions k = 0..n scored by the model's own expected
               F1 (temperature DEC_TAU), loss = - E_pi[true F1(k)] (Choppy, Bahri et al. 2020); selected on seldev F1
- attn_indep_dec_xl  attn_indep_dec at width 512, 8 heads, FFN 2048, 2 blocks (~8x the parameters): head scaling
- attn_hurdle_score  feature ablation (Choppy-style, Bahri et al. 2020): attn_hurdle that sees only the raw scores r_i
               (the reranker vectors h_i are zeroed), so any gain of attn_hurdle over it comes from h_i
- attn_hurdle_b2  depth ablation: attn_hurdle with two candidate-attention blocks (Pobrotyn et al. 2020 cut 4 -> 2
               blocks for re-ranking because of overfitting; our Sprint 2b depth screen found +0.0006)

- attn_anchor_dec  attn_indep_dec built against the phase-1 overfitting: a 64-wide bottleneck (2 heads, FFN 256), pool-
               shape inputs per passage (rank fraction, standardised gap to the next score, Choppy-style) and an L2
               anchor pulling the pool outputs back to the Platt start (weights 0, bias = init): every correction of
               the Platt fit has to pay for itself on the training loss
- attn_rank    candidate-aware RANKER: attn_hurdle plus a per-passage residual on the reranker score,
               r'_i = r_i + r_std * w . o_i (zero-initialised, so training starts at the frozen ranking), trained with
               an extra listwise softmax loss and selected on seldev MRR@10. The hurdle uses r'_i, so its calibrated
               probabilities and return counts follow the new order (a decision-aware, calibrated, candidate-aware ranker).
- attn_anchor_dec_qs / _qe / _qx  query-conditioning ablation (Q1 / Q3 / Q2): attn_anchor_dec whose [SET] token is
               conditioned on an explicit query input, s_q = s + W2 GELU(W1 x_q) (rank 16, W2 zero-initialised and inside
               the L2 anchor, so training starts at attn_anchor_dec). x_q: _qs pre-retrieval scalar query statistics;
               _qe a frozen bge-base query embedding; _qx the embedding of another query under a fixed derangement (the
               capacity-matched control). Conditioning [SET] rather than adding a [QUERY] token: with one attention block,
               a separate token could not change how [SET] weighs the passages (rerank.q.qfeat).
Ranking never changes for the other variants: alpha > 0, so b_i, p_i are increasing in r_i within a pool.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from rerank.models.head import CandidateBlock

VARIANTS = ("attn_hurdle", "attn_indep", "ffn_hurdle", "ffn_indep", "attn_hurdle_b2", "attn_hurdle_score", "attn_rank",
            "attn_rank_rcr", "attn_indep_dec", "attn_indep_dec_xl", "attn_anchor_dec", "attn_anchor_dec_qs", "attn_anchor_dec_qe",
            "attn_anchor_dec_qx")
QCOND = {"attn_anchor_dec_qs": ("scal", 6), "attn_anchor_dec_qe": ("emb", 768), "attn_anchor_dec_qx": ("emb_x", 768)}
Q_RANK = 16
INDEP = ("attn_indep", "ffn_indep", "attn_indep_dec", "attn_indep_dec_xl", "attn_anchor_dec") + tuple(QCOND)   # no hurdle: a := u, p_i := b_i
RCR = ("attn_rank_rcr",)        # listwise term on the head's own sigmoid probabilities (Bai et al., CIKM 2023)
DECISION = ("attn_indep_dec", "attn_indep_dec_xl", "attn_anchor_dec") + tuple(QCOND)  # + Choppy-style expected-F1 loss over cut positions (Bahri et al. 2020)
SIZES = {"attn_indep_dec_xl": (512, 8, 2048), "attn_anchor_dec": (64, 2, 256), **{v: (64, 2, 256) for v in QCOND}}               # (width, heads, ff width): the head-scaling ablation
FFN = ("ffn_hurdle", "ffn_indep")                           # no candidate attention (each passage alone)
RANKERS = ("attn_rank", "attn_rank_rcr")                    # variants that may change the order
BLOCKS = {"attn_hurdle_b2": 2, "attn_indep_dec_xl": 2}
ANCHOR = ("attn_anchor_dec",) + tuple(QCOND)                               # pool-shape inputs + L2 anchor to the Platt start


def softplus_inv(x: float) -> float:
    return x + math.log(-math.expm1(-x))


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(x)) for x <= 0, stable on both sides of -ln 2, with finite gradients everywhere.

    torch.where differentiates both branches, so each branch only ever sees inputs that are safe for it: in float32
    exp(x) rounds to 1 for x > -3e-8, and the unused log1p branch's infinite gradient times 0 was NaN. That NaN'd
    every head on the cluster once a pool had all b_j tiny (log prod(1 - b_j) ~ -1e-9)."""
    x = x.clamp(max=-1e-12)
    near = x > -math.log(2)
    a = torch.where(near, x, torch.full_like(x, -1.0))
    b = torch.where(near, torch.full_like(x, -1.0), x)
    return torch.where(near, torch.log(-torch.expm1(a)), torch.log1p(-torch.exp(b)))


class QHead(nn.Module):
    def __init__(self, in_dim: int, variant: str, width: int = 256, heads: int = 4, ff_width: int = 1024,
                 dropout: float = 0.1, grades: bool = True) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        self.variant = variant
        width, heads, ff_width = SIZES.get(variant, (width, heads, ff_width))
        self.hurdle = variant not in INDEP
        self.shape = variant in ANCHOR
        self.proj = nn.Linear(in_dim + 1 + 2 * self.shape, width)   # h_i, standardised score (+ rank fraction, gap)
        self.block = CandidateBlock(width, heads, ff_width, dropout, attention=variant not in FFN)
        self.extra = nn.ModuleList(CandidateBlock(width, heads, ff_width, dropout, attention=True)
                                   for _ in range(BLOCKS.get(variant, 1) - 1))
        self.norm = nn.LayerNorm(width)
        self.set_vec = nn.Parameter(torch.randn(width) * 0.02)
        self.q_key = None
        if variant in QCOND:                                     # query-conditioned [SET], starts as plain [SET]
            self.q_key, q_dim = QCOND[variant]
            self.q_down = nn.Linear(q_dim, Q_RANK)
            self.q_up = nn.Linear(Q_RANK, width)
            nn.init.zeros_(self.q_up.weight)
            nn.init.zeros_(self.q_up.bias)
        self.pool_out = nn.Linear(width + 1, 3)                  # [alpha_raw, beta, set_logit] from [SET] + log n
        nn.init.zeros_(self.pool_out.weight)
        self.grade_out = nn.Linear(width, 2) if grades else None # logits of d_i = P(g=1|g<2), e_i = P(g=3|g>=2)
        self.rank_out = None
        if variant in RANKERS:                                   # residual on the reranker score, starts at zero
            self.rank_out = nn.Linear(width, 1)
            nn.init.zeros_(self.rank_out.weight)
            nn.init.zeros_(self.rank_out.bias)
        self.register_buffer("r_mean", torch.zeros(()))
        self.register_buffer("r_std", torch.ones(()))
        self.register_buffer("bias0", torch.zeros(3), persistent=False)  # Platt start (anchor); not saved, so heads
                                                                         # written before it existed still load

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """bias0 is not part of the saved state (heads saved by an early attn_anchor_dec build carried it)."""
        return super().load_state_dict({k: v for k, v in state_dict.items() if k != "bias0"}, strict=strict, assign=assign)

    def init_from(self, alpha0: float, beta0: float, pool_rate: float, r_mean: float, r_std: float) -> None:
        """Start at a global Platt fit (alpha0, beta0) and the observed pool-positive rate."""
        with torch.no_grad():
            self.pool_out.bias.copy_(start_bias(alpha0, beta0, pool_rate))
            self.bias0.copy_(self.pool_out.bias)
            self.r_mean.fill_(r_mean)
            self.r_std.fill_(max(r_std, 1e-6))

    def forward(self, feats: torch.Tensor, r: torch.Tensor, valid: torch.Tensor, q: dict | None = None) -> dict:
        """feats [B, N, H], r [B, N], valid [B, N] bool (q: {"emb"|"emb_x"|"scal": [B, D]}, query-conditioned variants
        only) -> dict of pool and passage outputs."""
        if not bool(valid.any(1).all()):
            raise ValueError("every pool needs at least one valid candidate")
        rz = ((r - self.r_mean) / self.r_std).masked_fill(~valid, 0.0)
        if self.variant == "attn_hurdle_score":
            feats = torch.zeros_like(feats)
        cols = [feats, rz.unsqueeze(-1)]
        if self.shape:                                           # where each passage sits in its pool's score curve
            srt = rz.masked_fill(~valid, float("-inf")).argsort(1, descending=True)
            rank = srt.argsort(1).to(rz.dtype)                   # 0 = best
            nv = valid.sum(1, keepdim=True).to(rz.dtype)
            frac = (rank / (nv - 1).clamp(min=1)).masked_fill(~valid, 0.0)
            rs = rz.masked_fill(~valid, float("-inf")).gather(1, srt)
            nxt = torch.cat([rs[:, 1:], rs.new_full((rs.shape[0], 1), float("-inf"))], 1)
            gap_s = torch.where(torch.isfinite(rs) & torch.isfinite(nxt), rs - nxt, torch.zeros_like(rs))
            gap = gap_s.gather(1, rank.long()).masked_fill(~valid, 0.0)
            cols += [frac.unsqueeze(-1), gap.unsqueeze(-1)]
        x = self.proj(torch.cat(cols, -1))
        n = x.shape[1]
        if self.variant in FFN:
            out = self.norm(self.block(x, valid))
            w = valid.unsqueeze(-1).to(out.dtype)
            pool = (out * w).sum(1) / w.sum(1).clamp(min=1) + self.set_vec
        else:
            setv = self.set_vec.expand(x.shape[0], -1)
            if self.q_key is not None:
                if q is None or self.q_key not in q:
                    raise ValueError(f"{self.variant} needs query features {self.q_key!r} (rerank.q.qfeat)")
                setv = setv + self.q_up(F.gelu(self.q_down(q[self.q_key].to(x.dtype))))
            x = torch.cat([x, setv.unsqueeze(1)], 1)
            v = torch.cat([valid, valid.new_ones(valid.shape[0], 1)], 1)
            out = self.block(x, v)
            for blk in self.extra:
                out = blk(out, v)
            out = self.norm(out)
            pool, out = out[:, n], out[:, :n]
        n_valid = valid.sum(1, keepdim=True).to(pool.dtype)
        po = self.pool_out(torch.cat([pool, torch.log(n_valid)], -1))
        alpha = F.softplus(po[:, 0])
        beta = po[:, 1]
        res = {"alpha": alpha, "beta": beta, "set_logit": po[:, 2], "valid": valid, "r": r,
               "rcr": self.variant in RCR, "dec": self.variant in DECISION}
        if self.rank_out is not None:
            r = r + self.r_std * self.rank_out(out).squeeze(-1)
            res["r_eff"] = r
        res["z"] = alpha[:, None] * r + beta[:, None]           # auxiliary logit per passage
        if self.grade_out is not None:
            res["grade_logits"] = self.grade_out(out)
        return res


def start_bias(alpha0: float, beta0: float, pool_rate: float) -> torch.Tensor:
    """pool_out bias of the Platt start (also the anchor of attn_anchor_dec, restored when a saved head is continued)."""
    p = min(max(pool_rate, 1e-3), 1 - 1e-3)
    return torch.tensor([softplus_inv(max(alpha0, 1e-3)), beta0, math.log(p / (1 - p))])


def anchor_penalty(head: QHead) -> torch.Tensor:
    """Squared distance of the pool outputs from the Platt start (weights 0, bias = init)."""
    pen = head.pool_out.weight.pow(2).sum() + (head.pool_out.bias - head.bias0).pow(2).sum()
    if getattr(head, "q_key", None) is not None:                 # the query path pays for itself like the pool outputs
        pen = pen + head.q_up.weight.pow(2).sum() + head.q_up.bias.pow(2).sum()
    return pen


def hurdle_terms(z: torch.Tensor, set_logit: torch.Tensor | None, valid: torch.Tensor) -> dict:
    """Log-space quantities of the hurdle distribution. set_logit None = independent arm (a := u)."""
    logb = F.logsigmoid(z).masked_fill(~valid, 0.0)
    log1mb = F.logsigmoid(-z).masked_fill(~valid, 0.0)
    log_empty_ind = log1mb.sum(1)                                # log prod (1 - b_j)
    log_u = log1mexp(log_empty_ind)
    if set_logit is None:
        log_a, log_1ma = log_u, log_empty_ind
    else:
        log_a, log_1ma = F.logsigmoid(set_logit), F.logsigmoid(-set_logit)
    log_p = (log_a - log_u)[:, None] + logb                      # log p_i = log a + log b_i - log u
    return {"logb": logb, "log_u": log_u, "log_a": log_a, "log_1ma": log_1ma, "log_p": log_p,
            "log_1mp": log1mexp(log_p.clamp(max=-1e-9))}
