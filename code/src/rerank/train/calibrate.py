"""Monotonic logistic (Platt) calibration: p = sigmoid(a * logit + b) with a > 0.

The slope is parameterised as softplus(alpha), so it stays positive and the
calibrated probabilities keep the model's ranking. The intercept absorbs the
shift caused by training on sampled negatives. Fit only on *judged* pairs from
a split disjoint from the one being reported, and only when both classes are
present; otherwise report raw probabilities with their judgment coverage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class PlattCalibrator:
    a: float = 1.0
    b: float = 0.0
    n: int = 0
    positives: int = 0
    grade_offsets: dict = field(default_factory=dict)   # grade k -> δₖ: P(g ≥ k) = σ(a·z + b − δₖ); empty = not anchored

    @classmethod
    def fit(cls, logits: np.ndarray, labels: np.ndarray, min_per_class: int = 10) -> "PlattCalibrator":
        labels = np.asarray(labels, dtype=np.float64)
        pos = int(labels.sum())
        neg = len(labels) - pos
        if pos < min_per_class or neg < min_per_class:
            raise ValueError(f"calibration needs both classes: {pos} positive, {neg} negative judged pairs")
        z = torch.tensor(logits, dtype=torch.float64)
        y = torch.tensor(labels)
        alpha = torch.tensor(0.5413, dtype=torch.float64, requires_grad=True)   # softplus(.5413) = 1
        b = torch.zeros((), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([alpha, b], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(F.softplus(alpha) * z + b, y)
            loss.backward()
            return loss

        opt.step(closure)
        return cls(float(F.softplus(alpha.detach())), float(b.detach()), len(labels), pos)

    def apply(self, logits: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a * np.asarray(logits) + self.b)))

    def grade_probs(self, logits: np.ndarray) -> dict[int, np.ndarray]:
        """P(g ≥ k) for every anchored grade, plus the fitted one (offset 0)."""
        u = self.a * np.asarray(logits) + self.b
        return {int(k): 1.0 / (1.0 + np.exp(-(u - d))) for k, d in ({"2": 0.0} | self.grade_offsets).items()}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(vars(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "PlattCalibrator":
        return cls(**json.loads(path.read_text()))


def read_scores(path: Path, threshold: int) -> tuple[np.ndarray, np.ndarray]:
    """(logits, labels) of judged rows from a score table written by `predict`."""
    z, y = [], []
    with open(path) as f:
        next(f)
        for line in f:
            _, _, logit, _, _, grade = line.rstrip("\n").split("\t")
            if int(grade) >= 0:
                z.append(float(logit))
                y.append(float(int(grade) >= threshold))
    return np.asarray(z), np.asarray(y)


def anchor_grades(cal: PlattCalibrator, logits: np.ndarray, shares: dict[int, float], fitted: int = 2) -> dict:
    """Anchor the ordinal thresholds that binary labels cannot identify.

    MS MARCO labels say only "relevant or not", so training identifies one threshold (grade `fitted`);
    the others are fixed offsets that receive no gradient. Here each other grade k gets the offset δₖ for which
    the mean P(g ≥ k) over a reference pool equals a target share of passages with grade ≥ k. The shares must
    come from outside the reported sets: teacher-score quantiles or DL21's grade distribution, never DL19/DL20.
    Offsets are monotone in the shares, so P(g ≥ 1) ≥ P(g ≥ 2) ≥ P(g ≥ 3) holds when the shares are ordered."""
    u = cal.a * np.asarray(logits, dtype=np.float64) + cal.b
    base = float(np.mean(1 / (1 + np.exp(-u))))
    out = {}
    for k, share in sorted(shares.items()):
        if (k < fitted and share < base) or (k > fitted and share > base):
            raise ValueError(f"share for grade ≥ {k} ({share}) is out of order with grade ≥ {fitted} ({base:.4f})")
        lo, hi = -30.0, 30.0
        for _ in range(100):                               # mean σ(u − δ) falls as δ grows
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.mean(1 / (1 + np.exp(-(u - mid)))) > share else (lo, mid)
        out[str(k)] = (lo + hi) / 2
    cal.grade_offsets = out
    return {"fitted_grade_share": base, "offsets": out}
