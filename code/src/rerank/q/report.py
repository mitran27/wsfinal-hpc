"""LayaRanker-Q evaluation from exported head outputs (CPU; proposal section 4).

    python -m rerank q-report --backbone <tag>        -> work/q/<tag>/report/{results.json, tables.md, figs/}

Rows: the raw reranker with global Platt (independent expected F1), the three labels-only heads, and the
extensions (continuation, distillation, RLCD continuation, RLCD). Every probability row is shown raw and
source-calibrated (intercepts fitted on calib); cross-year DL fits are a separate adaptation diagnostic.
Primary tests (labels-only, 3 seeds, seed-averaged per query, Holm over the two):
    T1  attn_hurdle vs ffn_hurdle, binary Brier on pooled DL19+DL20 judged pairs (source-calibrated)
    T2  attn_hurdle vs attn_indep, decision F1 (cap 10) on fully judged DL subpools (source-calibrated)
Secondary (reported, outside the Holm family): A1 depth ablation, attn_hurdle_b2 vs attn_hurdle on the T1 metric;
A2 feature ablation, attn_hurdle vs attn_hurdle_score (scores only, Choppy-style) on the T1 metric;
A3 candidate awareness for the independent arm, attn_indep vs ffn_indep on the T1 metric (added after the hurdle arms
failed to improve on their initialisation; reported as exploratory); A4 decision loss, attn_indep_dec vs attn_indep on the
T2 metric (Choppy-style expected-F1 training, Bahri et al. 2020); A5 attn_rank_rcr vs attn_rank on the T1 metric
(regression-compatible listwise loss, Bai et al. 2023; their ranking is compared in the ranker tables); A6 Laya teaching the decision
head how a decision model behaves (answer or abstain, how many relevant, where to cut; no passage-level targets),
distill_dec vs cont_dec on the T2 metric, and A15 on the error of its expected relevant count (DL subpools); A7 head scaling,
attn_indep_dec_xl vs attn_indep_dec on the T2 metric; A8 / A9 deep ensemble (every labels seed, logits averaged;
Lakshminarayanan et al. 2017, Ovadia et al. 2019) vs the seed-averaged single attn_indep_dec head on the T1 / T2 metrics.
Ensemble rows "ens<n>-<arm>" appear in every table.
A16 / A17 the anchored head (attn_anchor_dec: 64-wide bottleneck, pool-shape inputs, L2 anchor to the Platt start;
added after phase 1 showed every head drifting away from its Platt start) vs attn_indep_dec on the T2 / T1 metrics.
A10 the other rerankers teaching the same behaviour (distill_rr vs cont_dec, T2 metric); A11 the Laya teacher vs the reranker teacher (distill_dec vs
distill_rr). A12 / A13 two-parameter recalibration of attn_indep_dec (shift + temperature fitted on calib,
rows "<model>+scale") vs shift only, on the T1 / T2 metrics. Stacked backbones (rerank.q.stack: [h_A ; h_B ; z_B], ranking A's): S1 / S2 the stacked decision head vs
reranker A's own (same ranking, same pools; rows "<A>/labels-attn_indep_dec-s*") on the T1 / T2 metrics.
A22-A30 query-conditioning ablation (rerank.q.qfeat; extension, outside Holm): attn_anchor_dec with its [SET] conditioned
on a frozen query embedding (_qe) vs attn_anchor_dec (A22 F1, A23 Brier, A24 count error) and vs the same head fed a
deranged query's embedding (_qx, capacity-matched control; A25 / A26); scalar query statistics (_qs; A27 / A28); A29 / A30
evidence sensitivity, P(answerable) with minus without the best relevant passage on the same query (zpos - zero).
A18 / A19 Laya teaching the anchored head (distill_dec vs cont_dec on attn_anchor_dec, T2 / T1 metrics); A20 / A21 the
other rerankers teaching it. A14 Laya teaching the width-512 head on stacked backbones.
The final architecture (attn_anchor_dec head, Laya teacher, seed ensemble; row "ens<n>-final"). It was the width-512
head until phase 2: there the anchored head had the lower seldev Brier on all nine backbones and beat attn_indep_dec on
TREC DL (A16 / A17) on each backbone tested, while the width-512 head lost to attn_indep_dec on the stack (A7). F1 / F2 the deployed ensemble vs the raw reranker + Platt (expected-F1 on
Platt probabilities, the bottom line); F3 / F4 vs reranker A's simplest decision head (labels-only attn_indep_dec).
Heads read each pool's top-32 rows by raw score (train.WINDOW, the largest training pool); see train.head_outputs.
Baselines from the literature (computed here, CPU): raw + Platt and raw + isotonic probabilities; best fixed k
(chosen on calib) and oracle k for ranked list truncation (Meng et al., SIGIR 2024); reference-free abstention
signals top score, top-1 minus top-2 margin and score spread (Gisserot-Boukhlef et al., 2024); split-conformal
return sets at 90% / 95% target coverage fitted on calib (TRAQ-style); Murphy decomposition of the Brier score.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rerank.decision import set_scores
from rerank.q import decide

B_BOOT, B_PERM = 10000, 10000
ARMS = ("attn_hurdle", "attn_indep", "ffn_hurdle", "ffn_indep", "attn_indep_dec", "attn_indep_dec_xl", "attn_hurdle_b2", "attn_hurdle_score",
        "attn_rank", "attn_rank_rcr", "attn_anchor_dec")
PRIMARY = ("T1_brier_attn_vs_ffn", "T2_f1_hurdle_vs_indep")
FINAL = "attn_anchor_dec"          # the final architecture's head (Laya-taught seed ensemble; chosen after phase 2, see doc)
XL = "attn_indep_dec_xl"           # width-512 head, Laya-taught on stacked backbones (A14)
SCALED = ("attn_indep_dec",)       # arms also evaluated with a fitted temperature (tests A12, A13)
ENSEMBLE = ("attn_hurdle", "attn_indep", "attn_indep_dec", "attn_indep_dec_xl", "attn_rank_rcr", "attn_anchor_dec")   # rows "ens<n>-<arm>"


def auroc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, float)
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def ece(p, y, bins: int = 10) -> tuple[float, list]:
    p, y = np.asarray(p), np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    e, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if sel.any():
            e += sel.mean() * abs(p[sel].mean() - y[sel].mean())
            table.append([float(lo), float(hi), int(sel.sum()), float(p[sel].mean()), float(y[sel].mean())])
    return float(e), table


def brier_decomposition(p, y, bins: int = 10) -> dict:
    """Murphy (1973): Brier ~= reliability - resolution + uncertainty (binned; lower reliability, higher resolution = better)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    base = y.mean()
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rel = res = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            w = sel.mean()
            rel += w * (p[sel].mean() - y[sel].mean()) ** 2
            res += w * (y[sel].mean() - base) ** 2
    return {"reliability": float(rel), "resolution": float(res), "uncertainty": float(base * (1 - base))}


def fit_isotonic(x, y):
    """Pool-adjacent-violators fit of P(y=1 | x), non-decreasing in x; returns a vectorised predictor."""
    o = np.argsort(x, kind="stable")
    xs, ys = np.asarray(x, float)[o], np.asarray(y, float)[o]
    vals, wts, ends = [], [], []
    for xi, yi in zip(xs, ys):
        vals.append(yi); wts.append(1.0); ends.append(xi)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            wts[-2] += wts[-1]; vals[-2] = v; ends[-2] = ends[-1]
            vals.pop(); wts.pop(); ends.pop()
    ends, vals = np.array(ends), np.array(vals)
    return lambda q: vals[np.minimum(np.searchsorted(ends, np.asarray(q, float), side="left"), len(vals) - 1)]


def paired(diff: np.ndarray, seed: int = 13) -> dict:
    """Mean, bootstrap 95% CI and two-sided sign-flip permutation p of per-query differences."""
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    boots = d[rng.integers(0, len(d), (B_BOOT, len(d)))].mean(1)
    flips = (rng.integers(0, 2, (B_PERM, len(d))) * 2 - 1) * d
    perm = np.abs(flips.mean(1)) >= abs(d.mean()) - 1e-15
    return {"mean": float(d.mean()), "ci_low": float(np.quantile(boots, 0.025)),
            "ci_high": float(np.quantile(boots, 0.975)), "p": float((perm.sum() + 1) / (B_PERM + 1)), "n": int(len(d))}


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


# ---------------------------------------------------------------- one model, one split
def evaluate(ex: decide.Export, hurdle: bool, db: float, da: float, t: float | None, thr: int) -> dict:
    """Per-query records for ordinary pools and DL subpools."""
    rec = defaultdict(dict)
    pairs_p, pairs_y, pools_pa = [], [], []
    for i, sl in ex.pools():
        kind, q = str(ex.kind[i]), str(ex.qid[i])
        if kind in ("p0", "p1"):
            continue
        d = decide.decide_pool(ex, i, sl, hurdle, db, da, t)
        g = ex.grade[sl]
        y = (g >= thr).astype(float)
        judged = g >= 0
        rel = set(np.flatnonzero(y))
        r = {"k": d["k"], "a": d["a"], "conf": d["conf"], "exp_count": d["exp_count"], "n_rel": int(y.sum()),
             "count_abs_err": abs(float(d["exp_count"]) - float(y.sum())),
             "f1_ef1": set_scores(list(d["order"][:d["k"]]), rel)["f1"],
             "f1_top10": set_scores(list(d["order"][:decide.CAP]), rel)["f1"],
             "f1_best_nonempty": set_scores(list(d["order"][:d["k_best_nonempty"]]), rel)["f1"],
             "max_p": float(d["p"].max())}
        rs = np.sort(ex.r[sl])[::-1]
        r.update({"h_top": float(rs[0]), "h_margin": float(rs[0] - rs[1]) if len(rs) > 1 else float(rs[0]),
                  "h_spread": float(rs[:10].std())})
        if kind == "ord":
            pools_pa.append((d["p"][d["order"]], y[d["order"]]))
        if d["k_t"] is not None:
            r["f1_thr"] = set_scores(list(d["order"][:d["k_t"]]), rel)["f1"]
        if kind == "ord":
            r["brier_macro"] = float(np.mean((d["p"] - y) ** 2))           # all pool passages, unjudged = 0
            if judged.any():
                r["brier_judged"] = float(np.mean((d["p"][judged] - y[judged]) ** 2))
                pairs_p += list(d["p"][judged]); pairs_y += list(y[judged])
        rec[kind][q] = r
    return {"pools": dict(rec), "judged_p": np.array(pairs_p), "judged_y": np.array(pairs_y), "ord_pa": pools_pa}


def summarize(ev: dict) -> dict:
    out = {}
    for kind, qs in ev["pools"].items():
        keys = {k for r in qs.values() for k in r}
        out[kind] = {k: float(np.mean([r[k] for r in qs.values() if k in r])) for k in sorted(keys)}
        out[kind]["queries"] = len(qs)
        out[kind]["abstain_rate"] = float(np.mean([r["k"] == 0 for r in qs.values()]))
        out[kind]["count_mae"] = float(np.mean([abs(r["exp_count"] - r["n_rel"]) for r in qs.values()]))
        conf = np.array([r["conf"] for r in qs.values()])
        f1 = np.array([r["f1_best_nonempty"] for r in qs.values()])
        for name, c in (("aurc_utility", conf), ("aurc_set_prob", np.array([r["a"] for r in qs.values()])),
                        ("aurc_max_p", np.array([r["max_p"] for r in qs.values()])),
                        ("aurc_h_top", np.array([r["h_top"] for r in qs.values()])),
                        ("aurc_h_margin", np.array([r["h_margin"] for r in qs.values()])),
                        ("aurc_h_spread", np.array([r["h_spread"] for r in qs.values()]))):
            order = np.argsort(-c, kind="stable")
            out[kind][name] = float(np.mean(np.cumsum(1 - f1[order]) / np.arange(1, len(f1) + 1)))

    if len(ev["judged_p"]):
        out["judged"] = {"brier": float(np.mean((ev["judged_p"] - ev["judged_y"]) ** 2)),
                         "ece": ece(ev["judged_p"], ev["judged_y"])[0], "pairs": int(len(ev["judged_p"])),
                         "auc": auroc(ev["judged_p"], ev["judged_y"]),
                         **brier_decomposition(ev["judged_p"], ev["judged_y"])}
    return out


# ---------------------------------------------------------------- model loading
def models(root: Path) -> dict:
    out = {}
    for m in sorted(root.glob("*/meta.json")):
        meta = json.loads(m.read_text())
        out[meta["model"]] = meta
    return out


def platt_export(ex: decide.Export, A: float, B: float) -> decide.Export:
    return decide.Export(ex.meta, ex.qid, ex.kind, ex.offs, ex.pid, ex.r, A * ex.r + B, ex.grade, ex.set_logit, None)


def isotonic_export(ex: decide.Export, iso) -> decide.Export:
    q = np.clip(iso(ex.r), 1e-6, 1 - 1e-6)
    return decide.Export(ex.meta, ex.qid, ex.kind, ex.offs, ex.pid, ex.r, np.log(q / (1 - q)), ex.grade, ex.set_logit, None)


def truncation_baselines(cal: decide.Export, exports: dict) -> dict:
    """Ranked list truncation bars: best fixed k on calib ordinary pools (k = 0..CAP), and per-query oracle k."""
    def f1_at(ex, i, sl, k, thr):
        order = decide.ranking(ex.r[sl], ex.pid[sl])
        return set_scores(list(order[:k]), set(np.flatnonzero(ex.grade[sl] >= thr)))["f1"]
    ks = range(decide.CAP + 1)
    calib_f1 = {k: float(np.mean([f1_at(cal, i, sl, k, 1) for i, sl in cal.pools("ord")])) for k in ks}
    best = max(ks, key=lambda k: (calib_f1[k], -k))
    out = {"fixed_k": best, "calib_f1_by_k": calib_f1, "splits": {}}
    for s, ex in exports.items():
        thr = 2 if s in ("dl19", "dl20") else 1
        row = {}
        for kind in ("ord", "sub", "zero", "zpos"):
            pools = list(ex.pools(kind))
            if not pools:
                continue
            fixed = [f1_at(ex, i, sl, best, thr) for i, sl in pools]
            oracle = [max(f1_at(ex, i, sl, k, thr) for k in ks) for i, sl in pools]
            row[kind] = {"f1_fixed_k": float(np.mean(fixed)), "f1_oracle_k": float(np.mean(oracle)), "queries": len(pools)}
        out["splits"][s] = row
    return out


def conformal(cal_pa: list, test_pa: dict, alphas=(0.10, 0.05)) -> dict:
    """Split conformal return sets: return every passage with p >= lambda. lambda is the finite-sample alpha quantile
    of max_{relevant} p over calib pools with a relevant passage, so P(set holds a relevant passage) >= 1 - alpha
    when test pools are exchangeable with calib (MS MARCO dev); TREC DL (grade >= 2) is a shifted test."""
    s = np.sort([p[y > 0].max() for p, y in cal_pa if (y > 0).any()])
    out = {}
    for a in alphas:
        j = int(np.floor(a * (len(s) + 1))) - 1
        lam = float(s[j]) if j >= 0 else 0.0
        row = {"lambda": lam, "calib_pools": len(s)}
        for split, pa in test_pa.items():
            pos = [(p, y) for p, y in pa if (y > 0).any()]
            if pos:
                row[split] = {"coverage": float(np.mean([(p[y > 0] >= lam).any() for p, y in pos])),
                              "mean_set_size": float(np.mean([(p >= lam).sum() for p, y in pos])),
                              "median_set_size": float(np.median([(p >= lam).sum() for p, y in pos])), "pools": len(pos)}
        out[f"{1 - a:.2f}"] = row
    return out


def _is_ranker(mdir: Path) -> bool:
    from rerank.q.head import RANKERS
    m = mdir / "meta.json"
    return m.exists() and json.loads(m.read_text()).get("variant") in RANKERS


def ranking_identical(root: Path, split: str) -> bool:
    """Every decision head (rankers excluded: they may reorder by design) keeps the frozen reranker's order."""
    ref = None
    for f in sorted(f for f in root.glob(f"*/{split}.npz") if not _is_ranker(f.parent)):
        d = np.load(f)
        sig = (d["pid"].tobytes(), d["r"].tobytes())
        if ref is None:
            ref = sig
        elif sig != ref:
            return False
    return True


def _rank_scores(ex: decide.Export, qrels: dict, sparse: bool) -> dict:
    """Per query of the ordinary pools: MRR@10 (sparse MS MARCO judgments) or nDCG@10 (linear gain, ideal from qrels)."""
    out = {}
    for i, sl in ex.pools("ord"):
        q = str(ex.qid[i])
        order = decide.ranking(ex.r[sl], ex.pid[sl])[:10]
        rel = qrels.get(q, {})
        g = [rel.get(str(pid), 0) for pid in ex.pid[sl][order]]
        if sparse:
            hit = [k for k, x in enumerate(g) if x >= 1]
            out[q] = 1.0 / (hit[0] + 1) if hit else 0.0
        else:
            ideal = sorted((x for x in rel.values() if x > 0), reverse=True)[:10]
            idcg = sum(x / np.log2(k + 2) for k, x in enumerate(ideal))
            if idcg > 0:
                out[q] = sum(x / np.log2(k + 2) for k, x in enumerate(g)) / idcg
    return out


def ranking_table(cfg, root: Path, ms: dict) -> dict:
    """Each candidate-aware ranker arm (seed-averaged per query) vs the frozen reranker's order: {arm: {split: ...}};
    arms: the labels-only rankers and the vote-taught ranker with its matched continuation."""
    from rerank.q.head import RANKERS
    base = next((m for m, meta in sorted(ms.items()) if meta.get("variant") not in RANKERS), None)
    out = {}
    for v in RANKERS:
        for st in ("labels", "vote_rank", "cont_rank"):
            rankers = sorted(m for m, meta in ms.items() if meta.get("variant") == v and meta.get("stage") == st)
            if rankers and base is not None:
                t = _ranking_arm(cfg, root, rankers, base)
                if t:
                    out[v if st == "labels" else f"{v} {st}"] = t
    return out


def _vote(cfg, split: str, tags, ex: decide.Export):
    """Equal-weight vote of rerankers on an export's rows: the mean of their calib-standardised scores (None if one is
    not cached on this split)."""
    from rerank.data import io
    zs = []
    for t in tags:
        d = cfg.work / "features" / t
        if not (d / split / "meta.json").exists() or not (d / "calib" / "scores.npy").exists():
            return None
        rc = np.load(d / "calib" / "scores.npy").astype(np.float64)
        sc = np.load(d / split / "scores.npy").astype(np.float64)
        pos = {}
        for q, cands in io.read_candidates(d / split / "pairs.tsv").items():
            for c in cands:
                pos[(q, c.pid)] = len(pos)
        rows = [pos.get((str(ex.qid[i]), str(pid))) for i, sl in ex.pools() for pid in ex.pid[sl]]
        if any(r is None for r in rows):
            return None
        zs.append((sc[rows] - rc.mean()) / (rc.std() or 1.0))
    return np.mean(zs, 0)


def ranking_votes(cfg, root: Path, tag: str, base: str, ms: dict) -> dict:
    """Per-query ranking quality on seldev / dev (MRR@10) and DL19 / DL20 (nDCG@10) of: the frozen reranker's order,
    the six screened rerankers' vote, the stack's two-part vote, and the vote-taught ranker and its continuation
    (seed-averaged). Returns {arm: {split: {qid: value}}}."""
    from rerank.data.splits import split_spec
    from rerank.q import stack
    from rerank.q.teachers import RR_POOL
    groups = {"vote of the six rerankers": RR_POOL}
    pa = stack.parts(cfg, tag)
    if pa:
        groups["vote of the two stacked rerankers"] = pa
    heads = {st: sorted(m for m, meta in ms.items() if meta.get("stage") == st) for st in ("vote_rank", "cont_rank")}
    out = defaultdict(dict)
    for s in ("seldev", "dev", "dl19", "dl20"):
        f = root / base / f"{s}.npz"
        if not f.exists():
            continue
        qrels, sparse = split_spec(cfg, s).qrels(), s in ("seldev", "dev")
        ex = decide.Export.load(f)
        out["reranker order"][s] = _rank_scores(ex, qrels, sparse)
        for g, tags in groups.items():
            v = _vote(cfg, s, tags, ex)
            if v is not None:
                out[g][s] = _rank_scores(decide.Export(ex.meta, ex.qid, ex.kind, ex.offs, ex.pid, v, ex.z, ex.grade,
                                                       ex.set_logit, None), qrels, sparse)
        for st, mm in heads.items():
            per = [_rank_scores(decide.Export.load(root / m / f"{s}.npz"), qrels, sparse) for m in mm
                   if (root / m / f"{s}.npz").exists()]
            if per:
                qs = set(per[0]).intersection(*per[1:])
                out[f"vote-taught ranker ({st})" if st == "vote_rank" else "its continuation (cont_rank)"][s] = \
                    {q: float(np.mean([p_[q] for p_ in per])) for q in qs}
    return dict(out)


def ranking_tests(votes: dict) -> dict:
    """Paired tests on DL19+DL20 pooled nDCG@10 and on dev MRR@10."""
    pairs = {"R1_vote6_vs_reranker": ("vote of the six rerankers", "reranker order"),
             "R2_vote2_vs_reranker": ("vote of the two stacked rerankers", "reranker order"),
             "R3_vote_taught_ranker_vs_reranker": ("vote-taught ranker (vote_rank)", "reranker order"),
             "R4_vote_taught_vs_continuation": ("vote-taught ranker (vote_rank)", "its continuation (cont_rank)")}
    out = {}
    for name, (a, b) in pairs.items():
        if a not in votes or b not in votes:
            continue
        for tag_, splits in (("dl", ("dl19", "dl20")), ("dev", ("dev",))):
            d = [votes[a][s][q] - votes[b][s][q] for s in splits if s in votes[a] and s in votes[b]
                 for q in votes[a][s] if q in votes[b][s]]
            if d:
                out[f"{name}_{tag_}"] = paired(np.array(d)) | {"a": a, "b": b,
                                                              "metric": "nDCG@10" if tag_ == "dl" else "MRR@10"}
    return out


def pool_table(cfg, root: Path, base: str) -> dict:
    """The frozen reranker's ranking quality on BM25, dense and hybrid first-stage pools, on the queries all of a
    split's pools share."""
    from rerank.data.splits import split_spec
    out = {}
    for b in ("dev", "dl19", "dl20"):
        per = {}
        for kind in ("", "-dense", "-hybrid"):
            s = b + kind
            f = root / base / f"{s}.npz"
            if not f.exists():
                continue
            try:
                qrels = split_spec(cfg, s).qrels()
            except Exception:
                continue
            per[s] = _rank_scores(decide.Export.load(f), qrels, b == "dev")
        common = set.intersection(*(set(v) for v in per.values())) if per else set()
        for s, v in per.items():
            if len(per) > 1 and common:
                out[s] = {"metric": "MRR@10" if b == "dev" else "nDCG@10",
                          "value": float(np.mean([v[q] for q in common])), "queries": len(common)}
    return out


def diversity_table(cfg, name: str, load, hurdle: bool, icp: dict) -> dict:
    """The diversity parameter lam on TREC DL pools: nDCG@10, near-duplicate-aware nDCG@10 (a relevant passage that
    near-duplicates a higher-ranked relevant one earns nothing), near-duplicate pairs and intra-list similarity in the
    top 10, expected number of distinct relevant passages in the top 10."""
    from rerank.data.splits import split_spec
    from rerank.q import diversity as D
    res = {}
    for s in ("dl19", "dl20"):
        ex = load(s)
        if ex is None:
            continue
        qrels = split_spec(cfg, s).qrels()
        texts = D.pool_texts(cfg, s, ex.pid)
        rows = defaultdict(lambda: defaultdict(list))
        for i, sl in ex.pools("ord"):
            q = str(ex.qid[i])
            rel = qrels.get(q, {})
            ideal = sorted((x for x in rel.values() if x > 0), reverse=True)[:10]
            idcg = sum(x / np.log2(k + 2) for k, x in enumerate(ideal))
            if idcg <= 0:
                continue
            p = decide.pool_probs(ex.z[sl], float(ex.set_logit[i]), hurdle, icp["delta_b"], icp["delta_a"])["p"]
            pids = [str(x) for x in ex.pid[sl]]
            S = D.similarity([texts.get(x, "") for x in pids])
            gains = np.array([rel.get(x, 0) for x in pids], float)
            base = decide.ranking(ex.r[sl], ex.pid[sl])
            disc = 1 / np.log2(np.arange(2, 12))
            for lam in D.LAMBDAS:
                o = D.diversify(p, S, base, lam)
                st = D.list_stats(p, S, o)
                rows[lam]["ndcg@10"].append(float(gains[o[:10]] @ disc[:len(o[:10])] / idcg))
                rows[lam]["dedup_ndcg@10"].append(float(D.dedup_gains(gains, S, o[:10]) @ disc[:len(o[:10])] / idcg))
                for k_ in ("near_duplicate_pairs", "intra_list_similarity", "expected_distinct_relevant"):
                    rows[lam][k_].append(st[k_])
        res[s] = {str(lam): {k_: float(np.mean(v)) for k_, v in r.items()} | {"queries": len(r["ndcg@10"])}
                  for lam, r in rows.items()}
    return {"model": name, "splits": res}


def _ranking_arm(cfg, root: Path, rankers: list, base: str) -> dict:
    from rerank.data.splits import split_spec
    splits = sorted({f.stem for f in (root / rankers[0]).glob("*.npz")} - {"calib", "val", "qtrain"})
    out = {}
    for s in splits:
        if not (root / base / f"{s}.npz").exists():
            continue
        try:
            qrels = split_spec(cfg, s.split("@")[0]).qrels()
        except Exception:                                       # split files not present here
            continue
        sparse = s.split("@")[0].split("-")[0] in ("seldev", "dev")
        raw = _rank_scores(decide.Export.load(root / base / f"{s}.npz"), qrels, sparse)
        per = [_rank_scores(decide.Export.load(root / m / f"{s}.npz"), qrels, sparse) for m in rankers]
        qs = sorted(set(raw).intersection(*per))
        if not qs:
            continue
        rk = np.array([np.mean([p[q] for p in per]) for q in qs])
        rw = np.array([raw[q] for q in qs])
        out[s] = {"metric": "MRR@10" if sparse else "nDCG@10", "raw": float(rw.mean()), "ranker": float(rk.mean()),
                  "seeds": [float(np.mean([p[q] for q in qs])) for p in per], **paired(rk - rw)}
    return out


def build(cfg, tag: str) -> dict:
    root = cfg.work / "q" / tag
    out_dir = root / "report"
    (out_dir / "figs").mkdir(parents=True, exist_ok=True)
    ms = models(root)
    splits = [s for s in ("seldev", "val", "dev", "dl19", "dl20") if any((root / m / f"{s}.npz").exists() for m in ms)]
    res = {"backbone": tag, "models": {}, "ranking_identical": {s: ranking_identical(root, s) for s in splits + ["calib"]}}
    per_query = {}                                           # (model, split, calib-mode) -> per-query records

    def run_model(name: str, load, hurdle: bool):
        cal_ex = load("calib")
        icp = decide.fit_intercepts(cal_ex, hurdle)
        # global threshold on calib ordinary pools (calibrated probabilities)
        probs, rels = [], []
        for i, sl in cal_ex.pools("ord"):
            pr = decide.pool_probs(cal_ex.z[sl], float(cal_ex.set_logit[i]), hurdle, icp["delta_b"], icp["delta_a"])
            probs.append(pr["p"]); rels.append(cal_ex.grade[sl] >= 1)
        t = decide.choose_threshold(probs, rels)
        entry = {"intercepts": icp, "threshold": t, "splits": {}}
        cal_ev = evaluate(cal_ex, hurdle, icp["delta_b"], icp["delta_a"], None, 1)
        for s in splits:
            ex = load(s)
            if ex is None:
                continue
            thr = 2 if s in ("dl19", "dl20") else 1
            for mode, (db, da) in (("raw", (0.0, 0.0)), ("src", (icp["delta_b"], icp["delta_a"]))):
                ev = evaluate(ex, hurdle, db, da, t if mode == "src" else None, thr)
                entry["splits"].setdefault(s, {})[mode] = summarize(ev)
                if "zero" in ev["pools"] and "zpos" in ev["pools"]:   # matched pools: none vs one relevant passage
                    rs = list(ev["pools"]["zero"].values()) + list(ev["pools"]["zpos"].values())
                    lab = np.array([0] * len(ev["pools"]["zero"]) + [1] * len(ev["pools"]["zpos"]), float)
                    entry["splits"][s][mode]["answerable"] = {
                        sig: auroc(np.array([r[key] for r in rs]), lab) for sig, key in
                        (("set_prob", "a"), ("utility", "conf"), ("max_p", "max_p"), ("top", "h_top"),
                         ("margin", "h_margin"), ("spread", "h_spread"))}
                per_query[(name, s, mode)] = ev
        entry["conformal"] = conformal(cal_ev["ord_pa"], {s: per_query[(name, s, "src")]["ord_pa"] for s in splits
                                                           if (name, s, "src") in per_query and s != "seldev"})
        for a, b in (("dl19", "dl20"), ("dl20", "dl19")):    # adaptation diagnostic: fit on one DL year
            fa = load(a)
            if fa is None or load(b) is None:
                continue
            ic = decide.fit_intercepts(_judged_only(fa, 2), hurdle, threshold=2, weak=0.0, mask_top=0)
            ev = evaluate(load(b), hurdle, ic["delta_b"], ic["delta_a"], None, 2)
            entry["splits"].setdefault(b, {})["xfit"] = summarize(ev)
        res["models"][name] = entry

    def loader(m, transform=None):
        def f(s):
            p = root / m / f"{s}.npz"
            if not p.exists():
                return None
            ex = decide.Export.load(p)
            return transform(ex) if transform else ex
        return f

    any_model = next(iter(ms))
    cal = decide.Export.load(root / any_model / "calib.npz")
    sel = cal.kind == "ord"
    rows = np.concatenate([np.arange(cal.offs[i], cal.offs[i + 1]) for i in np.flatnonzero(sel)])
    A, B = decide.fit_platt_raw(cal.r[rows], (cal.grade[rows] >= 1).astype(float))
    res["raw_platt"] = {"a": A, "b": B}
    run_model("raw+platt", loader(any_model, lambda ex: platt_export(ex, A, B)), hurdle=False)
    iso = fit_isotonic(cal.r[rows], (cal.grade[rows] >= 1).astype(float))
    run_model("raw+isotonic", loader(any_model, lambda ex: isotonic_export(ex, iso)), hurdle=False)
    res["truncation"] = truncation_baselines(cal, {s: loader(any_model)(s) for s in splits})
    for m, meta in ms.items():
        run_model(m, loader(m), meta["hurdle"])
    from rerank.q import stack
    groups = defaultdict(list)                               # extra seed-averaged arms for the tests (prefix:variant)
    for m, meta in ms.items():                               # two-parameter recalibration (shift + temperature)
        if meta.get("stage") == "labels" and meta["variant"] in SCALED:
            sc = decide.fit_intercepts(loader(m)("calib"), meta["hurdle"], scale=True)
            res.setdefault("temperature", {})[m] = sc
            groups[f"scale:{meta['variant']}"].append(f"{m}+scale")
            run_model(f"{m}+scale", loader(m, lambda ex, sc=sc: decide.scale_export(ex, sc["scale_b"], sc["scale_a"])),
                      meta["hurdle"])
    pa = stack.parts(cfg, tag)                               # stacked backbone: reranker A's own decision heads
    if pa:
        proot = cfg.work / "q" / (pa[0] + (f"+{tag.split('+')[1]}" if "+" in tag else ""))
        for m, meta in models(proot).items() if proot.exists() else ():
            if meta.get("stage") == "labels" and meta["variant"] == "attn_indep_dec" and (proot / m / "calib.npz").exists():
                name = f"{pa[0]}/{m}"
                groups[f"primary:{meta['variant']}"].append(name)

                def p_load(s, m=m):
                    f = proot / m / f"{s}.npz"
                    return decide.Export.load(f) if f.exists() else None
                run_model(name, p_load, meta["hurdle"])
    ens = {}                                                  # deep ensembles: every labels seed of an arm, logits averaged
    div_load, div_hurdle = {}, {}
    for v in ENSEMBLE:
        mm = sorted(m for m, meta in ms.items() if meta.get("stage") == "labels" and meta["variant"] == v)
        if len(mm) > 1:
            def ens_load(s, mm=mm):
                exs = [loader(m)(s) for m in mm]
                return None if any(e is None for e in exs) else decide.average_exports(exs)
            ens[v] = f"ens{len(mm)}-{v}"
            run_model(ens[v], ens_load, ms[mm[0]]["hurdle"])
            div_load[ens[v]], div_hurdle[ens[v]] = ens_load, ms[mm[0]]["hurdle"]
    fm = sorted(m for m, meta in ms.items() if meta.get("stage") == "distill_dec" and meta["variant"] == FINAL)
    if len(fm) > 1:                                           # the final architecture, deployed as a seed ensemble
        def fin_load(s, fm=fm):
            exs = [loader(m)(s) for m in fm]
            return None if any(e is None for e in exs) else decide.average_exports(exs)
        ens["final"] = f"ens{len(fm)}-final"
        run_model(ens["final"], fin_load, False)
        div_load[ens["final"]], div_hurdle[ens["final"]] = fin_load, False
    groups["base:raw+platt"] = ["raw+platt"]

    # ---- primary tests (seed-averaged per query)
    def seed_avg(arm: str, split: str, kind: str, key: str, mode="src") -> dict:
        if arm.startswith("ens:"):                            # the ensemble's own per-query values
            pq = per_query.get((ens.get(arm[4:]), split, mode), {"pools": {}})
            return {q: float(r[key]) for q, r in pq["pools"].get(kind, {}).items() if key in r}
        if arm.split(":")[0] in ("primary", "scale", "base"):  # rows of an extra group, seed-averaged
            vals = defaultdict(list)
            for m in groups.get(arm, []):
                for q, r in per_query.get((m, split, mode), {"pools": {}})["pools"].get(kind, {}).items():
                    if key in r:
                        vals[q].append(r[key])
            return {q: float(np.mean(v)) for q, v in vals.items()}
        stage, arm = arm.split("/") if "/" in arm else ("labels", arm)
        vals = defaultdict(list)
        for m, meta in ms.items():
            if meta.get("stage") == stage and meta["variant"] == arm and (m, split, mode) in per_query:
                for q, r in per_query[(m, split, mode)]["pools"].get(kind, {}).items():
                    if key in r:
                        vals[q].append(r[key])
        return {q: float(np.mean(v)) for q, v in vals.items()}

    tests = {}
    for name, (a, b, kind, key, sign) in {"T1_brier_attn_vs_ffn": ("attn_hurdle", "ffn_hurdle", "ord", "brier_judged", -1),
                                          "T2_f1_hurdle_vs_indep": ("attn_hurdle", "attn_indep", "sub", "f1_ef1", 1),
                                          "A1_brier_2blocks_vs_1": ("attn_hurdle_b2", "attn_hurdle", "ord", "brier_judged", -1),
                                          "A2_brier_features_vs_scores": ("attn_hurdle", "attn_hurdle_score", "ord", "brier_judged", -1),
                                          "A3_brier_attn_vs_ffn_indep": ("attn_indep", "ffn_indep", "ord", "brier_judged", -1),
                                          "A4_f1_decision_loss": ("attn_indep_dec", "attn_indep", "sub", "f1_ef1", 1),
                                          "A5_brier_rcr_vs_rank": ("attn_rank_rcr", "attn_rank", "ord", "brier_judged", -1),
                                          "A6_f1_laya_teacher_dec": ("distill_dec/attn_indep_dec", "cont_dec/attn_indep_dec", "sub", "f1_ef1", 1),
                                          "A7_f1_bigger_head": ("attn_indep_dec_xl", "attn_indep_dec", "sub", "f1_ef1", 1),
                                          "A8_brier_seed_ensemble": ("ens:attn_indep_dec", "attn_indep_dec", "ord", "brier_judged", -1),
                                          "A10_f1_reranker_teacher_dec": ("distill_rr/attn_indep_dec", "cont_dec/attn_indep_dec", "sub", "f1_ef1", 1),
                                          "A11_f1_laya_vs_reranker_teacher": ("distill_dec/attn_indep_dec", "distill_rr/attn_indep_dec", "sub", "f1_ef1", 1),
                                          "A12_brier_temperature_dec": ("scale:attn_indep_dec", "attn_indep_dec", "ord", "brier_judged", -1),
                                          "A13_f1_temperature_dec": ("scale:attn_indep_dec", "attn_indep_dec", "sub", "f1_ef1", 1),
                                          "A15_count_laya_teacher_dec": ("distill_dec/attn_indep_dec", "cont_dec/attn_indep_dec", "sub", "count_abs_err", -1),
                                          "A14_f1_laya_teacher_final_head": ("distill_dec/attn_indep_dec_xl", "cont_dec/attn_indep_dec_xl", "sub", "f1_ef1", 1),
                                          "F1_brier_final_vs_raw_platt": ("ens:final", "base:raw+platt", "ord", "brier_judged", -1),
                                          "F2_f1_final_vs_raw_platt": ("ens:final", "base:raw+platt", "sub", "f1_ef1", 1),
                                          "F3_brier_final_vs_simplest_head": ("ens:final", "primary:attn_indep_dec", "ord", "brier_judged", -1),
                                          "F4_f1_final_vs_simplest_head": ("ens:final", "primary:attn_indep_dec", "sub", "f1_ef1", 1),
                                          "S1_brier_stacked_vs_own": ("labels/attn_indep_dec", "primary:attn_indep_dec", "ord", "brier_judged", -1),
                                          "S2_f1_stacked_vs_own": ("labels/attn_indep_dec", "primary:attn_indep_dec", "sub", "f1_ef1", 1),
                                          "A9_f1_seed_ensemble": ("ens:attn_indep_dec", "attn_indep_dec", "sub", "f1_ef1", 1),
                                          "A16_f1_anchored_head": ("attn_anchor_dec", "attn_indep_dec", "sub", "f1_ef1", 1),
                                          "A17_brier_anchored_head": ("attn_anchor_dec", "attn_indep_dec", "ord", "brier_judged", -1),
                                          "A18_f1_laya_teacher_anchored": ("distill_dec/attn_anchor_dec", "cont_dec/attn_anchor_dec", "sub", "f1_ef1", 1),
                                          "A19_brier_laya_teacher_anchored": ("distill_dec/attn_anchor_dec", "cont_dec/attn_anchor_dec", "ord", "brier_judged", -1),
                                          "A20_f1_reranker_teacher_anchored": ("distill_rr/attn_anchor_dec", "cont_dec/attn_anchor_dec", "sub", "f1_ef1", 1),
                                          "A21_brier_reranker_teacher_anchored": ("distill_rr/attn_anchor_dec", "cont_dec/attn_anchor_dec", "ord", "brier_judged", -1),
                                          # query-conditioning ablation (rerank.q.qfeat): Q3 correct query embedding, Q2 deranged
                                          # embedding (capacity-matched control), Q1 scalar query statistics, Q0 attn_anchor_dec
                                          "A22_f1_query_emb": ("attn_anchor_dec_qe", "attn_anchor_dec", "sub", "f1_ef1", 1),
                                          "A23_brier_query_emb": ("attn_anchor_dec_qe", "attn_anchor_dec", "ord", "brier_judged", -1),
                                          "A24_count_query_emb": ("attn_anchor_dec_qe", "attn_anchor_dec", "sub", "count_abs_err", -1),
                                          "A25_f1_query_vs_deranged": ("attn_anchor_dec_qe", "attn_anchor_dec_qx", "sub", "f1_ef1", 1),
                                          "A26_brier_query_vs_deranged": ("attn_anchor_dec_qe", "attn_anchor_dec_qx", "ord", "brier_judged", -1),
                                          "A27_f1_query_scalars": ("attn_anchor_dec_qs", "attn_anchor_dec", "sub", "f1_ef1", 1),
                                          "A28_brier_query_scalars": ("attn_anchor_dec_qs", "attn_anchor_dec", "ord", "brier_judged", -1)}.items():
        da, db = {}, {}
        for s in ("dl19", "dl20"):
            da.update({f"{s}:{q}": v for q, v in seed_avg(a, s, kind, key).items()})
            db.update({f"{s}:{q}": v for q, v in seed_avg(b, s, kind, key).items()})
        common = sorted(set(da) & set(db))
        if common:
            diff = np.array([da[q] - db[q] for q in common])
            tests[name] = paired(diff) | {"a": a, "b": b, "metric": key, "pools": kind,
                                          "better_if": "negative" if sign < 0 else "positive"}
    # evidence sensitivity: P(answerable) on the same query with vs without its best relevant passage (DL zpos vs zero);
    # a head answering from the query rather than the pool would shrink this gap
    gaps = {}
    for arm in ("attn_anchor_dec", "attn_anchor_dec_qs", "attn_anchor_dec_qe", "attn_anchor_dec_qx"):
        g = {}
        for s in ("dl19", "dl20"):
            zp, z0 = seed_avg(arm, s, "zpos", "a"), seed_avg(arm, s, "zero", "a")
            g.update({f"{s}:{q}": zp[q] - z0[q] for q in set(zp) & set(z0)})
        if g:
            gaps[arm] = g
    if gaps:
        res["q_evidence_gap"] = {a: {"mean": float(np.mean(list(g.values()))), "queries": len(g)} for a, g in gaps.items()}
        for name, a in (("A29_evidence_gap_query_emb", "attn_anchor_dec_qe"), ("A30_evidence_gap_query_scalars", "attn_anchor_dec_qs")):
            if a in gaps and "attn_anchor_dec" in gaps:
                common = sorted(set(gaps[a]) & set(gaps["attn_anchor_dec"]))
                tests[name] = paired(np.array([gaps[a][q] - gaps["attn_anchor_dec"][q] for q in common])) | {
                    "a": a, "b": "attn_anchor_dec", "metric": "a(zpos) - a(zero)", "pools": "zpos/zero",
                    "better_if": "positive"}
    if tests:
        adj = holm({k: v["p"] for k, v in tests.items() if k in PRIMARY})
        for k in adj:
            tests[k]["p_holm"] = adj[k]
    res["tests"] = tests
    res["extensions"] = _extensions(res, ms)
    res["ranking"] = ranking_table(cfg, root, ms)
    from rerank.q.head import RANKERS
    base = next((m for m, meta in sorted(ms.items()) if meta.get("variant") not in RANKERS and meta.get("stage") == "labels"), None)
    if base is not None:
        votes = ranking_votes(cfg, root, tag, base, ms)
        res["ranking_votes"] = {a: {s_: {"mean": float(np.mean(list(v.values()))), "queries": len(v)} for s_, v in d.items()}
                                for a, d in votes.items()}
        res["ranking_tests"] = ranking_tests(votes)
        res["pools"] = pool_table(cfg, root, base)
    dv = ens.get("final") or ens.get("attn_indep_dec")
    if dv and dv in res["models"]:
        try:
            res["diversity"] = diversity_table(cfg, dv, div_load[dv], div_hurdle[dv], res["models"][dv]["intercepts"])
        except (FileNotFoundError, KeyError, OSError) as e:          # collection text not on this machine
            print(f"diversity table skipped: {e}")
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    md = tables_md(res, ms)
    for v, tab in res["ranking"].items():
        md += (f"\n\n## Candidate-aware ranker ({v}) vs the frozen reranker's order\n\n"
               "Seed-averaged per query; paired bootstrap 95% CI and sign-flip p. Selected on seldev MRR@10 only."
               + (" Listwise loss on the head's own sigmoid probabilities (RCR, Bai et al. 2023)." if v.endswith("_rcr") else "")
               + f"\n\n| split | metric | frozen | {v} | diff | 95% CI | p | queries |\n|---|---|---|---|---|---|---|---|\n"
               + "\n".join(f"| {s} | {r['metric']} | {r['raw']:.4f} | {r['ranker']:.4f} | {r['mean']:+.4f} | "
                           f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['p']:.3f} | {r['n']} |"
                           for s, r in tab.items()) + "\n")
    md += _ranking_md(res)
    (out_dir / "tables.md").write_text(md)
    try:
        figures(res, per_query, ms, out_dir / "figs")
    except ImportError as e:                                  # tables and results.json are already written
        print(f"figures skipped: {e}")
    return res


def _ranking_md(res: dict) -> str:
    from rerank.q.train import STEPS
    L = []
    if res.get("ranking_votes"):
        sp = ("seldev", "dev", "dl19", "dl20")
        L += ["", "## Ranking: the reranker's order vs voting and learnt rankers", "",
              "MRR@10 on the sparse MS MARCO splits (seldev = selection, dev = test), nDCG@10 on TREC DL. Vote = mean of "
              "calib-standardised scores, equal weights; the vote-taught ranker continues labels-attn_rank_rcr with the "
              "six rerankers' vote as a listwise teacher next to the labels (fixed " f"{STEPS['distill']} steps, matched continuation).", "",
              "| Ranking | " + " | ".join(sp) + " |", "|---|" + "---|" * len(sp)]
        for a, d in res["ranking_votes"].items():
            L.append(f"| {a} | " + " | ".join(_f(d[s_]["mean"]) if s_ in d else "—" for s_ in sp) + " |")
    if res.get("ranking_tests"):
        L += ["", "| Test (a − b) | metric | mean | 95% CI | p | queries |", "|---|---|---|---|---|---|"]
        for k, t in res["ranking_tests"].items():
            L.append(f"| {k}: {t['a']} vs {t['b']} | {t['metric']} | {_f(t['mean'],4)} | [{_f(t['ci_low'],4)}, "
                     f"{_f(t['ci_high'],4)}] | {_f(t['p'],3)} | {t['n']} |")
    if res.get("pools"):
        L += ["", "## First-stage pools: the frozen reranker on BM25, dense and hybrid candidates (same queries)", "",
              "| Pool | metric | value | queries |", "|---|---|---|---|"]
        L += [f"| {s_} | {r['metric']} | {_f(r['value'])} | {r['queries']} |" for s_, r in res["pools"].items()]
    dv = res.get("diversity")
    if dv and dv.get("splits"):
        L += ["", f"## Diversity parameter λ (model {dv['model']}; TREC DL, top 10)", "",
              "λ = 0 keeps the ranking; λ = 1 greedily maximises the expected number of distinct relevant passages "
              "(TF-IDF near-duplicates, cosine > 0.8). Dedup nDCG gives no gain to a relevant near-duplicate of a "
              "higher-ranked relevant passage.", "",
              "| Split | λ | nDCG@10 | dedup nDCG@10 | near-duplicate pairs | intra-list similarity | E[distinct relevant] |",
              "|---|---|---|---|---|---|---|"]
        for s_, rows in dv["splits"].items():
            for lam, r in rows.items():
                L.append(f"| {s_} | {lam} | {_f(r['ndcg@10'])} | {_f(r['dedup_ndcg@10'])} | {_f(r['near_duplicate_pairs'],2)} | "
                         f"{_f(r['intra_list_similarity'],3)} | {_f(r['expected_distinct_relevant'],2)} |")
    return "\n".join(L) + ("\n" if L else "")


def _judged_only(ex: decide.Export, thr: int) -> decide.Export:
    """Ordinary DL pools restricted to judged rows (for the cross-year diagnostic fit)."""
    keep_rows, offs, pools = [], [0], []
    for i, sl in ex.pools("ord"):
        idx = np.arange(sl.start, sl.stop)[ex.grade[sl] >= 0]
        if len(idx):
            keep_rows.append(idx); pools.append(i); offs.append(offs[-1] + len(idx))
    rows = np.concatenate(keep_rows)
    return decide.Export(ex.meta, ex.qid[pools], ex.kind[pools], np.array(offs), ex.pid[rows], ex.r[rows], ex.z[rows],
                         ex.grade[rows], ex.set_logit[pools], None)


def _extensions(res: dict, ms: dict) -> dict:
    rows = {}
    for fam, stage in [("attn_hurdle", st) for st in ("labels", "cont", "distill", "rcont", "rlcd")] + \
                      [("attn_indep_dec", st) for st in ("labels", "cont_dec", "distill_dec", "distill_rr")] + \
                      [(FINAL, st) for st in ("labels", "cont_dec", "distill_dec", "distill_rr")] + \
                      [(XL, st) for st in ("labels", "cont_dec", "distill_dec")]:
        mm = [m for m, meta in ms.items() if meta.get("stage") == stage and meta["variant"] == fam]
        if not mm:
            continue
        get = lambda s, kind, k, mode="src": [res["models"][m]["splits"].get(s, {}).get(mode, {}).get(kind, {}).get(k)
                                              for m in mm]
        def avg(xs):
            xs = [x for x in xs if x is not None]
            return float(np.mean(xs)) if xs else None
        rows[stage if fam == "attn_hurdle" else f"{fam} {stage}"] = {"models": mm, "seldev_brier_sel": float(np.mean([ms[m]["seldev_brier"] for m in mm])),
                       "seldev_f1_sel": float(np.mean([ms[m]["seldev_f1"] for m in mm])),
                       "dl19_brier": avg([res["models"][m]["splits"].get("dl19", {}).get("src", {}).get("judged", {}).get("brier") for m in mm]),
                       "dl20_brier": avg([res["models"][m]["splits"].get("dl20", {}).get("src", {}).get("judged", {}).get("brier") for m in mm]),
                       "dl19_sub_f1": avg(get("dl19", "sub", "f1_ef1")), "dl20_sub_f1": avg(get("dl20", "sub", "f1_ef1"))}
    return rows


def _f(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def tables_md(res: dict, ms: dict) -> str:
    L = [f"# LayaRanker-Q results · backbone `{res['backbone']}`", "",
         "Ranking is the frozen reranker's in every decision-head row; attn_rank may reorder and has its own table below (identical runs checked: "
         + ", ".join(f"{s} {'yes' if v else 'NO'}" for s, v in res["ranking_identical"].items()) + ").", "",
         "## Calibration (TREC DL judged pairs, binary grade ≥ 2)", "",
         "| Model | DL19 Brier raw | DL19 Brier src | DL19 ECE src | DL20 Brier raw | DL20 Brier src | DL20 ECE src | DL20 Brier xfit (DL19→20) |",
         "|---|---|---|---|---|---|---|---|"]
    def j(m, s, mode, k):
        return res["models"][m]["splits"].get(s, {}).get(mode, {}).get("judged", {}).get(k)
    for m in res["models"]:
        L.append(f"| {m} | {_f(j(m,'dl19','raw','brier'))} | {_f(j(m,'dl19','src','brier'))} | {_f(j(m,'dl19','src','ece'))} | "
                 f"{_f(j(m,'dl20','raw','brier'))} | {_f(j(m,'dl20','src','brier'))} | {_f(j(m,'dl20','src','ece'))} | {_f(j(m,'dl20','xfit','brier'))} |")
    L += ["", "## Decisions (source-calibrated, return cap 10)", "",
          "| Model | DL sub F1 ef1 (19/20) | DL sub F1 thr | DL sub F1 top10 | count MAE sub | abstain on zero pools | abstain on matched positive pools | seldev F1 ef1 (proxy) | dev F1 ef1 (proxy) |",
          "|---|---|---|---|---|---|---|---|---|"]
    def k_(m, s, kind, k):
        return res["models"][m]["splits"].get(s, {}).get("src", {}).get(kind, {}).get(k)
    for m in res["models"]:
        L.append(f"| {m} | {_f(k_(m,'dl19','sub','f1_ef1'),3)} / {_f(k_(m,'dl20','sub','f1_ef1'),3)} | "
                 f"{_f(k_(m,'dl19','sub','f1_thr'),3)} / {_f(k_(m,'dl20','sub','f1_thr'),3)} | "
                 f"{_f(k_(m,'dl19','sub','f1_top10'),3)} / {_f(k_(m,'dl20','sub','f1_top10'),3)} | "
                 f"{_f(k_(m,'dl19','sub','count_mae'),2)} / {_f(k_(m,'dl20','sub','count_mae'),2)} | "
                 f"{_f(k_(m,'dl19','zero','abstain_rate'),3)} / {_f(k_(m,'dl20','zero','abstain_rate'),3)} | "
                 f"{_f(k_(m,'dl19','zpos','abstain_rate'),3)} / {_f(k_(m,'dl20','zpos','abstain_rate'),3)} | "
                 f"{_f(k_(m,'seldev','ord','f1_ef1'),3)} | {_f(k_(m,'dev','ord','f1_ef1'),3)} |")
    L += ["", "## Abstention: area under the risk–coverage curve (lower is better; DL fully judged subpools)", "",
          "| Model | utility advantage 19/20 | set probability 19/20 | max passage probability 19/20 |", "|---|---|---|---|"]
    for m in res["models"]:
        L.append(f"| {m} | {_f(k_(m,'dl19','sub','aurc_utility'),3)} / {_f(k_(m,'dl20','sub','aurc_utility'),3)} | "
                 f"{_f(k_(m,'dl19','sub','aurc_set_prob'),3)} / {_f(k_(m,'dl20','sub','aurc_set_prob'),3)} | "
                 f"{_f(k_(m,'dl19','sub','aurc_max_p'),3)} / {_f(k_(m,'dl20','sub','aurc_max_p'),3)} |")
    L += ["", "## Brier decomposition (TREC DL judged pairs, source-calibrated; reliability lower = better calibrated, resolution higher = better separation)", "",
          "| Model | DL19 reliability | DL19 resolution | DL20 reliability | DL20 resolution | uncertainty 19/20 |", "|---|---|---|---|---|---|"]
    for m in res["models"]:
        L.append(f"| {m} | {_f(j(m,'dl19','src','reliability'),5)} | {_f(j(m,'dl19','src','resolution'),5)} | "
                 f"{_f(j(m,'dl20','src','reliability'),5)} | {_f(j(m,'dl20','src','resolution'),5)} | "
                 f"{_f(j(m,'dl19','src','uncertainty'),4)} / {_f(j(m,'dl20','src','uncertainty'),4)} |")
    tr = res.get("truncation", {})
    if tr:
        L += ["", f"## Ranked list truncation bars (best fixed k on calib = {tr['fixed_k']}; oracle k per query)", "",
              "| Split | pools | F1 fixed k | F1 oracle k |", "|---|---|---|---|"]
        for sp, row in tr["splits"].items():
            for kind, r in row.items():
                L.append(f"| {sp} {kind} | {r['queries']} | {_f(r['f1_fixed_k'],3)} | {_f(r['f1_oracle_k'],3)} |")
    L += ["", "## Abstention baselines (raw-score signals; risk from each model's own best non-empty set; DL subpools)", "",
          "| Model | AURC top score 19/20 | AURC margin 19/20 | AURC spread 19/20 | answerable AUROC 19/20 (zero vs matched positive pools): set prob · utility · max p · top score · margin · spread |",
          "|---|---|---|---|---|"]
    for m in res["models"]:
        L.append(f"| {m} | {_f(k_(m,'dl19','sub','aurc_h_top'),3)} / {_f(k_(m,'dl20','sub','aurc_h_top'),3)} | "
                 f"{_f(k_(m,'dl19','sub','aurc_h_margin'),3)} / {_f(k_(m,'dl20','sub','aurc_h_margin'),3)} | "
                 f"{_f(k_(m,'dl19','sub','aurc_h_spread'),3)} / {_f(k_(m,'dl20','sub','aurc_h_spread'),3)} | "
                 + " / ".join(" · ".join(_f(res["models"][m]["splits"].get(sp, {}).get("src", {}).get("answerable", {}).get(g), 3)
                                         for g in ("set_prob", "utility", "max_p", "top", "margin", "spread"))
                              for sp in ("dl19", "dl20")) + " |")
    L += ["", "## Conformal return sets (fit on calib; coverage = share of answerable pools whose set holds a relevant passage)", "",
          "| Model | target | dev coverage / mean size | DL19 coverage / mean size | DL20 coverage / mean size |", "|---|---|---|---|---|"]
    for m, e in res["models"].items():
        for tgt, row in e.get("conformal", {}).items():
            c = lambda sp: (f"{_f(row[sp]['coverage'],3)} / {_f(row[sp]['mean_set_size'],1)}" if sp in row else "—")
            L.append(f"| {m} | {tgt} | {c('dev')} | {c('dl19')} | {c('dl20')} |")
    L += ["", "## Tests: T1, T2 primary (Holm); A1–A15, S1–S2 and F1–F4 secondary (labels-only heads, all seeds seed-averaged per query, DL19+DL20 pooled)", "",
          "| Test | Mean difference (a − b) | 95% CI | p | p (Holm) | queries |", "|---|---|---|---|---|---|"]
    for k, t in res["tests"].items():
        L.append(f"| {k}: {t['a']} vs {t['b']}, {t['metric']} ({t['better_if']} favours a) | {_f(t['mean'],5)} | "
                 f"[{_f(t['ci_low'],5)}, {_f(t['ci_high'],5)}] | {_f(t['p'],4)} | {_f(t.get('p_holm'),4) if 'p_holm' in t else 'secondary'} | {t['n']} |")
    L += ["", "## Training extensions (seed-averaged; Laya teaches decision behaviour (answer or abstain, how many relevant, where to cut) to attn_hurdle and to the decision heads, the other rerankers teach the same behaviour as a second teacher, each vs a matched continuation; RLCD with label rewards)", "",
          "| Stage | seldev Brier (selection) | seldev F1 | DL19 Brier | DL20 Brier | DL19 sub F1 | DL20 sub F1 |",
          "|---|---|---|---|---|---|---|"]
    for st, r in res["extensions"].items():
        L.append(f"| {st} | {_f(r['seldev_brier_sel'],5)} | {_f(r['seldev_f1_sel'],3)} | {_f(r['dl19_brier'])} | "
                 f"{_f(r['dl20_brier'])} | {_f(r['dl19_sub_f1'],3)} | {_f(r['dl20_sub_f1'],3)} |")
    L += ["", "## Training diagnostics (did each head move off its Platt initialisation?)", "",
          "| Arm / stage | runs | trainer | lr | best step (mean) | runs kept at step 0 | skipped non-finite steps | seldev Brier (selected) |",
          "|---|---|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for m, meta in ms.items():
        groups[meta.get("variant", "?") if meta.get("stage") == "labels" else meta.get("stage", "?")].append(meta)
    for g, metas in groups.items():
        bs = [mm.get("best_step") for mm in metas if mm.get("best_step") is not None]
        L.append(f"| {g} | {len(metas)} | {sorted({mm.get('trainer', 1) for mm in metas})} | {sorted({mm.get('lr') for mm in metas})} | "
                 f"{_f(float(np.mean(bs)) if bs else None, 0)} | {sum(b == 0 for b in bs)} | "
                 f"{sum(mm['nonfinite_steps'] for mm in metas if 'nonfinite_steps' in mm) if any('nonfinite_steps' in mm for mm in metas) else '— (not counted)'} | {_f(float(np.mean([mm['seldev_brier'] for mm in metas])), 5)} |")
    return "\n".join(L) + "\n"


def figures(res: dict, per_query: dict, ms: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    best = "labels-attn_hurdle-s13" if "labels-attn_hurdle-s13" in res["models"] else next(iter(ms), None)
    for s in ("dl19", "dl20"):
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
        for name, mode, color in (("raw+platt", "src", "#8a8a8a"), (best, "raw", "#d08c3c"), (best, "src", "#2f6db5")):
            ev = per_query.get((name, s, mode))
            if not ev or not len(ev["judged_p"]):
                continue
            _, table = ece(ev["judged_p"], ev["judged_y"])
            xs, ys, ns = [t[3] for t in table], [t[4] for t in table], [t[2] for t in table]
            ax.plot(xs, ys, marker="o", color=color, label=f"{name} ({mode})")
            for x, y, n in zip(xs, ys, ns):
                ax.annotate(str(n), (x, y), fontsize=6, xytext=(2, -8), textcoords="offset points", color=color)
        ax.set_xlabel("predicted P(grade ≥ 2)"); ax.set_ylabel("observed fraction relevant")
        ax.set_title(f"Reliability, TREC {s.upper()} judged pairs"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / f"reliability_{s}.png", dpi=180); plt.close(fig)
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        for name, color in (("raw+platt", "#8a8a8a"), ("labels-attn_indep-s13", "#d08c3c"), (best, "#2f6db5")):
            ev = per_query.get((name, s, "src"))
            if not ev or "sub" not in ev["pools"]:
                continue
            qs = ev["pools"]["sub"].values()
            conf = np.array([r["conf"] for r in qs]); f1 = np.array([r["f1_best_nonempty"] for r in qs])
            order = np.argsort(-conf, kind="stable")
            cov = np.arange(1, len(f1) + 1) / len(f1)
            ax.plot(cov, np.cumsum(1 - f1[order]) / np.arange(1, len(f1) + 1), color=color, label=name)
        ax.set_xlabel("coverage (fraction of queries answered)"); ax.set_ylabel("risk (1 − mean set F1)")
        ax.set_title(f"Risk–coverage, TREC {s.upper()} judged subpools"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / f"risk_coverage_{s}.png", dpi=180); plt.close(fig)
