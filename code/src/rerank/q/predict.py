"""LayaRanker-Q as a usable model: one query + its candidate passages -> ranking, calibrated probabilities, decisions.

A model folder ("bundle", written by `rerank qbundle`) holds everything inference needs:
    head.pt            the trained head (state dict, variant, input width)
    model.json         the frozen reranker's config (kind, checkpoint, revision, max length), the head's meta and
                       training stats, and the decision window
    calibration.json   fitted on the head's calib export (MS MARCO dev queries no model trained on): the two intercepts
                       (delta_b on every passage logit, delta_a on the set logit), a temperature on each logit when it
                       lowers the seldev Brier (two-parameter recalibration), the probability threshold with the best
                       mean F1, and split-conformal cut-offs for 90% / 95% coverage

`LayaRankerQ.load(folder).predict(query, passages, ids, ranking=None, diversity=0.0)` returns one response per query.
Its first block, `core`, is the compact answer: six outputs in six formats, each trained or calibrated on labelled
queries and carrying its held-out check from decisions_eval.json:
  ranking (ranked list), relevance (probability + interval per passage), answerability (query probability + action),
  cutoff (how many results to show), guaranteed_set (set with 90% coverage), triage (accept / defer / reject).
The rest of the response (below) is the full menu, all derived from the same probabilities.
Every number comes from the same calibrated probabilities, so each part is usable on its own:

  query_level  P(any relevant passage), expected number of relevant passages and its distribution, expected precision
               / recall at 1, 3, 5, 10, P(a relevant passage in the top k) and the smallest k reaching 90% / 95% of it,
               expected reciprocal rank, the expected-F1 curve U(k), uncertainty and ensemble disagreement (bits)
  rankings     the final ranking (the chosen one, diversified when diversity > 0), the frozen reranker's, by calibrated
               probability, the chosen one before diversification, the two rerankers' vote (stacked folders), the
               ranker head's own (ranker heads in vote mode) and a diversified one (lam = diversity, or 0.5)
  diversity    with passage texts: near-duplicate pairs, intra-list similarity and expected distinct relevant passages
               in the top 10 of the final and of the diversified ranking (rerank.q.diversity)
  decisions    26 decision models; each gives its rule, the returned ids in ranking order and the same calibrated
               expectations (E[F1] exact under the model, expected relevant / precision / recall, P(at least one
               relevant), expected distinct relevant passages):
                 utility     expected_f1 (the main decision, k = 0 abstains), expected_f0.5, expected_f2
                 threshold   the calib threshold with the best mean F1
                 cost        Bayes rules for a missed : wrong cost of 1:1, 3:1, 1:3 (with expected cost);
                             cost_sensitive(response, cost_fp, cost_fn, cost_per_item) for any other costs
                 three-way   accept / defer to a person / reject (Chow's rule, deferral cost 0.2)
                 guarantee   conformal sets (P(set holds a relevant passage) >= 90% / 95%), conformal recall control
                             (expected share kept >= 80% / 90%, Angelopoulos et al. 2022), selective answering with the
                             most probable passage at a guaranteed precision (80% / 90%, Learn-then-Test)
                 budget      top 1 / 3 / 5 / 10, smallest k with 90% / 95% of P(any relevant), 90% expected recall,
                             80% expected precision
                 diversity   expected-F1 cut of the diversified ranking; RAG context within 256 / 512 words that
                             maximises the expected number of distinct relevant passages
                 routing     answer with one passage (if it passes the 90%-precision test), return a set, or abstain
  decision     the main decision again (expected F1), with its confidence U(best k > 0) - U(0)
  applications search-engine uses from the CS 6913 lectures, each checked against labels in decisions_eval.md:
                 cascade     reranking depth needed in the first-stage order (90% / 99% of expected relevant), first
                             page P(hit) and expected precision before and after reranking (lectures 1, 6, 9)
                 tiering     fall through to the next index tier when P(relevant in the top 10) < 0.5 (lectures 3, 9)
                 caching     cacheable result page: the cut-off wins expected F1 by >= 0.05 (lecture 3)
                 user_model  cascade user: click probability per rank, P(abandoning the first page), expected results
                             read to find 1 / 2 / 3 relevant, position-switch test pairs, answer shape (lecture 7)
                 snippets    per passage, the 30-word query-dependent snippet (with texts and query; lecture 3)
  passages     per passage: rank in every ranking, raw and adjusted score, P(relevant), independent P(relevant), a
               Venn-Abers interval and point estimate (Vovk & Petej 2014), uncertainty (bits), P(first relevant
               passage is this one), ensemble spread, redundancy, P(novel relevant), the near-duplicate it repeats,
               the three-way label and every decision model that returns it
  summary      what to do next: recommended_action (SERVE_DIRECT_ANSWER / SERVE_LIST / ABSTAIN), overall_confidence
               (P(the served list holds a relevant passage); when abstaining, P(nothing is relevant)), cutoff_index,
               score and probability margins top 1 - top 2, candidates not served, layout hints (direct answer, no
               results, collapse near-duplicates)
  settings     the ranking used ("reranker" or "vote"), the diversity lam, whether texts were given, model version
  trace_id     a hash of model, query, candidates and lam, to join a response with later clicks or citations
Each model folder also scores every decision model on held-out queries (decisions_eval.md / .json: TREC DL fully
judged subpools and zero-relevant pools, MS MARCO dev with the guarantee checks).
A bundle may hold several heads (`--model <variant>:ens`, every seed): their logits are averaged, the deep-ensemble recipe
that stays best calibrated under dataset shift (Ovadia et al. 2019). A head trained on a stack of two rerankers
(rerank.q.stack) gets a folder whose model.json names both; live scoring then runs both rerankers.

Two parameters of predict():
  ranking    "reranker" (the frozen reranker's order; ranker heads: their adjusted order) or, for a stacked folder,
             "vote" (equal-weight vote of its two rerankers, calib-standardised); the default is the one with the
             better seldev MRR@10 (model.json)
  diversity  lam in [0, 1] (needs passage texts): 0 keeps the ranking, 1 greedily maximises the expected number of
             distinct relevant passages; every list decision then uses the diversified ranking
"""

from __future__ import annotations

import json
import math
import shutil
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from rerank.decision import _prefix_pmfs
from rerank.q import decide

CONFORMAL = (0.90, 0.95)
RECALL = (0.90, 0.80)                       # conformal risk control targets: expected recall of the returned set
AT = (1, 3, 5, 10)
VA_BINS, VA_GRID = 1000, 200                # Venn-Abers: calib scores in quantile bins; lookup grid of test scores
HIT = (0.90, 0.95)                          # smallest k holding this share of P(any relevant passage)
SELECTIVE = (0.80, 0.90)                    # answer-with-the-top-passage: guaranteed precision targets
DELTA = 0.05                                # risk level of the selective-answer bound
TAU_GRID = tuple(round(0.05 * i, 2) for i in range(4, 20))   # 0.20 .. 0.95, fixed before seeing data
# Frozen rerankers as trained on Torch (jobs/qcache.sh), so a bundle can be built without --set flags
KNOWN = {
    "ettin-reranker-150m-v1-L512": ("st-crossencoder", "cross-encoder/ettin-reranker-150m-v1", "025501c4e0f9bbeb4c5b198318e0089ff061cc14", 256),
    "ettin-reranker-400m-v1-L512": ("st-crossencoder", "cross-encoder/ettin-reranker-400m-v1", "5dca36282a5d85f368d2544002513a29159b4c9e", 128),
    "ettin-reranker-1b-v1-L512": ("st-crossencoder", "cross-encoder/ettin-reranker-1b-v1", "7d20e9baad17016fdf5549c08f69a2d7ca3e60c3", 64),
    "qwen3-reranker-0.6b-L512": ("qwen-reranker", "Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473", 64),
    "qwen3-reranker-4b-L512": ("qwen-reranker", "Qwen/Qwen3-Reranker-4B", "22e683669bc0f0bd69640a1354a6d0aebcfeede5", 32),
    "qwen3-reranker-8b-L512": ("qwen-reranker", "Qwen/Qwen3-Reranker-8B", "77d193c791ed757ca307ee72715aa132723da912", 16),
    "bge-reranker-v2-m3-L512": ("hf-seqcls", "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", 128),
    "gte-reranker-modernbert-base-L512": ("hf-seqcls", "Alibaba-NLP/gte-reranker-modernbert-base", "f7481e6055501a30fb19d090657df9ec1f79ab2c", 256),
}


def _backbone(cfg, tag: str):
    from dataclasses import replace
    from rerank.config import BackboneConfig
    if cfg.backbone.tag == tag:
        return cfg.backbone
    if tag in KNOWN:
        kind, ck, rev, bs = KNOWN[tag]
        return BackboneConfig(kind=kind, fallback=ck, fallback_revision=rev, max_length=512, batch_size=bs)
    L = tag.rpartition("-L")[2]
    if L.isdigit() and replace(cfg.backbone, max_length=int(L)).tag == tag:   # the configured reranker at another length
        return replace(cfg.backbone, max_length=int(L))
    raise ValueError(f"backbone config is {cfg.backbone.tag}, the head was trained on {tag}: pass the matching --set flags")


# ---------------------------------------------------------------- calibration upgrades (CPU, from calib pools)
def _pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators: the non-decreasing fit of y (in the given order)."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi)); wts.append(float(wi)); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tw = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
            wts[-2] = tw; cnt[-2] += cnt[-1]
            vals.pop(); wts.pop(); cnt.pop()
    return np.repeat(vals, cnt)


def venn_abers(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Inductive Venn-Abers predictor (Vovk & Petej 2014) on calib scores, as a lookup table: for each grid score g,
    p0(g) / p1(g) = the isotonic fit at g after adding (g, 0) / (g, 1). Calib scores are pooled into VA_BINS quantile
    bins (counts and positives kept), so each fit is ~1,000 points."""
    s = np.asarray(scores, float); y = np.asarray(labels, float)
    o = np.argsort(s, kind="stable"); s, y = s[o], y[o]
    edges = np.unique(np.quantile(s, np.linspace(0, 1, VA_BINS + 1)[1:-1]))
    b = np.searchsorted(edges, s, side="right")                  # non-decreasing: s is sorted
    first = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
    n = np.diff(np.r_[first, len(s)]).astype(float)
    k = np.add.reduceat(y, first)
    top = s[np.r_[first[1:], len(s)] - 1]                         # each bin's largest score
    grid = np.unique(np.quantile(s, np.linspace(0, 1, VA_GRID)))
    p0, p1 = [], []
    for g in grid:
        j = int(np.searchsorted(top, g, side="left"))
        for lab, out in ((0.0, p0), (1.0, p1)):
            yy = np.insert(k / n, j, lab); ww = np.insert(n, j, 1.0)
            out.append(float(_pava(yy, ww)[j]))
    return {"grid": grid.tolist(), "p0": p0, "p1": p1, "bins": int(len(n)), "pairs": int(len(s))}


def recall_control(pools: list, targets=RECALL) -> dict:
    """Conformal risk control (Angelopoulos et al. 2022) of the miss rate: the largest lambda with
    n/(n+1) * mean_i FNR_i(lambda) + 1/(n+1) <= 1 - target, FNR_i = share of pool i's relevant passages with p < lambda."""
    pools = [(p, y) for p, y in pools if y.any()]
    n = len(pools)
    v = np.concatenate([p[y] for p, y in pools])
    w = np.concatenate([np.full(int(y.sum()), 1.0 / y.sum()) for p, y in pools])     # each pool's FNR weighs 1/n
    o = np.argsort(v, kind="stable"); v, w = v[o], w[o]
    cands = np.unique(v)
    risk = np.r_[0.0, np.cumsum(w)][np.searchsorted(v, cands, side="left")] / n     # mean FNR keeping p >= c
    out = {}
    for t in targets:
        ok = np.flatnonzero(n / (n + 1) * risk + 1 / (n + 1) <= 1 - t)               # risk rises with c: a prefix
        out[f"{t:.2f}"] = float(cands[ok.max()]) if ok.size else 0.0
    return out


def _binom_sf(h: int, m: int, q: float) -> float:
    """P(Bin(m, q) >= h), exact."""
    if h <= 0:
        return 1.0
    ks = np.arange(h, m + 1)
    lg = np.array([math.lgamma(m + 1) - math.lgamma(k + 1) - math.lgamma(m - k + 1) for k in ks])
    return float(np.exp(lg + ks * math.log(q) + (m - ks) * math.log1p(-q)).sum())


def selective_answer(top_p: np.ndarray, top_rel: np.ndarray, targets=SELECTIVE, delta: float = DELTA) -> dict:
    """Answer with the top passage only when its probability is >= tau. Learn-then-Test (Angelopoulos et al. 2021):
    each tau on a fixed grid is tested with an exact binomial test of "precision of answered queries < target" at
    level delta / |grid| (Bonferroni), and the most permissive rejected tau is kept, so with probability >= 1 - delta
    over the calib draw the answered queries' precision is >= target. 1.01 = never answer."""
    out = {}
    for t in targets:
        tau = 1.01
        for g in TAU_GRID:
            ans = top_p >= g
            m, h = int(ans.sum()), int(top_rel[ans].sum())
            if m and _binom_sf(h, m, t) <= delta / len(TAU_GRID):
                tau = float(g)
                break                                            # grid ascends: first rejection = most answers
        out[f"{t:.2f}"] = tau
    return out


# ---------------------------------------------------------------- bundle
def _pick(root: Path, model: str) -> list[str]:
    """An exact model folder; a variant (labels-<variant>-s*) or an extension stage (<stage>-s*, e.g. distill_dec: the
    decision head taught calibration by Laya) -> its best seed by the key model selection used; '<name>:ens' -> all of
    its seeds (deep ensemble)."""
    from rerank.q.head import DECISION, RANKERS
    from rerank.q.train import TRAINER

    def current(m: Path) -> bool:                                # heads of the fixed trainer only (v1 heads froze at init)
        return (m / "head.pt").exists() and json.loads((m / "meta.json").read_text()).get("trainer") == TRAINER
    if (root / model / "head.pt").exists():
        if not current(root / model):
            raise RuntimeError(f"{root / model} was written by an older trainer; retrain it")
        return [model]
    def seeds(name: str) -> list[Path]:
        return [m for m in sorted(root.glob(f"labels-{name}-s*")) or sorted(root.glob(f"{name}-s*")) if current(m)]
    if model.endswith(":ens"):
        names = [m.name for m in seeds(model[:-4])]
        if len(names) < 2:
            raise FileNotFoundError(f"{root}: fewer than two current seeds of {model[:-4]}")
        return names
    cands = []
    for m in seeds(model):
        meta = json.loads((m / "meta.json").read_text())
        v = meta["variant"]
        key = ((-meta.get("seldev_mrr10", 0), meta["seldev_brier"]) if v in RANKERS else
               (-meta["seldev_f1"], meta["seldev_brier"]) if v in DECISION else (meta["seldev_brier"], -meta["seldev_f1"]))
        cands.append((key, m.name))
    if not cands:
        raise FileNotFoundError(f"{root}: no model folder or variant named {model!r}")
    return [min(cands)[1]]


def _subset(ex: decide.Export, keep) -> decide.Export:
    keep = np.asarray(keep, int)
    rows = np.concatenate([np.arange(ex.offs[i], ex.offs[i + 1]) for i in keep])
    offs = np.cumsum([0] + [int(ex.offs[i + 1] - ex.offs[i]) for i in keep])
    return decide.Export(ex.meta, ex.qid[keep], ex.kind[keep], offs, ex.pid[rows], ex.r[rows], ex.z[rows],
                         ex.grade[rows], ex.set_logit[keep], None if ex.glog is None else ex.glog[rows])


def _first_queries(ex: decide.Export, n: int) -> decide.Export:
    """The pools of the first n distinct queries of an export (few-shot recalibration on a target domain)."""
    keep = set(list(dict.fromkeys(ex.qid.tolist()))[:n])
    return _subset(ex, [i for i, q in enumerate(ex.qid) if q in keep])


def _halves(ex: decide.Export) -> tuple[decide.Export, decide.Export]:
    """Split by query (sorted ids, alternating): one half fits the intercepts and threshold, the other the conformal,
    recall-control, selective-answer and Venn-Abers cut-offs, so their finite-sample guarantees hold as stated."""
    second = set(sorted(set(ex.qid.tolist()))[1::2])
    return (_subset(ex, [i for i, q in enumerate(ex.qid) if q not in second]),
            _subset(ex, [i for i, q in enumerate(ex.qid) if q in second]))


def _stack_ranking_choice(cfg, tag: str, bb: dict) -> dict:
    """seldev MRR@10 of the stack's reranker order and of its two-part vote; the better one is the default ranking."""
    from rerank.data import io
    d = cfg.work / "features" / tag / "seldev"
    if not (d / "meta.json").exists():
        return {"default": "reranker"}
    r = np.load(d / "scores.npy").astype(np.float64)
    zb = np.load(d / "vectors.npy", mmap_mode="r")[:, -1].astype(np.float64)
    vote = (r - bb["a_mean"]) / bb["a_std"] + zb
    mrr = {"reranker": [], "vote": []}
    i = 0
    for q, cands in io.read_candidates(d / "pairs.tsv").items():
        n = len(cands)
        g = np.array([c.grade for c in cands])
        ids = np.array([c.pid for c in cands])
        for mode, sc in (("reranker", r[i:i + n]), ("vote", vote[i:i + n])):
            top = decide.ranking(sc, ids)[:10]
            hit = np.flatnonzero(g[top] >= 1)
            mrr[mode].append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
        i += n
    m = {k: float(np.mean(v)) for k, v in mrr.items()}
    return {"default": max(m, key=lambda k: (m[k], k == "reranker")), "seldev_mrr10": m,
            "note": "vote = calib-standardised score of the first reranker + that of the second (equal weights)"}


def build_bundle(cfg, qdir: Path, model: str, dest: Path, calib_split: str = "calib",
                 calib_queries: int | None = None) -> dict:
    """Write a model folder for one trained head. cfg.backbone must be the reranker the head was trained on.
    calib_split / calib_queries refit the calibration on (the first n labelled queries of) another exported split."""
    from rerank.q import stack
    from rerank.q.train import WINDOW, save_export
    names = _pick(qdir, model)
    tag = qdir.name.split("+")[0]
    pa = stack.parts(cfg, tag)
    ranking = {"default": "reranker"}
    if pa:                                                       # stacked backbone: both rerankers run live
        st = json.loads((cfg.work / "features" / tag / "stack.json").read_text())
        ra = np.load(cfg.work / "features" / pa[0] / "calib" / "scores.npy").astype(np.float64)
        bb = {"stack": tag, "part_tags": list(pa), "parts": [asdict(_backbone(cfg, t)) for t in pa],
              "z_mean": st["z_mean"], "z_std": st["z_std"], "a_mean": float(ra.mean()), "a_std": float(ra.std()) or 1.0}
        ranking = _stack_ranking_choice(cfg, tag, bb)
    else:
        bb = asdict(_backbone(cfg, tag))
    meta = json.loads((qdir / names[0] / "meta.json").read_text())
    hurdle = bool(meta["hurdle"])
    cal = decide.average_exports([decide.Export.load(qdir / m / f"{calib_split}.npz") for m in names])
    if calib_queries:
        cal = _first_queries(cal, calib_queries)
    thr = 2 if calib_split.split("@")[0].split("-")[0] in ("dl19", "dl20") else 1
    fit, held = _halves(cal)
    icp = decide.fit_intercepts(fit, hurdle, threshold=thr)
    sc = decide.fit_intercepts(fit, hurdle, threshold=thr, scale=True)     # shift + temperature, used if it wins on seldev
    temp = {"scale_b": sc["scale_b"], "scale_a": sc["scale_a"], "used": False}
    sel_files = [qdir / m / "seldev.npz" for m in names]
    if all(f.exists() for f in sel_files):
        sel = decide.average_exports([decide.Export.load(f) for f in sel_files])

        def sel_brier(ex, db, da):                               # the heads' selection metric: query-macro Brier
            return float(np.mean([np.mean((decide.pool_probs(ex.z[sl], float(ex.set_logit[i]), hurdle, db, da)["p"]
                                           - (ex.grade[sl] >= 1)) ** 2) for i, sl in ex.pools("ord")]))
        b0 = sel_brier(sel, icp["delta_b"], icp["delta_a"])
        b1 = sel_brier(decide.scale_export(sel, sc["scale_b"], sc["scale_a"]), sc["delta_b"], sc["delta_a"])
        temp.update(seldev_brier_shift_only=b0, seldev_brier_with_temperature=b1, used=bool(b1 < b0))
    if temp["used"]:
        fit, held = (decide.scale_export(e, sc["scale_b"], sc["scale_a"]) for e in (fit, held))
        icp = {"delta_b": sc["delta_b"], "delta_a": sc["delta_a"]}

    def probs(ex):
        P, Y = [], []
        for i, sl in ex.pools("ord"):
            P.append(decide.pool_probs(ex.z[sl], float(ex.set_logit[i]), hurdle, icp["delta_b"], icp["delta_a"])["p"])
            Y.append(ex.grade[sl] >= thr)
        return P, Y
    t = decide.choose_threshold(*probs(fit))
    ph, yh = probs(held)
    s = np.sort([p[y].max() for p, y in zip(ph, yh) if y.any()])
    conf = {}
    for c in CONFORMAL:
        j = int(np.floor((1 - c) * (len(s) + 1))) - 1
        conf[f"{c:.2f}"] = float(s[j]) if j >= 0 else 0.0
    top = [decide.ranking(held.r[sl], held.pid[sl])[0] for _, sl in held.pools("ord")]
    calib = {"delta_b": icp["delta_b"], "delta_a": icp["delta_a"],
             "scale_b": temp["scale_b"] if temp["used"] else 1.0, "scale_a": temp["scale_a"] if temp["used"] else 1.0,
             "temperature": temp, "threshold": t, "conformal_lambda": conf,
             "recall_control_lambda": recall_control(list(zip(ph, yh))),
             "selective_answer_tau": selective_answer(np.array([p[i] for p, i in zip(ph, top)]),
                                                      np.array([y[i] for y, i in zip(yh, top)])),
             "venn_abers": venn_abers(np.concatenate(ph), np.concatenate(yh)),
             "calib_split": calib_split, "calib_queries": calib_queries or "all",
             "fit_pools": int(sum(1 for _ in fit.pools("ord"))), "guarantee_pools": len(ph),
             "guarantee_pools_with_relevant": int(len(s)), "relevance": f"grade >= {thr}",
             "note": f"intercepts and threshold fit on one half of {calib_split}'s queries, the guarantees on the other; "
                     f"they hold for queries exchangeable with {calib_split}, relevance as labelled there (MS MARCO labels "
                     "are sparse, so unlabelled relevant passages count as misses). For another domain refit on its "
                     "labelled queries: rerank qbundle ... --calib-split <split> --calib-queries 50"}
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "heads").mkdir(exist_ok=True)
    for m in names:
        shutil.copy(qdir / m / "head.pt", dest / "heads" / f"{m}.pt")
    save_export(cal, dest / "calib_export.npz")                  # lets anyone refit or audit the calibration offline
    init = json.loads((qdir / "init.json").read_text()) if (qdir / "init.json").exists() else {}
    head = dict(meta, ensemble=names) if len(names) > 1 else meta
    (dest / "model.json").write_text(json.dumps({"backbone": bb, "backbone_tag": tag, "head": head, "heads": names,
                                                 "source": f"{qdir.name}/{model if len(names) > 1 else names[0]}",
                                                 "window": WINDOW, "init": init, "ranking": ranking}, indent=2))
    (dest / "calibration.json").write_text(json.dumps(calib, indent=1))
    try:                                                         # every decision model on held-out queries
        ev = evaluate_decisions(cfg, qdir, names, calib, hurdle, ranking, tag)
        if ev:
            (dest / "decisions_eval.json").write_text(json.dumps(ev, indent=1))
            (dest / "decisions_eval.md").write_text(_decisions_md(ev, f"{qdir.name}/{model}"))
    except Exception as e:                                       # the folder itself is already complete
        print(f"decision evaluation skipped: {e!r}", flush=True)
    return {"bundle": str(dest), "model": f"{qdir.name}/{model}", "heads": names,
            **{k: v for k, v in calib.items() if k not in ("venn_abers", "note")}}


EVAL_DEV = 500                              # dev queries for the guarantee checks (the first ones of the export)


def _ece(p, y, bins: int = 10) -> float:
    """Expected calibration error, equal-width bins."""
    p, y = np.asarray(p), np.asarray(y)
    k = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[k == j].mean() - y[k == j].mean()) * (k == j).mean() for j in range(bins) if (k == j).any()))


def _core_checks(d: dict) -> dict:
    out = {"passages": len(d["p"]), "ece": _ece(d["p"], d["y"]),
           "brier": float(np.mean((np.asarray(d["p"]) - np.asarray(d["y"])) ** 2)),
           "mean_p": float(np.mean(d["p"])), "relevant_rate": float(np.mean(d["y"])),
           "queries": len(d["p_any"]), "mean_p_any": float(np.mean(d["p_any"])),
           "share_with_relevant": float(np.mean(d["any"]))}
    for k_ in ("ndcg10", "mrr10", "relevant_rejected"):
        if d.get(k_):
            out[k_] = float(np.mean(d[k_]))
    return out


def evaluate_decisions(cfg, qdir: Path, names: list, calib: dict, hurdle: bool, ranking: dict, tag: str) -> dict:
    """Every decision model of a folder on held-out queries, scored from its heads' exports with the inference code
    (the folder's default ranking, diversity 0): TREC DL fully judged subpools (relevance = grade >= 2: exact
    precision and recall; zero-relevant pools: how often a model returns nothing) and the first EVAL_DEV dev queries
    (sparse labels, grade >= 1: the queries the guarantees are calibrated for)."""
    from rerank.decision import set_scores
    from rerank.q import diversity as D
    from rerank.q import stack
    acc, fam, apps, core = {}, {}, {}, {}
    for s in ("dl19", "dl20", "dev"):
        files = [qdir / m / f"{s}.npz" for m in names]
        if not all(f.exists() for f in files):
            continue
        ex = decide.scale_export(decide.average_exports([decide.Export.load(f) for f in files]),
                                 calib.get("scale_b", 1.0), calib.get("scale_a", 1.0))
        dl = s.startswith("dl")
        r_all = ex.r
        if ranking.get("default") == "vote":                     # the stack's vote, as the folder ranks by default
            from rerank.q.report import _vote
            v = _vote(cfg, s, stack.parts(cfg, tag), ex)
            r_all = ex.r if v is None else v
        texts = D.pool_texts(cfg, s, ex.pid) if dl else None
        for kind in (("sub", "zero") if dl else ("ord",)):
            group = "dl_zero" if kind == "zero" else ("dl" if dl else "dev")
            pools = list(ex.pools(kind))[: None if dl else EVAL_DEV]
            for i, sl in pools:
                ids = [str(x) for x in ex.pid[sl]]
                rel = {x for x, g in zip(ids, ex.grade[sl]) if g >= (2 if dl else 1)}
                tx = [texts.get(x, "") for x in ids] if texts is not None else None
                S = D.similarity(tx) if tx is not None else None
                rep = report(ex.z[sl], float(ex.set_logit[i]), ex.r[sl], r_all[sl], ids, hurdle, calib, texts=tx, sim=S)
                at = {x: j for j, x in enumerate(ids)}
                for name, e in rep["decisions"].items():
                    fam[name] = e["family"]
                    rec = acc.setdefault(group, {}).setdefault(name, defaultdict(list))
                    ret = e["returned"]
                    sc = set_scores(ret, rel)
                    rec["f1"].append(sc["f1"])
                    rec["expected_f1"].append(e["expected"]["f1"])
                    rec["size"].append(len(ret))
                    rec["empty"].append(float(not ret))
                    if ret:
                        rec["precision"].append(sc["precision"])
                    if rel:
                        rec["recall"].append(len(set(ret) & rel) / len(rel))
                        rec["hit"].append(float(bool(set(ret) & rel)))
                    if S is not None and ret and rel:
                        gains = np.array([1.0 if x in rel else 0.0 for x in ids])
                        rec["distinct_relevant"].append(
                            float(D.dedup_gains(gains, S, np.array([at[x] for x in ret])).sum()))
                    if name == "route":
                        for act in ("single_answer", "return_set", "abstain"):
                            rec[f"share_{act}"].append(float(e["action"] == act))
                cc = core.setdefault(group, defaultdict(list))
                grade = {x: int(g_) for x, g_ in zip(ids, ex.grade[sl])}
                for row in rep["passages"]:
                    cc["p"].append(row["p_relevant"])
                    cc["y"].append(float(row["id"] in rel))
                fin10 = rep["rankings"]["final"][:SERP]
                if dl and kind == "sub":                          # nDCG@10, linear gains, ideal from the judged subpool
                    gains = sorted(grade.values(), reverse=True)[:SERP]
                    idcg = sum(g_ / np.log2(j + 2) for j, g_ in enumerate(gains))
                    if idcg > 0:
                        cc["ndcg10"].append(sum(grade[x] / np.log2(j + 2) for j, x in enumerate(fin10)) / idcg)
                elif not dl:
                    cc["mrr10"].append(next((1.0 / (j + 1) for j, x in enumerate(fin10) if x in rel), 0.0))
                cc["p_any"].append(rep["query_level"]["p_any_relevant"])
                cc["any"].append(float(bool(rel)))
                if rel:
                    rej = {row["id"] for row in rep["passages"] if row["three_way"] == "reject"}
                    cc["relevant_rejected"].append(len(rej & rel) / len(rel))
                ap, fin = rep["applications"], rep["rankings"]["final"]
                g = apps.setdefault(group, defaultdict(list))
                found10 = bool(set(fin[:SERP]) & rel)
                g["p_abandon_predicted"].append(ap["user_model"]["p_abandon_first_page"])
                g["abandon_actual"].append(float(not found10))
                g["fall_through"].append(float(ap["tiering"]["fall_through"]))
                if ap["tiering"]["fall_through"]:
                    g["fall_through_right"].append(float(not found10))   # no relevant result on the first page
                elif rel:
                    g["kept_right"].append(float(found10))
                fk = ap["user_model"]["find_k"]["1"]
                g["read_predicted"].append(fk["expected_results_read"])
                pos = [j + 1 for j, x in enumerate(fin[:SERP]) if x in rel]
                g["read_actual"].append(float(pos[0] if pos else min(SERP, len(ids))))
                d90 = ap["cascade"]["rerank_depth"]["0.90"]
                if rel:
                    g["depth90_coverage"].append(sum(1 for x in ids[:d90] if x in rel) / len(rel))
                g["depth90"].append(float(d90))
                g["candidates"].append(float(len(ids)))
                sc1 = set_scores(rep["decisions"]["expected_f1"]["returned"], rel)["f1"]
                g["f1_cached" if ap["caching"]["cacheable"] else "f1_not_cached"].append(sc1)
                g["cacheable"].append(float(ap["caching"]["cacheable"]))
    out = {g: {n: {"family": fam[n], "queries": len(r["f1"]), **{k: float(np.mean(v)) for k, v in r.items()},
                   **({"answered": len(r["precision"])} if "precision" in r else {}),
                   **({"with_relevant": len(r["hit"])} if "hit" in r else {})}
               for n, r in d.items()} for g, d in acc.items()}
    if core:
        out["core_checks"] = {g: _core_checks(d) for g, d in core.items()}
    if apps:
        out["applications"] = {g: {k_: {"mean": float(np.mean(v)), "queries": len(v)} for k_, v in d.items()}
                               for g, d in apps.items()}
    if out:
        out["protocol"] = {"dl": "TREC DL 2019 + 2020 fully judged subpools, relevance = grade >= 2",
                           "dl_zero": "zero-relevant DL pools: the right answer is to return nothing",
                           "dev": f"first {EVAL_DEV} MS MARCO dev queries, relevance = grade >= 1 (sparse labels)",
                           "ranking": ranking.get("default", "reranker"), "diversity": 0.0}
    return out


def _decisions_md(ev: dict, name: str) -> str:
    f = lambda x, d=3: "—" if x is None else f"{x:.{d}f}"
    dl, z, dv = ev.get("dl", {}), ev.get("dl_zero", {}), ev.get("dev", {})
    L = [f"# Decision models of {name} on held-out queries", "",
         "TREC DL 2019 + 2020 fully judged subpools (relevance = grade ≥ 2: exact precision and recall) and their "
         "zero-relevant pools (the right answer there is to return nothing); the first "
         f"{EVAL_DEV} MS MARCO dev queries (sparse labels; the queries the guarantees are calibrated for). Expected F1 "
         "is the model's own estimate before seeing any label; precision is over non-empty answers. Ranking: "
         f"{ev.get('protocol', {}).get('ranking', 'reranker')}; diversity 0 (the diversified and context decisions use "
         "their own lam and word budgets).", "",
         "| Decision model | family | DL F1 expected | DL F1 | DL precision | DL recall | DL mean size | DL distinct "
         "relevant | DL zero pools: returns nothing | dev hit rate | dev precision | dev mean size |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in (dl or dv):
        a, b, c = dl.get(n, {}), z.get(n, {}), dv.get(n, {})
        fam = (a or c).get("family", "")
        L.append(f"| {n} | {fam} | {f(a.get('expected_f1'))} | {f(a.get('f1'))} | {f(a.get('precision'))} | "
                 f"{f(a.get('recall'))} | {f(a.get('size'), 1)} | {f(a.get('distinct_relevant'), 2)} | "
                 f"{f(b.get('empty'), 2)} | {f(c.get('hit'))} | {f(c.get('precision'))} | {f(c.get('size'), 1)} |")
    ck = ev.get("core_checks", {})
    if ck:
        c, d_, zz = ck.get("dl", {}), ck.get("dev", {}), ck.get("dl_zero", {})
        L += ["", "## The six core outputs on held-out queries", "",
              "| Output (format) | check | DL | dev |", "|---|---|---|---|",
              f"| ranking (ranked list) | nDCG@10 (DL) / MRR@10 (dev) | {f(c.get('ndcg10'))} | {f(d_.get('mrr10'))} |",
              f"| relevance (probability per passage) | ECE | {f(c.get('ece'))} | {f(d_.get('ece'))} |",
              f"| | Brier | {f(c.get('brier'), 4)} | {f(d_.get('brier'), 4)} |",
              f"| | mean p / relevant rate | {f(c.get('mean_p'))} / {f(c.get('relevant_rate'))} | "
              f"{f(d_.get('mean_p'))} / {f(d_.get('relevant_rate'))} |",
              f"| answerability (probability + action) | mean P(any) / share with a relevant passage | "
              f"{f(c.get('mean_p_any'))} / {f(c.get('share_with_relevant'))} | {f(d_.get('mean_p_any'))} / "
              f"{f(d_.get('share_with_relevant'))} |",
              f"| | zero-relevant pools: mean P(any) / abstain rate | {f(zz.get('mean_p_any'))} / "
              f"{f(z.get('route', {}).get('share_abstain'), 2)} | |",
              f"| cutoff (variable-length list) | expected F1 / F1 | {f(dl.get('expected_f1', {}).get('expected_f1'))} / "
              f"{f(dl.get('expected_f1', {}).get('f1'))} | {f(dv.get('expected_f1', {}).get('expected_f1'))} / "
              f"{f(dv.get('expected_f1', {}).get('f1'))} |",
              f"| guaranteed set (90% coverage) | coverage / mean size | {f(dl.get('conformal_0.90', {}).get('hit'))} / "
              f"{f(dl.get('conformal_0.90', {}).get('size'), 1)} | {f(dv.get('conformal_0.90', {}).get('hit'))} / "
              f"{f(dv.get('conformal_0.90', {}).get('size'), 1)} |",
              f"| triage (accept / defer / reject) | precision of accepted / share of relevant rejected | "
              f"{f(dl.get('three_way', {}).get('precision'))} / {f(c.get('relevant_rejected'))} | "
              f"{f(dv.get('three_way', {}).get('precision'))} / {f(d_.get('relevant_rejected'))} |",
              "", "Dev labels are sparse (unlabelled relevant passages count as misses), so dev ECE and precision are "
              "pessimistic; the guarantees are stated for dev-like queries."]
    rows = []
    for n, r in dv.items():
        if n.startswith("conformal_"):
            rows.append((n, "P(the set holds a relevant passage)", n.split("_")[-1], r.get("hit"), r.get("with_relevant")))
        elif n.startswith("recall_controlled_"):
            rows.append((n, "share of relevant passages kept", n.split("_")[-1], r.get("recall"), r.get("with_relevant")))
        elif n.startswith("selective_top1_"):
            rows.append((n, f"precision of answered queries (answered {f(1 - r.get('empty', 1.0), 2)})",
                         n.split("_")[-1], r.get("precision"), r.get("answered", 0)))
    if rows:
        L += ["", "## Guarantees on dev (calibrated on calib; dev queries are exchangeable with calib)", "",
              "| Decision model | guarantee | target | realized | queries (with a relevant passage / answered) |",
              "|---|---|---|---|---|"]
        L += [f"| {n} | {g} | ≥ {t} | {f(v)} | {q} |" for n, g, t, v, q in rows]
    r = dl.get("route", {})
    if r:
        L += ["", f"Routing on DL: single answer {f(r.get('share_single_answer'), 2)}, return a set "
                  f"{f(r.get('share_return_set'), 2)}, abstain {f(r.get('share_abstain'), 2)}; on zero-relevant pools "
                  f"it abstains {f(z.get('route', {}).get('share_abstain'), 2)} of the time."]
    ap = ev.get("applications", {})
    if ap:
        m = lambda g, k_, d=3: f(ap.get(g, {}).get(k_, {}).get("mean"), d)
        q = lambda g, k_: ap.get(g, {}).get(k_, {}).get("queries", 0)
        L += ["", "## Application outputs against the labels (first page = top 10 of the final ranking)", "",
              "| Output | predicted | realized |", "|---|---|---|"]
        for g, lab in (("dl", "DL"), ("dl_zero", "DL zero-relevant"), ("dev", "dev")):
            if g not in ap:
                continue
            L.append(f"| {lab}: first page has no relevant result (abandonment) | {m(g, 'p_abandon_predicted')} | "
                     f"{m(g, 'abandon_actual')} |")
            L.append(f"| {lab}: results read until the first relevant (cascade user) | {m(g, 'read_predicted', 2)} | "
                     f"{m(g, 'read_actual', 2)} |")
            L.append(f"| {lab}: fall through to the next tier — rate / right when flagged ({q(g, 'fall_through_right')}) "
                     f"/ first page has a relevant result when kept | {m(g, 'fall_through', 2)} | "
                     f"{m(g, 'fall_through_right', 2)} / {m(g, 'kept_right', 2)} |")
            L.append(f"| {lab}: rerank depth for 90% of expected relevant (mean of {m(g, 'candidates', 0)} "
                     f"candidates) — relevant passages covered | {m(g, 'depth90', 1)} | {m(g, 'depth90_coverage')} |")
            L.append(f"| {lab}: cacheable pages — F1 when cached / not cached | {m(g, 'cacheable', 2)} | "
                     f"{m(g, 'f1_cached')} / {m(g, 'f1_not_cached')} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- inference
class LayaRankerQ:
    def __init__(self, folder: Path, device: str | torch.device = "cpu", encoder=None) -> None:
        from rerank.config import BackboneConfig
        from rerank.q.head import QHead
        folder = Path(folder)
        self.info = json.loads((folder / "model.json").read_text())
        self.calib = json.loads((folder / "calibration.json").read_text())
        ev = folder / "decisions_eval.json"
        self.evidence = json.loads(ev.read_text()) if ev.exists() else None
        self.device = torch.device(device)
        files = sorted((folder / "heads").glob("*.pt")) or [folder / "head.pt"]
        self.heads = []
        for f in files:
            ck = torch.load(f, map_location="cpu")
            h = QHead(ck["in_dim"], ck["variant"])
            h.load_state_dict(ck["state_dict"])
            self.heads.append(h.eval().to(self.device))
        self.head = self.heads[0]
        self.hurdle = bool(self.info["head"]["hurdle"])
        self.ranker = self.head.rank_out is not None
        h = self.info["head"]
        self.graded = bool(h.get("grade_targets"))     # teachers teach decision behaviour, not grades: no grade output
        b = self.info["backbone"]
        self.stack = b if "stack" in b else None
        self.bbs = [BackboneConfig(**x) for x in b["parts"]] if self.stack else [BackboneConfig(**b)]
        self.bb = self.bbs[0]
        self.batch_size = min(x.batch_size for x in self.bbs)
        self.ranking = self.info.get("ranking", {}).get("default", "reranker")
        self._encoder = encoder

    @classmethod
    def load(cls, folder, device="cpu", encoder=None) -> "LayaRankerQ":
        return cls(folder, device, encoder)

    @property
    def encoder(self):
        if self._encoder is None:
            from rerank.models.backbone import pick_dtype
            from rerank.models.frozen import load_frozen
            encs = [load_frozen(bb, self.device, pick_dtype(bb.dtype, self.device)) for bb in self.bbs]
            if self.stack:
                from rerank.q.stack import StackedFrozen
                self._encoder = StackedFrozen(*encs, self.stack["z_mean"], self.stack["z_std"])
            else:
                self._encoder = encs[0]
        return self._encoder

    def score(self, query: str, passages: list[str], batch_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Frozen reranker(s): h_i (float16-rounded, as cached for training) and raw scores r_i."""
        bs = batch_size or self.batch_size
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))   # length order, as the cache was built
        H = np.zeros((len(passages), self.encoder.hidden_size), np.float16)
        R = np.zeros(len(passages), np.float32)
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            h, r = self.encoder.score_pairs([query] * len(idx), [passages[i] for i in idx])
            H[idx] = h.numpy().astype(np.float16)
            R[idx] = r.numpy()
        return H, R

    def predict(self, query: str, passages: list[str], ids: list[str] | None = None, features=None,
                ranking: str | None = None, diversity: float = 0.0) -> dict:
        """passages may be given with features (cached scoring) to get the diversity outputs."""
        ids = [str(i) for i in (ids if ids is not None else range(len(passages)))]
        H, R = features if features is not None else self.score(query, passages)
        return self.decide(H, R, ids, query=query, ranking=ranking, diversity=diversity,
                           texts=list(passages) if len(passages) == len(ids) else None)

    def decide(self, H: np.ndarray, R: np.ndarray, ids: list[str], query: str | None = None, ranking: str | None = None,
               diversity: float = 0.0, texts: list[str] | None = None) -> dict:
        """Head + calibration + every decision, from reranker features of one pool."""
        from rerank.q import train as T
        from rerank.q.store import Cache, Pool
        c = object.__new__(Cache)                       # in-memory cache: the exact export path (window included)
        c.vec, c.r = np.asarray(H, np.float16), np.asarray(R, np.float32)
        c.tvec, c.tr = torch.from_numpy(c.vec), torch.from_numpy(c.r)
        c.grades, c.pids = np.full(len(ids), -1), list(ids)
        c.dim = c.vec.shape[1]
        pool = [Pool("q", "ord", np.arange(len(ids)))]
        outs = [T.head_outputs(h, c, pool, self.device) for h in self.heads]       # several heads: deep ensemble
        sb, sa = self.calib.get("scale_b", 1.0), self.calib.get("scale_a", 1.0)    # fitted temperature (1.0: none)
        z = np.mean([o["z"][0] for o in outs], 0) * sb
        sl = float(np.mean([o["set_logit"][0] for o in outs])) * sa
        members = [decide.pool_probs(np.asarray(o["z"][0]) * sb, float(o["set_logit"][0]) * sa, self.hurdle,
                                     self.calib["delta_b"], self.calib["delta_a"])["p"] for o in outs] if len(outs) > 1 else None
        head_r = np.mean([o["r_eff"][0] for o in outs], 0) if outs[0].get("r_eff") else None   # ranker heads
        glog = np.mean([o["glog"][0] for o in outs], 0) if all(o.get("glog") for o in outs) else None
        mode = ranking or self.ranking
        vote = None
        if self.stack:                                       # equal-weight vote of the two stacked rerankers
            vote = (c.r.astype(np.float64) - self.stack["a_mean"]) / self.stack["a_std"] + c.vec[:, -1].astype(np.float64)
        others = {}
        if mode == "vote":
            if vote is None:
                raise ValueError("ranking='vote' needs a stacked model folder (two rerankers)")
            r_eff = vote
            if head_r is not None:
                others["head"] = head_r
        elif mode == "reranker":
            r_eff = head_r if head_r is not None else c.r
            if vote is not None:
                others["vote"] = vote
        else:
            raise ValueError(f"ranking must be 'reranker' or 'vote', not {mode!r}")
        if diversity and texts is None:
            raise ValueError("diversity needs the passage texts (predict(query, passages, ids, ...))")
        rep = report(z, sl, c.r, r_eff, np.array(ids), self.hurdle, self.calib, glog if self.graded else None,
                     model=self.info["source"], query=query, members=members, texts=texts, diversity=diversity,
                     orders=others)
        rep = {**{k_: rep[k_] for k_ in ("query", "model", "candidates", "trace_id")},
               "core": core(rep, self.evidence), **rep}
        rep["settings"] = {"ranking": mode, "diversity": float(diversity), "texts": texts is not None,
                           "model_version": {"heads": self.info.get("heads", []), "backbone": self.info.get("backbone_tag"),
                                             "calibration": self.calib.get("calib_split", "calib"),
                                             "temperature": bool(self.calib.get("temperature", {}).get("used"))}}
        return rep


# ---------------------------------------------------------------- the response
FBETA = (0.5, 2.0)                  # precision-leaning and recall-leaning expected-F cuts next to F1
COSTS = ((1, 1), (3, 1), (1, 3))    # Bayes rules: (cost of a missed relevant passage, cost of a wrong one returned)
DEFER = 0.2                         # three-way decision: cost of deferring a passage to a person (an error costs 1)
CONTEXT_WORDS = (256, 512)          # context budgets for retrieval-augmented generation (words)
MIN_GAIN = 0.01                     # a context passage must add >= this many expected distinct relevant passages
LAM_DEFAULT = 0.5                   # lam of the diversified decision when the request leaves diversity at 0
SHOWN = 20                          # ids listed per ranking (every passage carries its position in each ranking)
# application outputs (CS 6913 lectures: cascades and tiering L1/L6/L9, result caching and snippets L3, user and click
# models L7)
SERP = 10                           # results on the first result page
CASCADE_MASS = (0.90, 0.99)         # share of the expected relevant passages the reranking depth must cover
FALL_THROUGH = 0.5                  # fall through to the next tier when P(a relevant passage in the top 10) < this
CACHE_MARGIN = 0.05                 # cache the page when the chosen cut-off wins expected F1 by >= this
SWITCH_GAP = 0.05                   # adjacent results closer than this in P(relevant): position-switch test pair
FIND_K = (1, 2, 3)                  # user wants k relevant results (search length)
SNIPPET_WORDS = 30                  # query-dependent snippet window (words)


def _entropy_bits(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def _pb(p) -> np.ndarray:
    """pmf of the number of relevant passages among independent Bernoulli(p_i) (Poisson binomial)."""
    out = np.ones(1)
    for x in np.asarray(p, dtype=np.float64):
        out = np.append(out * (1 - x), 0.0) + np.insert(out * x, 0, 0.0)
    return out


def _expected_f(b, sel, a: float, u: float, beta: float = 1.0) -> float:
    """E[F_beta] of returning the passages `sel`, hurdle model (P(any relevant) = a; given any, independent b_i
    conditioned on at least one); an empty answer scores 1 exactly when nothing is relevant."""
    k = len(sel)
    if k == 0:
        return float(1.0 - a)
    m = np.zeros(len(b), dtype=bool)
    m[list(sel)] = True
    t, r = _pb(b[m]), _pb(b[~m])
    T, R, bb = np.arange(len(t))[:, None], np.arange(len(r))[None, :], beta * beta
    return float(a / max(u, 1e-300) * (np.outer(t, r) * ((1 + bb) * T / (bb * (T + R) + k))).sum())


def _f_curve(order_b, a: float, u: float, beta: float, cap: int = decide.CAP) -> np.ndarray:
    """U_beta(k) = E[F_beta(top k)], k = 0..min(cap, n), along a ranking (beta = 1 is decide.utilities)."""
    n = len(order_b)
    pre, suf = _prefix_pmfs(order_b), _prefix_pmfs(order_b[::-1])
    out = np.zeros(min(cap, n) + 1)
    out[0] = 1.0 - a
    bb = beta * beta
    for k in range(1, len(out)):
        t, r = pre[k], suf[n - k]
        T, R = np.arange(len(t))[:, None], np.arange(len(r))[None, :]
        out[k] = a / max(u, 1e-300) * float((np.outer(t, r) * ((1 + bb) * T / (bb * (T + R) + k))).sum())
    return out


def _context(p, S, words, budget: int, order) -> list:
    """Context for retrieval-augmented generation: repeatedly add the passage with the largest gain in expected
    distinct relevant passages per word that still fits, while the gain is >= MIN_GAIN; returned in ranking order."""
    cover, taken, left = np.ones(len(p)), np.zeros(len(p), dtype=bool), float(budget)
    while True:
        g = p * cover
        ok = ~taken & (words <= left) & (g >= MIN_GAIN)
        if not ok.any():
            break
        v = np.where(ok, g / words, -1.0)[order]
        j = int(order[int(np.argmax(v))])                          # ties: the higher-ranked passage
        taken[j], left = True, left - words[j]
        cover *= 1.0 - p[j] * S[:, j]
    return [int(i) for i in order if taken[i]]


def _snippet(text: str, qterms: dict, width: int = SNIPPET_WORDS) -> str:
    """Query-dependent snippet (lecture 3): the window of `width` words, starting 3 words before a query term, holding
    the most query-term weight (idf of each distinct term counted once; ties: the earliest), ellipses where cut."""
    words = (text or "").split()
    if len(words) <= width:
        return " ".join(words)
    from rerank.q.diversity import TOKEN
    toks = [set(TOKEN.findall(w.lower())) for w in words]
    hits = [j for j, t in enumerate(toks) if t & qterms.keys()]
    best, at = -1.0, 0
    for i in sorted({min(max(0, j - 3), len(words) - width) for j in hits}) or [0]:   # start just before a match
        seen = set().union(*toks[i:i + width])
        sc = sum(wt for t, wt in qterms.items() if t in seen)
        if sc > best + 1e-12:
            best, at = sc, i
    return ("… " if at else "") + " ".join(words[at:at + width]) + (" …" if at + width < len(words) else "")


def _applications(p, b, a, u, order, U, k, hit, first, query=None, texts=None) -> tuple[dict, dict]:
    """Search-engine application outputs from the same calibrated probabilities (CS 6913 lectures 1, 3, 6, 7, 9), and
    per-passage snippets. Returns (block, snippet by passage index)."""
    n = len(p)
    s = a / max(u, 1e-300)                                       # hurdle: P(event within C >= 1) = a/u * P_b(event)
    top = min(SERP, n)

    def p_hit(sel):
        return float(s * (1.0 - np.prod(1.0 - b[np.asarray(sel, dtype=int)]))) if len(sel) else 0.0

    ec = float(p.sum())
    cum_in = np.cumsum(p)                                        # along the input (first-stage) order
    depth = {f"{c:.2f}": (int(np.searchsorted(cum_in, c * ec - 1e-12) + 1) if ec > 0 else 0) for c in CASCADE_MASS}
    inp = np.arange(n)
    cascade = {"rule": "how deep the reranker had to go in the first-stage order to cover this share of the expected "
                       "relevant passages (a cascade can stop there)",
               "rerank_depth": depth,
               "p_hit_top10": {"first_stage": p_hit(inp[:top]), "reranked": p_hit(order[:top])},
               "expected_precision_at_10": {"first_stage": float(p[inp[:top]].mean()),
                                            "reranked": float(p[order[:top]].mean())}}
    h10 = float(hit[top - 1])
    tier = {"fall_through": h10 < FALL_THROUGH, "p_hit_top10": h10,
            "rule": f"send the query to the next index tier (or retrieve more candidates) when P(a relevant passage in "
                    f"the top {SERP}) < {FALL_THROUGH:g}"}
    others = np.delete(U, k)
    margin = float(U[k] - others.max()) if len(others) else float(U[k])
    cache = {"cacheable": margin >= CACHE_MARGIN, "decision_margin": margin,
             "rule": f"cache the result page when its cut-off beats every other cut-off by >= {CACHE_MARGIN:g} expected "
                     f"F1 (a small change in the scores would not change the page)"}
    # cascade user model: the user reads the first page top-down and stops once k relevant results are found
    bo = b[order[:top]]
    dist = np.zeros(max(FIND_K) + 1)
    dist[0] = 1.0                                                # P_b(c relevant among the results read so far)
    exam = {}
    found = {kk: np.zeros(top) for kk in FIND_K}
    for i in range(top):
        for kk in FIND_K:
            found[kk][i] = s * bo[i] * dist[kk - 1]              # the kk-th relevant result is at rank i + 1
        nd = dist * (1 - bo[i])
        nd[1:] += dist[:-1] * bo[i]
        dist = nd
    for kk in FIND_K:
        f_ = found[kk]
        exam[str(kk)] = {"expected_results_read": float(np.dot(np.arange(1, top + 1), f_) + top * (1 - f_.sum())),
                         "p_found_on_first_page": float(f_.sum())}
    p_ord = p[order[:top]]
    pairs = [[int(i + 1), int(i + 2)] for i in range(top - 1) if abs(p_ord[i] - p_ord[i + 1]) < SWITCH_GAP]
    shape = "none" if a < 0.5 else ("single" if first[0] >= 0.5 and ec < 1.5 else "multiple")
    user = {"model": "cascade: the user reads the first page top-down and stops at the k-th relevant result",
            "p_click_at": [float(x) for x in first[:top]],
            "p_abandon_first_page": 1.0 - h10,
            "find_k": exam,
            "position_test_pairs": pairs,
            "position_test_rule": f"adjacent results whose P(relevant) differs by < {SWITCH_GAP:g}: candidates for a "
                                  f"bucket test that switches them (position bias, lecture 7)",
            "answer_shape": shape,
            "answer_shape_rule": "single: one result is likely the answer (as for navigational queries); multiple: "
                                 "several relevant results expected; none: likely no relevant result. From the "
                                 "probabilities, not a query-intent classifier"}
    block = {"cascade": cascade, "tiering": tier, "caching": cache, "user_model": user}
    snip = {}
    if texts is not None and query:
        from rerank.q.diversity import TOKEN
        docs = [set(TOKEN.findall((t or "").lower())) for t in texts]
        qt = set(TOKEN.findall(query.lower()))
        qterms = {t: float(np.log((n + 1) / (1 + sum(t in d for d in docs))) + 1.0) for t in qt}
        snip = {i: _snippet(texts[i], qterms) for i in range(n)}
        block["snippets"] = {"rule": f"the {SNIPPET_WORDS}-word window with the most query-term weight (idf in the "
                                     f"pool), per passage"}
    return block, snip


def report(z, set_logit, r, r_eff, ids, hurdle: bool, calib: dict, glog=None, model: str = "", query=None,
           members=None, texts=None, diversity: float = 0.0, orders: dict | None = None, sim=None) -> dict:
    """One query's response (module doc): probabilities, every ranking, diversity and every decision model.
    r: the frozen reranker's scores; r_eff: the chosen ranking's scores (ranker heads: the head's adjusted scores);
    orders: other rankings' scores by name (e.g. the vote); texts (or a precomputed similarity `sim`): diversity."""
    ids = np.array([str(x) for x in ids])
    pr = decide.pool_probs(z, set_logit, hurdle, calib["delta_b"], calib["delta_a"])
    p, b, a, u = pr["p"], pr["b"], pr["a"], pr["u"]
    n = len(ids)
    D = None
    S = sim
    if texts is not None or sim is not None:
        from rerank.q import diversity as D
        S = D.similarity(texts) if sim is None else sim
    lam = float(diversity)
    if lam > 0 and S is None:
        raise ValueError("diversity needs the passage texts")
    base = decide.ranking(r_eff, ids)                               # the chosen ranking
    order = D.diversify(p, S, base, lam) if lam > 0 else base       # the final ranking: every list decision uses it
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n)
    U = decide.utilities(b[order], a, u)
    k = int(np.argmax(U))
    ps = p[order]
    # count distribution: P(C=0) = 1 - a; P(C=c) = a * PB_b(c) / u for c >= 1 (exact for both arms; a = u when independent)
    pmf_b = _prefix_pmfs(b[order])[n]
    cmax = min(n, 10)
    count = [1.0 - a] + [float(a * pmf_b[c] / max(u, 1e-300)) for c in range(1, cmax + 1)]
    count.append(max(0.0, 1.0 - sum(count)))                      # P(C > cmax)
    ec = float(p.sum())
    # first relevant at rank i (hurdle exact): a/u * b_i * prod_{j<i} (1 - b_j)
    surv = np.concatenate([[1.0], np.cumprod(1 - b[order])[:-1]])
    first = (a / max(u, 1e-300)) * b[order] * surv
    err = float(np.sum(first / np.arange(1, n + 1)))
    hit = np.cumsum(first)                                         # P(a relevant passage in the top k); hit[n-1] = a
    hit_at = {kk: float(hit[kk - 1]) for kk in AT if kk <= n}
    k_hit = {f"{c:.2f}": (int(np.searchsorted(hit, c * a - 1e-12) + 1) if a > 0 else 0) for c in HIT}
    first_of = {int(i): float(f) for i, f in zip(order, first)}
    if members is not None:                                        # deep-ensemble spread (model uncertainty)
        M = np.clip(np.asarray(members, dtype=np.float64), 1e-12, 1 - 1e-12)
        sd = M.std(0)
        mi = _entropy_bits(M.mean(0)) - np.mean([_entropy_bits(m) for m in M], 0)   # mutual information (BALD), bits
    prec = {kk: float(ps[:kk].sum() / kk) for kk in AT if kk <= n}
    rec = {kk: float(ps[:kk].sum() / ec) if ec > 0 else 0.0 for kk in AT if kk <= n}
    cum = np.cumsum(ps)
    k_rec = int(np.searchsorted(cum, 0.9 * ec) + 1) if ec > 0 else 0
    good = [kk for kk in range(1, n + 1) if cum[kk - 1] / kk >= 0.8]
    k_prec = max(good) if good else 0
    va = calib.get("venn_abers")
    if va:
        g = np.asarray(va["grid"])
        p0, p1 = np.interp(p, g, va["p0"]), np.interp(p, g, va["p1"])
        pva = p1 / (1 - p0 + p1)

    # ---- rankings: the final one, the chosen one before diversification, the reranker's, by probability, others
    named = {"final": order, "input": np.arange(n), "reranker": decide.ranking(r, ids),
             "probability": decide.ranking(p, ids)}                 # input: the order the candidates came in
    if lam > 0:
        named["chosen"] = base
    for nm, v in (orders or {}).items():
        named[nm] = decide.ranking(np.asarray(v, dtype=np.float64), ids)
    lam_d = dord = None
    if S is not None:
        lam_d = lam if lam > 0 else LAM_DEFAULT
        dord = order if lam > 0 else D.diversify(p, S, base, lam_d)
        named["diversified"] = dord
    rk = {}
    for nm, o in named.items():
        rk[nm] = np.empty(n, dtype=int)
        rk[nm][o] = np.arange(1, n + 1)

    # ---- decision models: each returns a list in ranking order, with the same calibrated expectations
    tot = float(p.sum())
    dec = {}

    def put(name, family, rule, sel, **extra):
        sel = [int(i) for i in sel]
        m = len(sel)
        e = {"family": family, "rule": rule, "k": m, "returned": [str(ids[i]) for i in sel]}
        ex_ = {"f1": _expected_f(b, sel, a, u), "relevant": float(p[sel].sum()) if m else 0.0,
               "precision": float(p[sel].mean()) if m else None,
               "recall": float(p[sel].sum() / tot) if m and tot > 0 else 0.0,
               "p_hit": float(a / max(u, 1e-300) * (1.0 - np.prod(1.0 - b[sel]))) if m else 0.0}
        if S is not None:
            ex_["distinct_relevant"] = float(D.novelty(p, S, np.array(sel, dtype=int))[1].sum()) if m else 0.0
        e["expected"] = ex_
        e.update(extra)
        dec[name] = e

    confidence = float(U[1:].max() - U[0]) if len(U) > 1 else float(-U[0])
    put("expected_f1", "utility", "the top k of the final ranking with the highest expected F1; k = 0 abstains",
        order[:k], abstain=k == 0, confidence=confidence)
    for beta in FBETA:
        kb = int(np.argmax(_f_curve(b[order], a, u, beta)))
        put(f"expected_f{beta:g}", "utility", f"the top k with the highest expected F{beta:g} "
            f"({'precision' if beta < 1 else 'recall'} weighs more); k = 0 abstains", order[:kb], abstain=kb == 0)
    t = calib["threshold"]
    put("threshold", "threshold", f"P(relevant) >= {t:.3f}, the threshold with the best mean F1 on calib (at most "
        f"{decide.CAP})", [i for i in order if p[i] >= t][:decide.CAP])
    for cfn, cfp in COSTS:
        tc = cfp / (cfp + cfn)
        sel = [i for i in order if p[i] >= tc]
        rest = np.ones(n, dtype=bool)
        rest[sel] = False
        put(f"bayes_cost_{cfn}:{cfp}", "cost", f"return a passage iff P(relevant) >= {tc:.2f}: a missed relevant "
            f"passage costs {cfn}, a wrong one {cfp} (Bayes rule)", sel,
            expected_cost=float((1 - p[sel]).sum() * cfp + p[rest].sum() * cfn))
    acc = [i for i in order if p[i] >= 1 - DEFER]
    dfr = [i for i in order if DEFER < p[i] < 1 - DEFER]
    rej = p <= DEFER
    put("three_way", "three-way", f"accept if P(relevant) >= {1 - DEFER:g}, reject if <= {DEFER:g}, otherwise defer "
        f"to a person (deferring costs {DEFER:g} of an error; Chow's rule)", acc,
        deferred=[str(ids[i]) for i in dfr], rejected=int(rej.sum()),
        expected_cost=float((1 - p[acc]).sum() + p[rej].sum() + DEFER * len(dfr)))
    split = calib.get("calib_split", "calib")
    for c, lc in calib["conformal_lambda"].items():
        put(f"conformal_{c}", "guarantee", f"P(relevant) >= {lc:.4f}", [i for i in order if p[i] >= lc],
            guarantee=f"P(the set holds a relevant passage) >= {c} for queries like {split}")
    for c, lc in calib.get("recall_control_lambda", {}).items():
        put(f"recall_controlled_{c}", "guarantee", f"P(relevant) >= {lc:.4f}", [i for i in order if p[i] >= lc],
            guarantee=f"expected share of relevant passages kept >= {c} for queries like {split}")
    top = int(order[int(np.argmax(p[order]))])                     # the most probable passage (ties: ranked higher)
    for c, tau in calib.get("selective_answer_tau", {}).items():
        ans = bool(p[top] >= tau)
        put(f"selective_top1_{c}", "guarantee", f"answer with the most probable passage iff its P(relevant) >= {tau:g}",
            [top] if ans else [], answer=ans,
            guarantee=f"precision of answered queries >= {c} with probability >= {1 - DELTA:.2f}, queries like {split}")
    for kk in AT:
        if kk <= n:
            put(f"top_{kk}", "budget", f"the first {kk} of the final ranking", order[:kk])
    for c, kk in k_hit.items():
        put(f"hit_{c}", "budget", f"the smallest k with P(a relevant passage in the top k) >= {c} x P(any relevant)",
            order[:kk])
    put("recall_90", "budget", "the smallest k whose expected recall reaches 90%", order[:k_rec])
    put("precision_80", "budget", "the largest k keeping 80% expected precision", order[:k_prec])
    if S is not None:
        kd = int(np.argmax(decide.utilities(b[dord], a, u)))
        put("diversified", "diversity", f"the top k with the highest expected F1 along the ranking diversified with "
            f"lam = {lam_d:g}", dord[:kd], **{"lambda": lam_d})
        words = np.array([max(1, len(D.TOKEN.findall((x or "").lower()))) for x in texts], dtype=float) \
            if texts is not None else None
        for W in CONTEXT_WORDS if words is not None else ():
            sel = _context(p, S, words, W, order)
            put(f"context_{W}_words", "diversity", f"the most expected distinct relevant passages within {W} words "
                f"(greedy gain per word while the gain is >= {MIN_GAIN:g})", sel,
                words=int(words[sel].sum()) if sel else 0)
    s90 = dec.get("selective_top1_0.90")
    if s90 is not None and s90["answer"]:
        act, why, sel = "single_answer", "the most probable passage passes the 90%-precision test", [top]
    elif k > 0:
        act, why, sel = "return_set", f"returning {k} passages has the highest expected F1", order[:k]
    else:
        act, why, sel = "abstain", "returning nothing has the highest expected F1", []
    put("route", "routing", "answer with one passage if it passes the 90%-precision test, else return the "
        "expected-F1 set, else abstain", sel, action=act, why=why)

    div = None
    red_of = pn_of = dup_of = {}
    if S is not None:
        red, pn = D.novelty(p, S, order)
        red_of = {int(i): float(x) for i, x in zip(order, red)}
        pn_of = {int(i): float(x) for i, x in zip(order, pn)}
        dup_of = {}
        for j, i in enumerate(order):
            above = order[:j][S[i, order[:j]] > D.DUP]
            dup_of[int(i)] = str(ids[above[0]]) if len(above) else None
        div = {"lambda": lam, "near_duplicate_threshold": D.DUP, "top10": D.list_stats(p, S, order),
               "diversified": {"lambda": lam_d, "top10": D.list_stats(p, S, dord)}}
        if lam > 0:
            div["chosen_top10"] = D.list_stats(p, S, base)
    cluster = {}
    if S is not None:                                              # near-duplicate groups (TF-IDF cosine > DUP), named
        for i in order:                                            # after their highest-ranked member
            i = int(i)
            if i not in cluster:
                grp, todo = {i}, [i]
                while todo:
                    j = todo.pop()
                    for m in np.flatnonzero(S[j] > D.DUP):
                        if int(m) not in grp and int(m) not in cluster:
                            grp.add(int(m)); todo.append(int(m))
                for m in grp:
                    cluster[m] = str(ids[i])
    act = dec["route"]["action"]
    ret = [int(np.flatnonzero(ids == x)[0]) for x in dec["expected_f1"]["returned"]]
    dup_ret = sum(1 for j, i in enumerate(ret) if any(cluster.get(i) == cluster.get(m) for m in ret[:j])) if cluster else None
    summary = {
        "recommended_action": {"single_answer": "SERVE_DIRECT_ANSWER", "return_set": "SERVE_LIST",
                               "abstain": "ABSTAIN"}[act],
        "action_note": {"single_answer": "one passage passes the 90%-precision test",
                        "return_set": "serve the expected-F1 list",
                        "abstain": "no passage in this pool is likely relevant: show no result, or retrieve again "
                                   "(more candidates, a rewritten query)"}[act],
        "overall_confidence": float(dec["expected_f1"]["expected"]["p_hit"]) if k else float(1 - a),
        "overall_confidence_meaning": "P(the served list holds a relevant passage)" if k else
                                      "P(no passage in the pool is relevant), i.e. that abstaining is right",
        "cutoff_index": k,
        "score_margin_top1_top2": float(r_eff[order[0]] - r_eff[order[1]]) if n > 1 else None,
        "p_margin_top1_top2": float(p[order[0]] - p[order[1]]) if n > 1 else None,
        "candidates_not_served": {"below_cutoff": n - k,
                                  **({"near_duplicates_among_served": dup_ret} if dup_ret is not None else {})},
        "layout_hints": [h for h, on in (("direct_answer", act == "single_answer"), ("no_results", act == "abstain"),
                                         ("collapse_near_duplicates", bool(dup_ret))) if on],
    }
    apps, snip = _applications(p, b, a, u, order, U, k, hit, first, query=query, texts=texts)
    by = {}
    for nm, e in dec.items():
        for x in e["returned"]:
            by.setdefault(x, []).append(nm)
    main = set(dec["expected_f1"]["returned"])
    ent = _entropy_bits(p)
    rows = []
    for i in order:
        i = int(i)
        row = {"id": str(ids[i]), "rank": int(rk["final"][i]), "ranks": {nm: int(v[i]) for nm, v in rk.items()},
               "rank_delta": int(rk["input"][i] - rk["final"][i]),     # input position minus final position
               "score_raw": float(r[i]), "p_relevant": float(p[i]), "p_relevant_independent": float(b[i]),
               "uncertainty_bits": float(ent[i]), "p_first_relevant": first_of[i], "returned": str(ids[i]) in main,
               "three_way": "accept" if p[i] >= 1 - DEFER else ("reject" if p[i] <= DEFER else "defer"),
               "selected_by": by.get(str(ids[i]), [])}
        if i in snip:
            row["snippet"] = snip[i]
        if members is not None:
            row["p_relevant_ensemble_std"] = float(sd[i])
        if div is not None:
            row["redundancy"] = red_of[i]                          # max text similarity to a passage ranked above
            row["p_novel_relevant"] = pn_of[i]                     # relevant and not covered by one ranked above
            row["near_duplicate_of"] = dup_of[i]                   # the highest-ranked near-duplicate above, if any
            row["cluster"] = cluster[i]                            # near-duplicate group (its highest-ranked member)
        if va:
            row["p_interval_venn_abers"] = [float(p0[i]), float(p1[i])]
            row["p_venn_abers"] = float(pva[i])
        if r_eff is not r:
            row["score_adjusted"] = float(r_eff[i])
        if glog is not None and np.isfinite(glog[i]).all():
            d_, e_ = 1 / (1 + np.exp(-glog[i, 0])), 1 / (1 + np.exp(-glog[i, 1]))
            gp = [(1 - p[i]) * (1 - d_), (1 - p[i]) * d_, p[i] * (1 - e_), p[i] * e_]
            row["grade_probs"] = [float(x) for x in gp]
            row["expected_grade"] = float(np.dot(gp, [0, 1, 2, 3]))
        rows.append(row)
    return {
        "query": query, "model": model, "candidates": n,
        "trace_id": __import__("hashlib").sha1(json.dumps([model, query, ids.tolist(), lam]).encode()).hexdigest()[:16],
        "summary": summary,
        "query_level": {
            "p_any_relevant": float(a), "p_none_relevant": float(1 - a),
            "expected_relevant_count": ec,
            "relevant_count_distribution": {**{str(c): count[c] for c in range(cmax + 1)}, f">{cmax}": count[-1]},
            "expected_precision_at": prec, "expected_recall_at": rec, "expected_reciprocal_rank": err,
            "p_hit_at": hit_at,
            "k_for_hit_share": {c: {"k": kk, "p_hit": float(hit[kk - 1]) if kk else 0.0,          # smallest k with
                                    "p_hit_given_any": float(hit[kk - 1] / a) if kk else 0.0}       # P(hit@k | any) >= c
                                for c, kk in k_hit.items()},
            "expected_f1_curve": [float(x) for x in U],
            "mean_uncertainty_bits_top10": float(ent[order[:10]].mean()),
            **({"ensemble_heads": len(members), "ensemble_disagreement_bits_top10": float(mi[order[:10]].mean())}
               if members is not None else {}),
        },
        "rankings": {nm: [str(ids[i]) for i in o[:SHOWN]] for nm, o in named.items()},
        **({"diversity": div} if div is not None else {}),
        "decision": {"policy": "maximise expected F1 (at most 10 results)", "k": k, "abstain": k == 0,
                     "returned": [str(ids[i]) for i in order[:k]], "expected_f1": float(U[k]), "confidence": confidence},
        "decisions": dec,
        "applications": apps,
        "passages": rows,
    }


# ---------------------------------------------------------------- the core response: six outputs, six formats
CORE = ("ranking", "relevance", "answerability", "cutoff", "guaranteed_set", "triage")


def core(rep: dict, ev: dict | None = None) -> dict:
    """The six outputs a search system needs, each in a different format, each trained or calibrated on labelled
    queries and each checked on held-out ones (ev: the folder's decisions_eval.json). Everything else in the response
    (26 decision models, applications) is derived from the same probabilities and stays in the full response."""
    ev = ev or {}
    ck = ev.get("core_checks", {})
    dl, dz, dv = ck.get("dl", {}), ck.get("dl_zero", {}), ck.get("dev", {})
    D = lambda g, n, k_: ev.get(g, {}).get(n, {}).get(k_)
    rows = sorted(rep["passages"], key=lambda r: r["rank"])
    ds = rep["decisions"]
    act = rep["summary"]["recommended_action"]
    tw = {"accept": [], "defer": [], "reject": []}
    for r in rows:
        tw[r["three_way"]].append(r["id"])
    conf = next((k_ for k_ in ds if k_.startswith("conformal_0.90")), None)

    def checked(**kv):
        kv = {k_: v for k_, v in kv.items() if v is not None}
        return kv or "not yet checked (this folder has no decisions_eval.json)"

    out = {
        "ranking": {
            "format": "ranked list (best first)",
            "how": "the frozen reranker's order (the backbone, trained by its authors); diversity > 0 re-orders it "
                   "against near-duplicates",
            "value": rep["rankings"]["final"],
            "held_out": checked(dl_ndcg_at_10=dl.get("ndcg10"), dev_mrr_at_10=dv.get("mrr10"))},
        "relevance": {
            "format": "probability per passage, with a Venn-Abers interval",
            "how": "the trained decision head (taught decision behaviour by Laya) on the reranker's features; intercept "
                   "and temperature fitted on held-out calib queries",
            "value": [{"id": r["id"], "p": r["p_relevant"],
                       **({"interval": r["p_interval_venn_abers"]} if "p_interval_venn_abers" in r else {})}
                      for r in rows[:SHOWN]],
            "held_out": checked(dl_ece=dl.get("ece"), dl_brier=dl.get("brier"), dev_ece=dv.get("ece"),
                                dev_brier=dv.get("brier"))},
        "answerability": {
            "format": "probability for the query + an action (SERVE_DIRECT_ANSWER / SERVE_LIST / ABSTAIN)",
            "how": "the trained set head: P(any candidate is relevant), calibrated on calib; the action follows the "
                   "routing rule",
            "value": {"p_any_relevant": rep["query_level"]["p_any_relevant"], "action": act},
            "held_out": checked(dl_mean_p_any=dl.get("mean_p_any"), dl_share_with_relevant=dl.get("share_with_relevant"),
                                zero_pools_abstain=D("dl_zero", "route", "share_abstain"),
                                zero_pools_mean_p_any=dz.get("mean_p_any"))},
        "cutoff": {
            "format": "variable-length list (how many results to show)",
            "how": "the k that maximises expected F1 under the calibrated probabilities (k = 0 abstains)",
            "value": {"k": rep["decision"]["k"], "returned": rep["decision"]["returned"],
                      "expected_f1": rep["decision"]["expected_f1"]},
            "held_out": checked(dl_expected_f1=D("dl", "expected_f1", "expected_f1"), dl_f1=D("dl", "expected_f1", "f1"),
                                dl_mean_k=D("dl", "expected_f1", "size"))},
        "guaranteed_set": {
            "format": "set with a coverage guarantee",
            "how": "split-conformal threshold from calib: the set holds a relevant passage with probability >= 0.90",
            "value": {"returned": ds[conf]["returned"] if conf else None, "target": 0.90},
            "held_out": checked(dev_coverage=D("dev", "conformal_0.90", "hit"), dev_mean_size=D("dev", "conformal_0.90", "size"),
                                dev_queries=D("dev", "conformal_0.90", "with_relevant"))},
        "triage": {
            "format": "label per passage: accept / defer to a person / reject",
            "how": f"Chow's rule on the calibrated probabilities: accept if p >= {1 - DEFER:g}, reject if p <= {DEFER:g}",
            "value": {"accept": tw["accept"], "defer": tw["defer"], "reject": len(tw["reject"])},
            "held_out": checked(dl_precision_accepted=D("dl", "three_way", "precision"),
                                dl_share_relevant_rejected=dl.get("relevant_rejected"))},
    }
    return out


# ---------------------------------------------------------------- extension point: any application's own costs
def cost_sensitive(rep: dict, cost_fp: float = 1.0, cost_fn: float = 1.0, cost_per_item: float = 0.0,
                   max_items: int | None = None) -> dict:
    """Bayes decision from the report's probabilities for an application that states its own costs: passage i is worth
    returning iff p_i * cost_fn > (1 - p_i) * cost_fp + cost_per_item (precision- vs recall-heavy uses, paid context
    tokens). Probabilities are calibrated, so the expected cost is meaningful."""
    rows = sorted(rep["passages"], key=lambda r: r["rank"])
    keep = [r for r in rows if r["p_relevant"] * cost_fn > (1 - r["p_relevant"]) * cost_fp + cost_per_item]
    keep = keep[:max_items] if max_items else keep
    chosen = {r["id"] for r in keep}
    cost = sum((1 - r["p_relevant"]) * cost_fp + cost_per_item for r in keep) + \
        sum(r["p_relevant"] * cost_fn for r in rows if r["id"] not in chosen)
    return {"returned": [r["id"] for r in keep], "expected_cost": float(cost),
            "threshold": (cost_fp + cost_per_item) / (cost_fp + cost_fn)}
