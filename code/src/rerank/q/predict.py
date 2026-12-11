"""LayaRanker-Q as a usable model: one query + its candidate passages -> ranking, calibrated probabilities, decisions.

A model folder ("bundle", written by `rerank qbundle`) holds everything inference needs:
    head.pt            the trained head (state dict, variant, input width)
    model.json         the frozen reranker's config (kind, checkpoint, revision, max length), the head's meta and
                       training stats, and the decision window
    calibration.json   fitted on the head's calib export (MS MARCO dev queries no model trained on): the two intercepts
                       (delta_b on every passage logit, delta_a on the set logit), a temperature on each logit when it
                       lowers the seldev Brier (two-parameter recalibration), the probability threshold with the best
                       mean F1, and split-conformal cut-offs for 90% / 95% coverage

`LayaRankerQ.load(folder).predict(query, passages)` returns one report per query. Every quantity comes from the same
calibrated probabilities, so each one is usable on its own (RAG context size, "no results" pages, query difficulty,
recall budgets, guaranteed-coverage sets), whether or not the head beats a global Platt fit on a given metric:

  per passage  rank (frozen and, for ranker heads, the head's), raw and adjusted score, P(relevant), the independent
               P(relevant) b_i before the set factor, a Venn-Abers interval [p0, p1] and its point estimate (Vovk & Petej
               2014), uncertainty (entropy, bits), returned / in-threshold / in-conformal / in-recall-controlled flags,
               P(first relevant passage is this one),
               spread of P(relevant) across the ensemble's heads (model uncertainty)
  per query    P(any relevant passage), expected number of relevant passages and its distribution, expected
               precision / recall at 1, 3, 5, 10, P(a relevant passage in the top k) and the smallest k reaching 90% /
               95% of it (context size for RAG), expected reciprocal rank, the expected-F1 curve U(k), ensemble
               disagreement (mutual information, bits: high = the heads disagree, e.g. out of domain)
  decisions    expected-F1 return set or abstention (with confidence = best U(k>0) - U(0)); threshold set; conformal
               sets with a coverage guarantee; smallest k reaching 90% expected recall; largest k keeping 80% expected
               precision; fixed top 10; conformal recall control: sets whose expected share of missed relevant
               passages is at most 10% / 20% (conformal risk control, Angelopoulos et al. 2022)
               selective answering with the top passage at a guaranteed precision (80% / 90%, Learn-then-Test);
               cost_sensitive(report, cost_fp, cost_fn, cost_per_item) for any application's own costs
A bundle may hold several heads (`--model <variant>:ens`, every seed): their logits are averaged, the deep-ensemble recipe
that stays best calibrated under dataset shift (Ovadia et al. 2019). A head trained on a stack of two rerankers
(rerank.q.stack) gets a folder whose model.json names both; live scoring then runs both rerankers.

Two parameters of predict():
  ranking    "reranker" (the frozen reranker's order) or, for a stacked folder, "vote" (equal-weight vote of its two
             rerankers, calib-standardised); the default is the one with the better seldev MRR@10 (model.json)
  diversity  lam in [0, 1]: with passage texts the report adds redundancy, P(novel relevant), the expected number of
             distinct relevant passages and, for lam > 0, a diversified ranking and return set (rerank.q.diversity)
"""

from __future__ import annotations

import json
import math
import shutil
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
    return {"bundle": str(dest), "model": f"{qdir.name}/{model}", "heads": names,
            **{k: v for k, v in calib.items() if k not in ("venn_abers", "note")}}


# ---------------------------------------------------------------- inference
class LayaRankerQ:
    def __init__(self, folder: Path, device: str | torch.device = "cpu", encoder=None) -> None:
        from rerank.config import BackboneConfig
        from rerank.q.head import QHead
        folder = Path(folder)
        self.info = json.loads((folder / "model.json").read_text())
        self.calib = json.loads((folder / "calibration.json").read_text())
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
        r_eff = np.mean([o["r_eff"][0] for o in outs], 0) if outs[0].get("r_eff") else c.r
        glog = np.mean([o["glog"][0] for o in outs], 0) if all(o.get("glog") for o in outs) else None
        mode = ranking or self.ranking
        if mode == "vote":                                   # equal-weight vote of the two stacked rerankers
            if not self.stack:
                raise ValueError("ranking='vote' needs a stacked model folder (two rerankers)")
            r_eff = (c.r.astype(np.float64) - self.stack["a_mean"]) / self.stack["a_std"] + c.vec[:, -1].astype(np.float64)
        elif mode != "reranker":
            raise ValueError(f"ranking must be 'reranker' or 'vote', not {mode!r}")
        rep = report(z, sl, c.r, r_eff, np.array(ids), self.hurdle, self.calib, glog if self.graded else None,
                     model=self.info["source"], query=query, members=members, texts=texts, diversity=diversity)
        rep["ranking_mode"] = mode
        return rep


# ---------------------------------------------------------------- the decision report
def _entropy_bits(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def report(z, set_logit, r, r_eff, ids, hurdle: bool, calib: dict, glog=None, model: str = "", query=None,
           members=None, texts=None, diversity: float = 0.0) -> dict:
    pr = decide.pool_probs(z, set_logit, hurdle, calib["delta_b"], calib["delta_a"])
    p, b, a, u = pr["p"], pr["b"], pr["a"], pr["u"]
    frozen = decide.ranking(r, ids)
    order = decide.ranking(r_eff, ids)
    U = decide.utilities(b[order], a, u)
    k = int(np.argmax(U))
    n = len(ids)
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
    t = calib["threshold"]
    thr_ids = [ids[i] for i in order if p[i] >= t][:decide.CAP]
    conf_sets = {c: [ids[i] for i in order if p[i] >= lam] for c, lam in calib["conformal_lambda"].items()}
    rc = calib.get("recall_control_lambda", {})
    rc_sets = {c: [ids[i] for i in order if p[i] >= lam] for c, lam in rc.items()}
    va = calib.get("venn_abers")
    if va:
        g = np.asarray(va["grid"])
        p0, p1 = np.interp(p, g, va["p0"]), np.interp(p, g, va["p1"])
        pva = p1 / (1 - p0 + p1)
    sel = calib.get("selective_answer_tau", {})
    ret = set(order[:k].tolist())
    div = None
    if texts is not None:                                          # diversity (rerank.q.diversity)
        from rerank.q import diversity as D
        S = D.similarity(texts)
        red, pn = D.novelty(p, S, order)
        red_of = {int(i): float(x) for i, x in zip(order, red)}
        pn_of = {int(i): float(x) for i, x in zip(order, pn)}
        div = {"lambda": float(diversity), "ranking_top10": D.list_stats(p, S, order),
               "returned": D.list_stats(p, S, order[:k], k=max(k, 1)) if k else None,
               "near_duplicate_threshold": D.DUP}
        if diversity > 0:
            dord = D.diversify(p, S, order, float(diversity))
            div.update(diversified_ranking=[ids[i] for i in dord[:decide.CAP]],
                       diversified_returned=[ids[i] for i in dord[:k]],
                       diversified_expected_f1=float(decide.utilities(b[dord], a, u)[k]),   # vs decision.expected_f1
                       diversified_top10=D.list_stats(p, S, dord),
                       diversified_returned_stats=D.list_stats(p, S, dord[:k], k=max(k, 1)) if k else None)
    rank_of = {int(i): j + 1 for j, i in enumerate(order)}
    frank_of = {int(i): j + 1 for j, i in enumerate(frozen)}
    ent = _entropy_bits(p)
    rows = []
    for i in order:
        row = {"id": str(ids[i]), "rank": rank_of[int(i)], "rank_frozen": frank_of[int(i)], "score_raw": float(r[i]),
               "p_relevant": float(p[i]), "p_relevant_independent": float(b[i]), "uncertainty_bits": float(ent[i]),
               "p_first_relevant": first_of[int(i)],
               "returned": int(i) in ret, "in_threshold_set": float(p[i]) >= t,
               **{f"in_conformal_{c}": float(p[i]) >= lam for c, lam in calib["conformal_lambda"].items()},
               **{f"in_recall_controlled_{c}": float(p[i]) >= lam for c, lam in rc.items()}}
        if members is not None:
            row["p_relevant_ensemble_std"] = float(sd[i])
        if div is not None:
            row["redundancy"] = red_of[int(i)]                     # max text similarity to a passage ranked above
            row["p_novel_relevant"] = pn_of[int(i)]
        if va:
            row["p_interval_venn_abers"] = [float(p0[i]), float(p1[i])]
            row["p_venn_abers"] = float(pva[i])
        if r_eff is not r:
            row["score_adjusted"] = float(r_eff[i])
        if glog is not None and np.isfinite(glog[i]).all():
            d, e = 1 / (1 + np.exp(-glog[i, 0])), 1 / (1 + np.exp(-glog[i, 1]))
            g = [(1 - p[i]) * (1 - d), (1 - p[i]) * d, p[i] * (1 - e), p[i] * e]
            row["grade_probs"] = [float(x) for x in g]
            row["expected_grade"] = float(np.dot(g, [0, 1, 2, 3]))
        rows.append(row)
    return {
        "query": query, "model": model, "candidates": n,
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
        "decision": {"policy": "maximise expected F1 (at most 10 results)", "k": k, "abstain": k == 0,
                     "returned": [ids[i] for i in order[:k]], "expected_f1": float(U[k]),
                     "confidence": float(U[1:].max() - U[0]) if len(U) > 1 else float(-U[0])},
        "alternatives": {
            "threshold": {"t": t, "returned": thr_ids},
            **{f"conformal_{c}": {"lambda": calib["conformal_lambda"][c], "returned": s,
                                  "guarantee": f"P(set holds a relevant passage) >= {c} for queries like {calib.get('calib_split', 'calib')}"}
               for c, s in conf_sets.items()},
            **{f"recall_controlled_{c}": {"lambda": rc[c], "returned": st,
                                           "guarantee": f"expected share of relevant passages kept >= {c}"}
               for c, st in rc_sets.items()},
            "recall_90_budget": {"k": k_rec, "returned": [ids[i] for i in order[:k_rec]]},
            "precision_80_max": {"k": k_prec, "returned": [ids[i] for i in order[:k_prec]]},
            **{f"answer_top1_precision_{c}": {"tau": tau, "answer": bool(ps[0] >= tau), "passage": ids[order[0]],
                                               "guarantee": f"precision of answered queries >= {c} with probability >= {1 - DELTA:.2f}"}
               for c, tau in sel.items()},
            "top_10": [ids[i] for i in order[:10]],
        },
        **({"diversity": div} if div is not None else {}),
        "passages": rows,
    }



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
