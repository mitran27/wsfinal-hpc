"""LayaRanker-Q evaluation from exported head outputs (CPU; proposal section 4).

    python -m rerank q-report --backbone <tag>        -> work/q/<tag>/report/{results.json, tables.md, figs/}

Rows: the raw reranker with global Platt (independent expected F1), the three labels-only heads, and the
extensions (continuation, distillation, RLCD continuation, RLCD). Every probability row is shown raw and
source-calibrated (intercepts fitted on calib); cross-year DL fits are a separate adaptation diagnostic.
Primary tests (labels-only, 3 seeds, seed-averaged per query, Holm over the two):
    T1  attn_hurdle vs ffn_hurdle, binary Brier on pooled DL19+DL20 judged pairs (source-calibrated)
    T2  attn_hurdle vs attn_indep, decision F1 (cap 10) on fully judged DL subpools (source-calibrated)
Secondary (reported, outside the Holm family): A1 depth ablation, attn_hurdle_b2 vs attn_hurdle on the T1 metric.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rerank.decision import set_scores
from rerank.q import decide

B_BOOT, B_PERM = 10000, 10000
ARMS = ("attn_hurdle", "attn_indep", "ffn_hurdle", "attn_hurdle_b2")
PRIMARY = ("T1_brier_attn_vs_ffn", "T2_f1_hurdle_vs_indep")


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
    pairs_p, pairs_y = [], []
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
             "f1_ef1": set_scores(list(d["order"][:d["k"]]), rel)["f1"],
             "f1_top10": set_scores(list(d["order"][:decide.CAP]), rel)["f1"],
             "f1_best_nonempty": set_scores(list(d["order"][:d["k_best_nonempty"]]), rel)["f1"],
             "max_p": float(d["p"].max())}
        if d["k_t"] is not None:
            r["f1_thr"] = set_scores(list(d["order"][:d["k_t"]]), rel)["f1"]
        if kind == "ord":
            r["brier_macro"] = float(np.mean((d["p"] - y) ** 2))           # all pool passages, unjudged = 0
            if judged.any():
                r["brier_judged"] = float(np.mean((d["p"][judged] - y[judged]) ** 2))
                pairs_p += list(d["p"][judged]); pairs_y += list(y[judged])
        rec[kind][q] = r
    return {"pools": dict(rec), "judged_p": np.array(pairs_p), "judged_y": np.array(pairs_y)}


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
                        ("aurc_max_p", np.array([r["max_p"] for r in qs.values()]))):
            order = np.argsort(-c, kind="stable")
            out[kind][name] = float(np.mean(np.cumsum(1 - f1[order]) / np.arange(1, len(f1) + 1)))
    if len(ev["judged_p"]):
        out["judged"] = {"brier": float(np.mean((ev["judged_p"] - ev["judged_y"]) ** 2)),
                         "ece": ece(ev["judged_p"], ev["judged_y"])[0], "pairs": int(len(ev["judged_p"])),
                         "auc": auroc(ev["judged_p"], ev["judged_y"])}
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


def ranking_identical(root: Path, split: str) -> bool:
    ref = None
    for f in sorted(root.glob(f"*/{split}.npz")):
        d = np.load(f)
        sig = (d["pid"].tobytes(), d["r"].tobytes())
        if ref is None:
            ref = sig
        elif sig != ref:
            return False
    return True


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
        for s in splits:
            ex = load(s)
            if ex is None:
                continue
            thr = 2 if s in ("dl19", "dl20") else 1
            for mode, (db, da) in (("raw", (0.0, 0.0)), ("src", (icp["delta_b"], icp["delta_a"]))):
                ev = evaluate(ex, hurdle, db, da, t if mode == "src" else None, thr)
                entry["splits"].setdefault(s, {})[mode] = summarize(ev)
                per_query[(name, s, mode)] = ev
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
    for m, meta in ms.items():
        run_model(m, loader(m), meta["hurdle"])

    # ---- primary tests (seed-averaged per query)
    def seed_avg(arm: str, split: str, kind: str, key: str, mode="src") -> dict:
        vals = defaultdict(list)
        for m, meta in ms.items():
            if meta.get("stage") == "labels" and meta["variant"] == arm and (m, split, mode) in per_query:
                for q, r in per_query[(m, split, mode)]["pools"].get(kind, {}).items():
                    if key in r:
                        vals[q].append(r[key])
        return {q: float(np.mean(v)) for q, v in vals.items()}

    tests = {}
    for name, (a, b, kind, key, sign) in {"T1_brier_attn_vs_ffn": ("attn_hurdle", "ffn_hurdle", "ord", "brier_judged", -1),
                                          "T2_f1_hurdle_vs_indep": ("attn_hurdle", "attn_indep", "sub", "f1_ef1", 1),
                                          "A1_brier_2blocks_vs_1": ("attn_hurdle_b2", "attn_hurdle", "ord", "brier_judged", -1)}.items():
        da, db = {}, {}
        for s in ("dl19", "dl20"):
            da.update({f"{s}:{q}": v for q, v in seed_avg(a, s, kind, key).items()})
            db.update({f"{s}:{q}": v for q, v in seed_avg(b, s, kind, key).items()})
        common = sorted(set(da) & set(db))
        if common:
            diff = np.array([da[q] - db[q] for q in common])
            tests[name] = paired(diff) | {"a": a, "b": b, "metric": key, "pools": kind,
                                          "better_if": "negative" if sign < 0 else "positive"}
    if tests:
        adj = holm({k: v["p"] for k, v in tests.items() if k in PRIMARY})
        for k in adj:
            tests[k]["p_holm"] = adj[k]
    res["tests"] = tests
    res["extensions"] = _extensions(res, ms)
    (out_dir / "results.json").write_text(json.dumps(res, indent=2))
    (out_dir / "tables.md").write_text(tables_md(res, ms))
    figures(res, per_query, ms, out_dir / "figs")
    return res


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
    for stage in ("labels", "cont", "distill", "rcont", "rlcd"):
        mm = [m for m, meta in ms.items() if meta.get("stage") == stage and meta["variant"] == "attn_hurdle"]
        if not mm:
            continue
        get = lambda s, kind, k, mode="src": [res["models"][m]["splits"].get(s, {}).get(mode, {}).get(kind, {}).get(k)
                                              for m in mm]
        def avg(xs):
            xs = [x for x in xs if x is not None]
            return float(np.mean(xs)) if xs else None
        rows[stage] = {"models": mm, "seldev_brier_sel": float(np.mean([ms[m]["seldev_brier"] for m in mm])),
                       "seldev_f1_sel": float(np.mean([ms[m]["seldev_f1"] for m in mm])),
                       "dl19_brier": avg([res["models"][m]["splits"].get("dl19", {}).get("src", {}).get("judged", {}).get("brier") for m in mm]),
                       "dl20_brier": avg([res["models"][m]["splits"].get("dl20", {}).get("src", {}).get("judged", {}).get("brier") for m in mm]),
                       "dl19_sub_f1": avg(get("dl19", "sub", "f1_ef1")), "dl20_sub_f1": avg(get("dl20", "sub", "f1_ef1"))}
    return rows


def _f(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def tables_md(res: dict, ms: dict) -> str:
    L = [f"# LayaRanker-Q results · backbone `{res['backbone']}`", "",
         "Ranking is the frozen reranker's in every row (identical runs checked: "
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
    L += ["", "## Tests: T1, T2 primary (Holm); A1 depth ablation secondary (labels-only heads, 3 seeds, seed-averaged per query, DL19+DL20 pooled)", "",
          "| Test | Mean difference (a − b) | 95% CI | p | p (Holm) | queries |", "|---|---|---|---|---|---|"]
    for k, t in res["tests"].items():
        L.append(f"| {k}: {t['a']} vs {t['b']}, {t['metric']} ({t['better_if']} favours a) | {_f(t['mean'],5)} | "
                 f"[{_f(t['ci_low'],5)}, {_f(t['ci_high'],5)}] | {_f(t['p'],4)} | {_f(t.get('p_holm'),4) if 'p_holm' in t else 'secondary'} | {t['n']} |")
    L += ["", "## Training extensions (attention hurdle, seed-averaged)", "",
          "| Stage | seldev Brier (selection) | seldev F1 | DL19 Brier | DL20 Brier | DL19 sub F1 | DL20 sub F1 |",
          "|---|---|---|---|---|---|---|"]
    for st, r in res["extensions"].items():
        L.append(f"| {st} | {_f(r['seldev_brier_sel'],5)} | {_f(r['seldev_f1_sel'],3)} | {_f(r['dl19_brier'])} | "
                 f"{_f(r['dl20_brier'])} | {_f(r['dl19_sub_f1'],3)} | {_f(r['dl20_sub_f1'],3)} |")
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
