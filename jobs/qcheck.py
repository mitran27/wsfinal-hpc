"""State and health of each phase of jobs/qwave.sh (stdlib only; run by: bash jobs/qwave.sh check [phase]).

usage: qcheck.py <work area W> <squeue dump: name state elapsed> <account GPU minutes or ''> <1|2|3|4|all>
Prints, per job: Slurm state or DONE / FAILED with its A100 hours; for head jobs every arm's runs, runs kept at step 0,
skipped non-finite steps and seldev metrics; for teaching jobs the gates; the phase's key report tests; for the final
architecture its model folder's held-out decision checks. Ends with one verdict line per phase.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

W, QUEUE, USED, WHICH = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
FEAT = {"ettin400": "ettin-reranker-400m-v1-L512", "qwen4b": "qwen3-reranker-4b-L512",
        "ettin1b": "ettin-reranker-1b-v1-L512", "ettin150": "ettin-reranker-150m-v1-L512",
        "qwen06": "qwen3-reranker-0.6b-L512", "qwen8b": "qwen3-reranker-8b-L512",
        "bgem3": "bge-reranker-v2-m3-L512", "gtemb": "gte-reranker-modernbert-base-L512",
        "stack": "stack-ettin400-qwen4b", "stack2": "stack-ettin400-bgem3"}
OTHER = ("ettin1b", "ettin150", "qwen06", "qwen8b")
PHASES = {
    1: ["q6-ettin400", "q6-qwen4b", "q1-stack", "q0-ettin400-extra", "q0-qwen4b-extra", "q0-bgem3", "q0-gtemb",
        "qt-laya-extra", "qt-laya-typed-extra"],
    2: ["q2-ettin400", "q2-qwen4b", "q2-stack"] + [f"q6-{b}" for b in OTHER] + ["q6-ettin400-qtrain58",
        "q6-qwen4b-qtrain58", "q1-bgem3", "q1-gtemb"] + [f"q0-{b}-extra" for b in OTHER + ("bgem3", "gtemb")]
       + [f"q0-{b}-qtrain58" for b in OTHER + ("bgem3", "gtemb")] + ["q1-stack2"],
    3: ["q2-ettin400", "q2-qwen4b", "q2-stack", "q3-stack", "q3-ettin400", "q3-qwen4b"] + [f"q2-{b}" for b in OTHER + ("bgem3", "gtemb")]
       + ["q2-ettin400-qtrain58", "q2-qwen4b-qtrain58"] + [f"q6-{b}-qtrain58" for b in OTHER + ("bgem3", "gtemb")] + ["q2-stack2"],
    4: [f"q3-{b}" for b in OTHER + ("bgem3", "gtemb")] + [f"q2-{b}-qtrain58" for b in OTHER + ("bgem3", "gtemb")] + ["q3-stack2"],
}
GATE = {1: ("q6-ettin400", "q6-qwen4b", "q1-stack"),       # what the next phase needs finished and healthy; the
        2: ("q2-ettin400", "q2-qwen4b", "q2-stack"),       # phase's other jobs may still run (the next phase waits
        3: ("q3-stack", "q3-ettin400", "q3-qwen4b"),       # for them through Slurm dependencies)
        4: tuple(PHASES[4])}
TESTS = {1: ("T1", "T2", "A3", "A4", "A5", "A7", "A8", "A9", "A12", "A13", "A16", "A17"),
         2: ("A6", "A10", "A11", "A14", "A15", "F1", "F2", "F3", "F4", "S1", "S2", "R1", "R2"),
         3: ("A18", "A19", "A20", "A21", "F1", "F2", "F3", "F4"), 4: ()}
MAIN = ("attn_indep", "attn_indep_dec", "attn_indep_dec_xl", "attn_anchor_dec")    # arms that must train (not stay at their init)
NONFINITE = 30                                                 # > 1% of 3000 steps skipped in one run = unstable
FINAL = W / "out/q3-stack/bundles/stack-ettin400-qwen4b/distill_dec-anc-ens/decisions_eval.json"

queue = {}
if QUEUE.exists():
    for line in QUEUE.read_text().splitlines():
        p = line.split()
        if len(p) >= 2:
            queue[p[0]] = " ".join(p[1:])


def state(tag):
    if tag in queue:
        return queue[tag], "queued"
    f = W / "out" / tag / "job.json"
    if f.exists():
        j = json.loads(f.read_text())
        h = f"{j.get('hours', j.get('a100_hours', 0)):.1f} h{' CPU' if j.get('device') == 'cpu' else ''}"
        return (f"DONE {h}", "done") if j.get("rc") == 0 else (f"FAILED rc={j.get('rc')} {h}", "failed")
    return "not submitted", "missing"


def qdir(tag):
    """q6-ettin400-qtrain58 -> work/q/ettin-reranker-400m-v1-L512+qtrain58 (head, teaching and transfer jobs)."""
    if tag[:2] not in ("q1", "q2", "q3", "q6"):
        return None
    b, _, tr = tag[3:].partition("-")
    return W / "work" / "q" / (FEAT[b] + (f"+{tr}" if tr else ""))


def heads(d):
    f = d / "labels_summary.json"
    if not f.exists():
        return ["      no labels_summary.json"], False
    runs = json.loads(f.read_text()).values()
    by = defaultdict(list)
    for m in runs:
        by[m["variant"]].append(m)
    out, ok = [], True
    for v, ms in sorted(by.items()):
        s0 = sum(m.get("best_step", 0) == 0 for m in ms)
        nf = max(m.get("nonfinite_steps", 0) for m in ms)
        mean = lambda k: sum(m[k] for m in ms if k in m) / max(1, sum(k in m for m in ms))
        mrr = f"  MRR@10 {mean('seldev_mrr10'):.4f}" if any("seldev_mrr10" in m for m in ms) else ""
        flag = ""
        if nf > NONFINITE:
            flag, ok = "  <-- unstable (non-finite steps)", False
        elif v in MAIN and s0 == len(ms):
            flag, ok = "  <-- never left its init", False
        elif s0:
            flag = "  (some seeds kept their init: selection found no better step)"
        out.append(f"      {v:22s} runs {len(ms):2d}  at step 0 {s0}  max non-finite {nf:3d}  seldev Brier "
                   f"{mean('seldev_brier'):.5f}  F1 {mean('seldev_f1'):.3f}{mrr}{flag}")
    return out, ok


def gates(d):
    f = d / "extensions.json"
    if not f.exists():
        return ["      no extensions.json"], False
    e = json.loads(f.read_text())
    out = [f"      teachers: Laya {e.get('teachers', [])}; rerankers {len(e.get('rr_teachers', []))}"]
    for g in ("distill_gate", "dec_distill_gate", "rr_distill_gate", "dec_distill_gate_xl", "rlcd_gate"):
        x = e.get(g)
        if isinstance(x, dict) and "brier_new" in x:
            out.append(f"      {g:20s} {'PASS' if x.get('pass') else 'no  '}  Brier {x['brier_new']:.5f} vs "
                       f"{x['brier_base']:.5f}  F1 {x['f1_new']:.3f} vs {x['f1_base']:.3f}")
    return out, True


def tests(d, names, ranking=False):
    f = d / "report" / "results.json"
    if not f.exists():
        return ["      no report yet"]
    r = json.loads(f.read_text())
    t = {**r.get("tests", {}), **r.get("ranking_tests", {})}
    out = []
    for n in names:
        for k in sorted(k for k in t if k.split("_")[0] == n):
            x = t[k]
            good = x.get("better_if", "positive" if any(w in k for w in ("f1", "vote", "ranker")) else "negative")
            sig = ("better" if (x["ci_low"] > 0 if good == "positive" else x["ci_high"] < 0) else
                   "worse" if (x["ci_high"] < 0 if good == "positive" else x["ci_low"] > 0) else "n.s.")
            out.append(f"      {k:40s} {x['mean']:+.4f} [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}] p {x['p']:.3f}  {sig}")
    for arm, sp in r.get("ranking", {}).items() if ranking else ():   # learnt ranker minus the reranker's order
        parts = [f"{s} {sp[s]['mean']:+.4f} (p {sp[s]['p']:.2f})" for s in ("seldev", "dev", "dl19", "dl20") if s in sp]
        if parts:
            out.append(f"      ranker {arm} vs reranker order: " + ", ".join(parts))
    return out


def final():
    if not FINAL.exists():
        return ["      final model folder not built yet"]
    ev = json.loads(FINAL.read_text())
    dl, dv, z = ev.get("dl", {}), ev.get("dev", {}), ev.get("dl_zero", {})
    out = []
    m = dl.get("expected_f1", {})
    if m:
        out.append(f"      expected-F1 decision on DL: F1 {m['f1']:.3f} (it expected {m['expected_f1']:.3f}), "
                   f"returns nothing on {z.get('expected_f1', {}).get('empty', 0):.0%} of zero-relevant pools")
    for n, key, what in (("conformal_0.90", "hit", "holds a relevant passage"),
                         ("selective_top1_0.90", "precision", "precision when answering")):
        x = dv.get(n)
        if x and key in x:
            out.append(f"      dev {n:24s} {what}: {x[key]:.3f} (target 0.90)")
    ck = ev.get("core_checks", {})
    c, d = ck.get("dl", {}), ck.get("dev", {})
    g = lambda x, k: f"{x[k]:.3f}" if k in x else "-"
    if ck:
        out.append(f"      core: DL nDCG@10 {g(c, 'ndcg10')}, dev MRR@10 {g(d, 'mrr10')}; ECE DL {g(c, 'ece')} / dev "
                   f"{g(d, 'ece')}; P(any) DL {g(c, 'mean_p_any')} vs {g(c, 'share_with_relevant')} real; "
                   f"relevant rejected by triage (DL) {g(c, 'relevant_rejected')}")
    return out


def phase(p):
    print(f"== phase {p}  (needed before phase {p + 1}: {', '.join(GATE[p])})" if p < 4 else f"== phase {p}")
    ok, done, total, failed, gate_done = True, 0, len(PHASES[p]), [], 0
    for tag in PHASES[p]:
        st, kind = state(tag)
        print(f"  {tag:24s} {st}")
        done += kind == "done"
        gate_done += kind == "done" and tag in GATE[p]
        if kind == "failed":
            failed.append(tag)
        d = qdir(tag)
        if d is None or kind != "done":
            continue
        if tag[:2] in ("q1", "q6"):
            lines, good = heads(d)
            print("\n".join(lines))
            ok &= good
        elif tag[:2] == "q2":
            lines, good = gates(d)
            print("\n".join(lines))
            ok &= good
        if tag in ("q6-ettin400", "q2-ettin400", "q2-stack") or (p == 3 and tag == "q3-stack"):
            print("\n".join(tests(d, TESTS[p], ranking=tag in ("q6-ettin400", "q2-stack"))))
        if tag == "q3-stack":
            print("\n".join(final()))
    missing = [t for t in PHASES[p] if state(t)[1] == "missing"]
    rest = f"; {done} of {total} jobs done, the others keep running" if done < total else ""
    if missing and len(missing) < total:
        rest += f"; not submitted yet: {' '.join(missing)} (rerun  bash jobs/qwave.sh {p}  once their inputs exist)"
    if failed:
        verdict = f"FAILED: {' '.join(failed)}. Rerun  bash jobs/qwave.sh {p}  (they resume) or paste this check to Claude"
    elif not ok:
        verdict = "problems marked <-- : paste this check to Claude before the next phase"
    elif len(missing) == total:
        verdict = f"not started:  bash jobs/qwave.sh {p}"
    elif gate_done < len(GATE[p]):
        verdict = f"running: {done} of {total} jobs done; check again later{rest[rest.find('; not'):] if 'not submitted' in rest else ''}"
    elif p < 4:
        verdict = f"OK: start phase {p + 1}  (bash jobs/qwave.sh {p + 1}){rest}"
    else:
        verdict = "OK: all phases done; download: bash jobs/pack.sh && bash jobs/pack.sh bundles"
    print(f"  PHASE {p}: {verdict}")


hours = 0.0
for f in (W / "out").glob("q*/job.json"):
    try:
        hours += json.loads(f.read_text()).get("a100_hours", 0)
    except (ValueError, OSError):
        pass
print(f"LayaRanker-Q jobs: {hours:.1f} A100 h in finished jobs (all waves)"
      + (f"; account total {int(USED) / 60:.1f} of 500 A100 h (shared with other jobs)" if USED.isdigit() else ""))
for p in (PHASES if WHICH == "all" else [int(WHICH)]):
    phase(p)
