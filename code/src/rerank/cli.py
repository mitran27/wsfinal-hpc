"""Command line for the whole pipeline. Run `rerank -h` for the stage list.

Typical order:
    rerank index                      build the BM25 index
    rerank splits                     train / val / calib query lists
    rerank retrieve all               top-100 BM25 candidates per split
    rerank groups                     sampled training groups
    rerank fullpool                   training pools over the full 8.8M collection (train500)
    rerank insertpos                  positives BM25 missed, with their exact BM25 score
    rerank teacher bench | score      cross-encoder ensemble teacher (A100)
    rerank gate val --base A1 A2 --new B1 B2      promotion gate (qid-clustered bootstrap)
    rerank encode train val calib dev dl19 dl20
    rerank train candidate            (and pointwise, ffn_control)
    rerank finetune candidate         LoRA backbone + head, end to end
    rerank predict <ckpt> dev dl19 dl20
    rerank calibrate <ckpt> --fit calib --apply dev dl19 dl20
    rerank evaluate dev runA runB --baseline runA
    rerank baseline bge|minilm dev dl19 dl20
    rerank stability <ckpt> dl19
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rerank.config import load_config
from rerank.data.splits import ALL_SPLITS

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "pilot.toml"


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _splits(names: list[str]) -> list[str]:
    from rerank.data.extra import expand                          # groups: extra, external, beir, bright, pools, ...
    return list(ALL_SPLITS) if names == ["all"] else expand(names)


def cmd_index(cfg, args):
    from rerank.data.bm25 import build_index
    _print(build_index(cfg.data.collection, cfg.index_dir))


def cmd_splits(cfg, args):
    from rerank.data.splits import build_splits
    _print(build_splits(cfg))


def cmd_retrieve(cfg, args):
    from rerank.data.bm25 import BM25, retrieve_split
    from rerank.data.splits import split_spec
    index = BM25(cfg.index_dir, cfg.retrieval.k1, cfg.retrieval.b)
    for name in _splits(args.splits):
        _print(retrieve_split(cfg, split_spec(cfg, name), index))


def cmd_fullpool(cfg, args):
    from rerank.data import fullpool
    if cfg.data.collection_train is None:
        raise SystemExit("set data.collection_train to the full MS MARCO collection.tsv")
    if not (cfg.work / "index_full" / "bm25_stats.json").exists():
        _print(fullpool.build_full_index(cfg.data.collection_train, cfg.work / "index_full"))
    _print(fullpool.build_full_split(cfg))
    _print(fullpool.retrieve_full(cfg, args.workers, args.limit))


def cmd_groups(cfg, args):
    from rerank.data.groups import build_training_groups
    _print(build_training_groups(cfg))


def cmd_encode(cfg, args):
    from rerank.features import encode_split
    from rerank.models.backbone import PairEncoder, load_backbone, pick_device, pick_dtype
    from rerank.features import FROZEN_KINDS
    bb = cfg.backbone
    device = pick_device()
    if bb.kind in FROZEN_KINDS:
        from rerank.models.frozen import load_frozen
        encoder = load_frozen(bb, device, pick_dtype(bb.dtype, device))
    else:
        encoder = PairEncoder(load_backbone(bb), bb.max_length, bb.max_query_tokens, device, pick_dtype(bb.dtype, device))
    for name in _splits(args.splits):
        print(encode_split(cfg, name, encoder, args.limit))


def cmd_train(cfg, args):
    from rerank.train.trainer import train
    if args.freeze_projection:
        cfg.train.freeze_projection = True
    print(train(cfg, args.variant, args.objective, args.seed, args.init, steps=args.steps))


def cmd_finetune(cfg, args):
    from rerank.train.finetune import finetune
    out_dir = cfg.models_dir / args.tag if args.tag else None
    print(finetune(cfg, args.variant, args.seed, args.steps, out_dir=out_dir, max_train_queries=args.max_train_queries))


def cmd_predict(cfg, args):
    from rerank.train.calibrate import PlattCalibrator
    from rerank.train.trainer import predict
    cal = PlattCalibrator.load(args.calibrator) if args.calibrator else None
    for name in args.splits:
        print(*predict(cfg, args.ckpt, name, cal, args.depth))


def cmd_calibrate(cfg, args):
    import numpy as np

    from rerank.data.splits import split_spec
    from rerank.eval import metrics
    from rerank.train.calibrate import PlattCalibrator, read_scores
    from rerank.train.trainer import predict

    tag = args.ckpt.parent.name
    _, fit_path = predict(cfg, args.ckpt, args.fit)
    z, y = read_scores(fit_path, split_spec(cfg, args.fit).threshold)
    cal = PlattCalibrator.fit(z, y)
    cal_path = cfg.models_dir / tag / f"calibrator.{args.fit}.json"
    cal.save(cal_path)
    report = {"calibrator": vars(cal), "fit_split": args.fit}
    for name in args.apply:
        _, path = predict(cfg, args.ckpt, name, cal)
        z, y = read_scores(path, split_spec(cfg, name).threshold)
        raw, calibrated = 1 / (1 + np.exp(-z)), cal.apply(z)
        report[name] = {
            "judged_pairs": int(len(y)), "judged_positive": int(y.sum()),
            "brier_raw": metrics.brier(raw, y), "brier_calibrated": metrics.brier(calibrated, y),
            "ece_raw": metrics.expected_calibration_error(raw, y),
            "ece_calibrated": metrics.expected_calibration_error(calibrated, y),
            "reliability_raw": metrics.reliability(raw, y),
            "reliability_calibrated": metrics.reliability(calibrated, y),
        }
    out = cfg.results_dir / f"calibration.{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    _print({k: v for k, v in report.items() if k == "calibrator"} | {
        n: {m: report[n][m] for m in ("judged_pairs", "brier_raw", "brier_calibrated")} for n in args.apply})


def cmd_evaluate(cfg, args):
    from rerank.data import io
    from rerank.data.splits import split_spec
    from rerank.eval import metrics

    spec = split_spec(cfg, args.split)
    qrels = spec.qrels()
    per_run = {}
    for path in args.runs:
        per_run[path.name] = metrics.per_query(io.read_run(path), qrels, spec.threshold)
    table = {name: metrics.aggregate(scores) for name, scores in per_run.items()}
    cands = cfg.candidates_dir / f"{args.split}.tsv"
    if cands.exists():
        table["oracle_ceiling"] = metrics.evaluate_run(metrics.ceiling_run(io.read_candidates(cands), qrels), qrels, spec.threshold)
    result = {"split": args.split, "metrics": table}
    if args.baseline:
        base = per_run[args.baseline.name]
        result["vs_" + args.baseline.name] = {
            name: {m: metrics.paired_bootstrap({q: s[m] for q, s in base.items()},
                                               {q: s[m] for q, s in scores.items()})
                   for m in ("mrr@10", "ndcg@10")}
            for name, scores in per_run.items() if name != args.baseline.name}
    out = cfg.results_dir / f"metrics.{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    _print(result)


def cmd_baseline(cfg, args):
    from rerank.systems import BiEncoder, CrossEncoder, rerank_split
    system = BiEncoder() if args.model == "bge" else CrossEncoder()
    for name in args.splits:
        print(rerank_split(cfg, system, name, args.depth, limit=args.limit))


def cmd_live(cfg, args):
    from rerank.systems import TrainedReranker, rerank_split
    system = TrainedReranker(cfg, args.ckpt)
    for name in args.splits:
        print(rerank_split(cfg, system, name, args.depth, tag=f"{system.name}-live", limit=args.limit))


def cmd_stability(cfg, args):
    from rerank.data.splits import split_spec
    from rerank.eval.stability import depth_test, shuffle_test
    from rerank.features import FeatureStore
    from rerank.train.trainer import load_checkpoint
    model, _ = load_checkpoint(args.ckpt)
    device = next(model.parameters()).device
    spec = split_spec(cfg, args.split)
    store = FeatureStore(cfg.feature_dir / args.split)
    _print({"shuffle": shuffle_test(model, store, device),
            "depth": depth_test(model, store, spec.qrels(), spec.threshold, device)})


def cmd_insertpos(cfg, args):
    from rerank.data import fullpool
    _print(fullpool.insert_positives(cfg))


def cmd_teacher(cfg, args):
    from rerank.train import teacher
    if args.action == "bench":
        _print(teacher.bench(cfg, args.pairs))
    else:
        i, n = (int(x) for x in args.shard.split("/"))
        _print(teacher.score(cfg, args.split, args.depth, (i, n), limit=args.limit))


def cmd_seldev(cfg, args):
    from rerank.data.splits import build_seldev
    _print(build_seldev(cfg))


def cmd_trecdl(cfg, args):
    import sys
    from rerank.data.trecdl import build
    _print(build(cfg, args.src, None if args.url else sys.stdin.buffer, args.url))


def cmd_qllm(cfg, args):
    from rerank.models.backbone import pick_device
    from rerank.q.llmteach import Teacher, score_split
    t = Teacher(pick_device())
    for s in args.splits:
        for shuf in ((False, True) if args.shuffle else (False,)):
            _print(score_split(cfg, t, s, args.pools_from, shuf, args.limit))


def cmd_qexport(cfg, args):
    from pathlib import Path
    from rerank.q.llmteach import export_pools
    _print(export_pools(cfg, args.splits, args.pools_from, args.shuffle, Path(args.out)))


def cmd_qdense(cfg, args):
    from rerank.q.dense import run
    _print(run(cfg, args.backbone, tuple(args.teachers)))


def cmd_qdrank(cfg, args):
    from rerank.q.drank import run
    _print(run(cfg, (args.a, args.b)))


def cmd_qapi(cfg, args):
    from rerank.q.apiteach import score_split
    for s in args.splits:
        _print(score_split(cfg, args.model, s, args.pools_from, args.limit, args.workers))


def cmd_qlatency(cfg, args):
    from rerank.models.backbone import pick_device, pick_dtype
    from rerank.models.frozen import load_frozen
    from rerank.q.latency import run
    device = pick_device()
    _print(run(cfg, load_frozen(cfg.backbone, device, pick_dtype(cfg.backbone.dtype, device)), device, args.split))


def cmd_qtrain(cfg, args):
    from rerank.data.splits import build_qtrain
    _print(build_qtrain(cfg, args.n, args.pairs, args.seed, args.name))


def _q_backbone(cfg, name):
    if name != "auto":
        return name
    from rerank.q.train import pick_backbone
    pick = pick_backbone(cfg)["pick"]
    if pick is None:
        raise SystemExit("no cached backbone with seldev and qtrain features yet")
    return pick


def cmd_qpick(cfg, args):
    from rerank.q.train import pick_backbone
    _print(pick_backbone(cfg))


def cmd_qfeat(cfg, args):
    from rerank.q import qfeat
    from rerank.q.train import EVAL_SPLITS, TRAIN
    print(qfeat.build(cfg, args.splits or [TRAIN, *EVAL_SPLITS]))


def cmd_qheads(cfg, args):
    from rerank.models.backbone import pick_device
    from rerank.q.train import stage_labels
    _print(stage_labels(cfg, _q_backbone(cfg, args.backbone), pick_device()))


def cmd_qteach(cfg, args):
    from rerank.models.backbone import pick_device
    from rerank.q.teachers import LayaTeacher, score_split
    t = LayaTeacher(args.name, pick_device())
    for s in _splits(args.splits):
        print(score_split(cfg, t, s, args.batch_size, args.limit))


def cmd_qrrteach(cfg, args):
    from rerank.q.teachers import build_reranker_teachers
    from rerank.q.teachers import RR_POOL
    _print(build_reranker_teachers(cfg, tuple(args.tags) if args.tags else RR_POOL))


def cmd_qstack(cfg, args):
    from rerank.q.stack import build
    _print(build(cfg, args.name, tuple(args.parts) if args.parts else None))


def cmd_qscreen(cfg, args):
    from rerank.q.teachers import screen
    _print(screen(cfg))


def cmd_qext(cfg, args):
    from rerank.models.backbone import pick_device
    from rerank.q.train import stage_extensions
    _print(stage_extensions(cfg, _q_backbone(cfg, args.backbone), pick_device()))


def cmd_qapply(cfg, args):
    from rerank.models.backbone import pick_device
    from rerank.q.apply import stage_apply
    _print(stage_apply(cfg, _q_backbone(cfg, args.backbone), pick_device()))


def cmd_qbundle(cfg, args):
    from rerank.q.predict import build_bundle
    _print(build_bundle(cfg, cfg.work / "q" / args.backbone, args.model, args.dest, args.calib_split, args.calib_queries))


def cmd_qdecide(cfg, args):
    """Decision reports from a model folder: one query + a passages TSV, or the first queries of a split."""
    import numpy as np
    from rerank.data import io
    from rerank.q.predict import LayaRankerQ
    m = LayaRankerQ.load(args.bundle, device=args.device)
    reports = []
    if args.query is not None:
        ps = io.load_collection(args.passages)
        reports.append(m.predict(args.query, list(ps.values()), list(ps.keys()), ranking=args.ranking,
                                 diversity=args.diversity))
    else:
        from rerank.data.extra import collection_path
        from rerank.data.splits import split_spec
        cands = io.read_candidates(cfg.candidates_dir / f"{args.split}.tsv")
        qids = list(cands)[:args.limit]
        queries = split_spec(cfg, args.split).queries()
        feat = None
        if args.cached:                                   # reuse the cached reranker features (checks the head path)
            from rerank.q.store import Cache
            tag = m.info["backbone_tag"]
            feat = Cache(cfg.work / "features" / tag / args.split)
        passages = io.load_collection(collection_path(cfg, args.split), {c.pid for q in qids for c in cands[q]})
        for q in qids:
            ids = [c.pid for c in cands[q]]
            if feat is not None:
                rows = feat.by_qid[q]
                if [feat.pids[i] for i in rows] != ids:
                    raise ValueError(f"cached rows of {q} do not match the candidate file")
                rep = m.predict(queries[q], [passages.get(i, "") for i in ids], ids, features=(feat.rows(rows), feat.r[rows]),
                                ranking=args.ranking, diversity=args.diversity)
            else:
                rep = m.predict(queries[q], [passages[i] for i in ids], ids, ranking=args.ranking, diversity=args.diversity)
            rep["qid"] = q
            reports.append(rep)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(r) + "\n" for r in reports))
    for r in reports:
        c = r["core"]
        print(f"[{r.get('qid', '-')}] P(any relevant) {c['answerability']['value']['p_any_relevant']:.3f}  "
              f"action {c['answerability']['value']['action']}  cutoff {c['cutoff']['value']['k']} "
              f"(E[F1] {c['cutoff']['value']['expected_f1']:.3f})  90% set size {len(c['guaranteed_set']['value']['returned'] or [])}  "
              f"triage {len(c['triage']['value']['accept'])} accept / {len(c['triage']['value']['defer'])} defer / "
              f"{c['triage']['value']['reject']} reject")
    if not args.out and len(reports) == 1:
        _print(reports[0])


def cmd_xbundle(cfg, args):
    from rerank.data.extra import bundle
    _print(bundle(cfg, args.dest))


def cmd_qreport(cfg, args):
    from rerank.q.report import build
    tag = args.backbone if args.backbone != "auto" else json.loads((cfg.work / "q" / "pick.json").read_text())["pick"]
    res = build(cfg, tag)
    print((cfg.work / "q" / tag / "report" / "tables.md").read_text())
    _print(res["tests"])


def cmd_densemine(cfg, args):
    from rerank.data import dense
    _print(dense.mine(cfg, args.split, args.model, args.depth, args.limit_queries, args.limit_passages))


def cmd_gate(cfg, args):
    """Promotion gate on one split: the new recipe must gain ≥ min_gain on average, beat the base on every seed,
    and have a paired-bootstrap 95% lower bound above 0. Seeds are averaged per query first, then queries are
    resampled, so two seeds of one query never count as two independent observations."""
    import numpy as np

    from rerank.data import io
    from rerank.data.splits import split_spec
    from rerank.eval import metrics

    if len(args.base) != len(args.new):
        raise SystemExit("give the same number of base and new runs, paired by seed")
    spec = split_spec(cfg, args.split)
    qrels = spec.qrels()
    per = {r: metrics.per_query(io.read_run(r), qrels, spec.threshold) for r in args.base + args.new}
    qids = sorted(set.intersection(*(set(v) for v in per.values())))
    val = lambda r, q: per[r][q][args.metric]
    seed_base = [float(np.mean([val(r, q) for q in qids])) for r in args.base]
    seed_new = [float(np.mean([val(r, q) for q in qids])) for r in args.new]
    a = {q: float(np.mean([val(r, q) for r in args.base])) for q in qids}
    b = {q: float(np.mean([val(r, q) for r in args.new])) for q in qids}
    boot = metrics.paired_bootstrap(a, b)

    def brier(r):   # P(relevant) = sigmoid(run score) vs judged-relevant (unjudged count as 0), over the gate's queries
        run, z, y = io.read_run(r), [], []
        for q in qids:
            for pid, s in run.get(q, []):
                z.append(s)
                y.append(float(qrels.get(q, {}).get(pid, 0) >= spec.threshold))
        return metrics.brier(1 / (1 + np.exp(-np.asarray(z))), np.asarray(y))

    brier_base = float(np.mean([brier(r) for r in args.base]))
    brier_new = float(np.mean([brier(r) for r in args.new]))
    checks = {"gain_at_least_min": boot["mean_diff"] >= args.min_gain,
              "every_seed_improves": all(n > o for o, n in zip(seed_base, seed_new)),
              "ci_low_above_zero": boot["ci_low"] > 0,
              "brier_not_worse": brier_new <= brier_base + args.max_brier_loss}
    result = {"split": args.split, "metric": args.metric, "queries": len(qids),
              "base": [str(r) for r in args.base], "new": [str(r) for r in args.new],
              "per_seed_base": seed_base, "per_seed_new": seed_new, "bootstrap_qid_clustered": boot,
              "brier_base": brier_base, "brier_new": brier_new,
              "checks": checks, "promote": all(checks.values())}
    out = cfg.results_dir / f"gate.{args.split}.{args.new[0].name.split('-live')[0]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    _print(result)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="rerank", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                   help="override one config value, e.g. --set model.set_token=true (repeatable)")
    sub = p.add_subparsers(dest="cmd", required=True)
    splits_arg = dict(nargs="+", help=f"splits from {ALL_SPLITS}, or 'all'")

    sub.add_parser("index").set_defaults(fn=cmd_index)
    sub.add_parser("splits").set_defaults(fn=cmd_splits)
    s = sub.add_parser("retrieve"); s.add_argument("splits", **splits_arg); s.set_defaults(fn=cmd_retrieve)
    sub.add_parser("groups").set_defaults(fn=cmd_groups)
    s = sub.add_parser("fullpool", help="BM25 training pools over the full 8.8M collection (train500)")
    s.add_argument("--workers", type=int, default=8); s.add_argument("--limit", type=int)
    s.set_defaults(fn=cmd_fullpool)
    s = sub.add_parser("insertpos", help="train500 positives BM25 missed, with their exact BM25 score")
    s.set_defaults(fn=cmd_insertpos)
    s = sub.add_parser("teacher", help="cross-encoder ensemble teacher: throughput test or scoring")
    s.add_argument("action", choices=("bench", "score"))
    s.add_argument("split", nargs="?", default="train500")
    s.add_argument("--pairs", type=int, default=20_000, help="bench: pairs per model")
    s.add_argument("--depth", type=int, default=100, help="score: BM25 depth per query (plus positives)")
    s.add_argument("--shard", default="0/1", help="score: i/n, this job's share of the queries")
    s.add_argument("--limit", type=int, help="score: only the first N queries of the shard (smoke tests)")
    s.set_defaults(fn=cmd_teacher)
    s = sub.add_parser("gate", help="promotion gate: qid-clustered paired bootstrap over seed-averaged runs")
    s.add_argument("split"); s.add_argument("--base", nargs="+", type=Path, required=True)
    s.add_argument("--new", nargs="+", type=Path, required=True)
    s.add_argument("--metric", default="mrr@10"); s.add_argument("--min-gain", type=float, default=0.005)
    s.add_argument("--max-brier-loss", type=float, default=0.0005)
    s.set_defaults(fn=cmd_gate)
    sub.add_parser("seldev", help="selection split from MS MARCO dev queries no backbone trained on").set_defaults(
        fn=cmd_seldev)
    s = sub.add_parser("qpick", help="LayaRanker-Q stage 0: raw seldev MRR@10 of each cached reranker; pick the best")
    s.set_defaults(fn=cmd_qpick)
    s = sub.add_parser("qapply", help="LayaRanker-Q: run every trained head on the extra splits, depth 20/50, shuffles")
    s.add_argument("--backbone", default="auto"); s.set_defaults(fn=cmd_qapply)
    s = sub.add_parser("qbundle", help="LayaRanker-Q model folder: head + backbone config + calibration (from calib)")
    s.add_argument("--backbone", required=True, help="folder under work/q, e.g. ettin-reranker-400m-v1-L512[+qtrain58]")
    s.add_argument("--model", required=True, help="model folder (labels-attn_indep_dec-s13), a variant (best seed) or "
                   "<variant>:ens (every seed, deep ensemble)")
    s.add_argument("--calib-split", default="calib", help="exported split to fit calibration on (target domain)")
    s.add_argument("--calib-queries", type=int, help="use only its first N queries (few-shot recalibration)")
    s.add_argument("dest", type=Path); s.set_defaults(fn=cmd_qbundle)
    s = sub.add_parser("qdecide", help="LayaRanker-Q decision reports: ranking, probabilities, sets, abstention")
    s.add_argument("bundle", type=Path); s.add_argument("--query"); s.add_argument("--passages", type=Path)
    s.add_argument("--split", default="dl19"); s.add_argument("--limit", type=int, default=3)
    s.add_argument("--cached", action="store_true", help="use cached reranker features of --split")
    s.add_argument("--ranking", choices=("reranker", "vote"), help="default: the model folder's (better seldev MRR@10)")
    s.add_argument("--diversity", type=float, default=0.0, help="lam in [0, 1]: 0 keeps the ranking, 1 = most diverse")
    s.add_argument("--device", default="cpu"); s.add_argument("--out", type=Path); s.set_defaults(fn=cmd_qdecide)
    s = sub.add_parser("xbundle", help="build the transfer and dense/hybrid pool splits into one folder for upload")
    s.add_argument("dest", type=Path); s.set_defaults(fn=cmd_xbundle)
    s = sub.add_parser("qfeat", help="query features for the query-conditioning ablation (bge-base embedding + IDF stats; CPU)")
    s.add_argument("splits", nargs="*"); s.set_defaults(fn=cmd_qfeat)
    s = sub.add_parser("qheads", help="LayaRanker-Q stage 1: labels-only heads (3 arms x 3 seeds), select, export")
    s.add_argument("--backbone", default="auto"); s.set_defaults(fn=cmd_qheads)
    s = sub.add_parser("qteach", help="score a split with a Laya teacher in its native typed-question format")
    s.add_argument("name", choices=("laya", "laya-typed")); s.add_argument("splits", nargs="+")
    s.add_argument("--batch-size", type=int, default=64); s.add_argument("--limit", type=int)
    s.set_defaults(fn=cmd_qteach)
    s = sub.add_parser("qscreen", help="teacher eligibility on calib/seldev"); s.set_defaults(fn=cmd_qscreen)
    s = sub.add_parser("qrrteach", help="the screened frozen rerankers as soft-label teachers (CPU, from cached scores)")
    s.add_argument("--tags", nargs="+", help="feature tags (default: rerank.q.teachers.RR_POOL)")
    s.set_defaults(fn=cmd_qrrteach)
    s = sub.add_parser("qstack", help="stacked features of two cached rerankers as one backbone (CPU)")
    s.add_argument("name", help="e.g. stack-ettin400-qwen4b (rerank.q.stack.STACKS)")
    s.add_argument("--parts", nargs=2, metavar=("A", "B"), help="feature tags; A gives the score and the ranking")
    s.set_defaults(fn=cmd_qstack)
    s = sub.add_parser("qext", help="LayaRanker-Q stages 2-3: distillation, RLCD and matched continuations")
    s.add_argument("--backbone", default="auto"); s.set_defaults(fn=cmd_qext)
    s = sub.add_parser("q-report", help="LayaRanker-Q tables, tests and figures from exports (CPU)")
    s.add_argument("--backbone", default="auto"); s.set_defaults(fn=cmd_qreport)
    s = sub.add_parser("trecdl", help="TREC DL 2021-23 splits; msmarco_v2_passage.tar read by range requests from --url "
                       "(parallel, resumes per file) or as a stream from stdin")
    s.add_argument("--src", type=Path, required=True); s.add_argument("--url"); s.set_defaults(fn=cmd_trecdl)
    s = sub.add_parser("qllm", help="local LLM decision teacher (Qwen3-14B): count distribution per pool (G3)")
    s.add_argument("splits", nargs="+"); s.add_argument("--pools-from", default="ettin-reranker-400m-v1-L512")
    s.add_argument("--shuffle", action="store_true", help="also score each pool with its passages shuffled")
    s.add_argument("--limit", type=int); s.set_defaults(fn=cmd_qllm)
    s = sub.add_parser("qexport", help="LLM-teacher pools with text for the Modal teachers (same pools as qllm)")
    s.add_argument("splits", nargs="+"); s.add_argument("--pools-from", default="ettin-reranker-400m-v1-L512")
    s.add_argument("--shuffle", nargs="*", default=[]); s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_qexport)
    s = sub.add_parser("qdense", help="main experiment: decision heads on dense TREC DL labels (DL22/23 fit, DL21 "
                       "selection, DL19/20 test) vs calibration and score-only controls; optional teacher rows")
    s.add_argument("backbone"); s.add_argument("--teachers", nargs="*", default=[]); s.set_defaults(fn=cmd_qdense)
    s = sub.add_parser("qdrank", help="candidate-aware ranking on dense graded TREC DL labels: two-backbone fusion "
                       "baselines (incl. per-query oracle) vs residual LambdaRank + grade heads")
    s.add_argument("a"); s.add_argument("b"); s.set_defaults(fn=cmd_qdrank)
    s = sub.add_parser("qapi", help="API decision teacher via OpenRouter (Jev / Gemini Decision 1): count + any per pool")
    s.add_argument("model", choices=["jev", "gemini"]); s.add_argument("splits", nargs="+")
    s.add_argument("--pools-from", default="ettin-reranker-400m-v1-L512"); s.add_argument("--limit", type=int)
    s.add_argument("--workers", type=int, default=8); s.set_defaults(fn=cmd_qapi)
    s = sub.add_parser("qlatency", help="per-query reranking latency at depth 20/50/100 + decision-head cost (G13/G14)")
    s.add_argument("--split", default="dl19"); s.set_defaults(fn=cmd_qlatency)
    s = sub.add_parser("qtrain", help="LayaRanker-Q training sample: N train58 queries x up to P pairs")
    s.add_argument("--n", type=int, default=12000); s.add_argument("--pairs", type=int, default=32)
    s.add_argument("--seed", type=int, default=13); s.add_argument("--name", default="qtrain", choices=("qtrain", "qtrain58", "qtrain100"))
    s.set_defaults(fn=cmd_qtrain)
    s = sub.add_parser("densemine", help="dense hard negatives: bi-encoder top-K over the course collection")
    s.add_argument("split", help="training candidates file under candidates/, e.g. train58")
    s.add_argument("--model", default="BAAI/bge-base-en-v1.5"); s.add_argument("--depth", type=int, default=100)
    s.add_argument("--limit-queries", type=int); s.add_argument("--limit-passages", type=int)
    s.set_defaults(fn=cmd_densemine)
    s = sub.add_parser("encode"); s.add_argument("splits", **splits_arg)
    s.add_argument("--limit", type=int, help="encode only the first N queries (smoke tests)")
    s.set_defaults(fn=cmd_encode)

    s = sub.add_parser("train")
    s.add_argument("variant", choices=("pointwise", "candidate", "ffn_control"))
    s.add_argument("--objective", choices=("bce", "ranknet", "rl"), default="bce")
    s.add_argument("--seed", type=int)
    s.add_argument("--steps", type=int)
    s.add_argument("--init", type=Path, help="continue from this checkpoint")
    s.add_argument("--freeze-projection", action="store_true")
    s.set_defaults(fn=cmd_train)

    s = sub.add_parser("finetune", help="LoRA on the backbone + head, trained end to end")
    s.add_argument("variant", choices=("pointwise", "candidate", "ffn_control"))
    s.add_argument("--seed", type=int); s.add_argument("--steps", type=int)
    s.add_argument("--max-train-queries", type=int)
    s.add_argument("--tag", help="output folder name under work/models/ (default ft-<variant>-s<seed>)")
    s.set_defaults(fn=cmd_finetune)

    s = sub.add_parser("predict"); s.add_argument("ckpt", type=Path); s.add_argument("splits", nargs="+")
    s.add_argument("--calibrator", type=Path); s.add_argument("--depth", type=int)
    s.set_defaults(fn=cmd_predict)

    s = sub.add_parser("calibrate"); s.add_argument("ckpt", type=Path)
    s.add_argument("--fit", required=True, help="split with judged pairs of both classes")
    s.add_argument("--apply", nargs="+", default=[])
    s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("evaluate"); s.add_argument("split"); s.add_argument("runs", nargs="+", type=Path)
    s.add_argument("--baseline", type=Path, help="run to compare the others against (paired bootstrap)")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("baseline"); s.add_argument("model", choices=("bge", "minilm"))
    s.add_argument("splits", nargs="+"); s.add_argument("--depth", type=int, default=100)
    s.add_argument("--limit", type=int); s.set_defaults(fn=cmd_baseline)

    s = sub.add_parser("live", help="end-to-end latency of a trained model, no feature cache")
    s.add_argument("ckpt", type=Path); s.add_argument("splits", nargs="+")
    s.add_argument("--depth", type=int, default=100); s.add_argument("--limit", type=int)
    s.set_defaults(fn=cmd_live)

    s = sub.add_parser("stability"); s.add_argument("ckpt", type=Path); s.add_argument("split")
    s.set_defaults(fn=cmd_stability)

    args = p.parse_args(argv)
    args.fn(load_config(args.config, args.overrides), args)


if __name__ == "__main__":
    main()
