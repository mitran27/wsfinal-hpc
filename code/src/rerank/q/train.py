"""Train, select and export LayaRanker-Q heads on a frozen reranker's feature cache (proposal sections 3-5).

Layout: work/q/<backbone tag>/<model tag>/{head.pt, meta.json, <split>.npz}
    labels-<variant>-s<seed>      stage 1, three variants x three seeds, lr chosen on seldev
    distill-s<seed>, cont-s<seed> stage 2 from labels-attn_hurdle, and its equally long labels-only continuation
    rlcd-s<seed>, rcont-s<seed>   stage 3 from the gate's choice, and its deterministic proper-score continuation
Selection: seldev query-macro passage Brier after the calib-fitted post-hoc intercepts (judged positives vs the rest of
the pool), decision F1 as the tiebreak; the untrained starting point is a candidate. Ranking is never touched: exports carry the raw r_i the frozen reranker produced.
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from rerank.config import Config
from rerank.q import decide
from rerank.q.head import ANCHOR, DECISION, INDEP, QHead, anchor_penalty, hurdle_terms, start_bias
from rerank.q.losses import brier_terms, objective, targets
from rerank.q.store import Cache, Pool, TrainSampler, write_json

SEEDS = (13, 14, 15, 16, 17)
LRS = (1e-4, 3e-4)
W_ANCHORS = (0.1, 1.0)          # attn_anchor_dec: strengths of the L2 pull back to the Platt start, chosen on seldev
W_ANCHOR = W_ANCHORS[-1]        # used when a run is not part of the sweep (continuations)
STEPS = {"labels": 3000, "distill": 2000, "cont": 2000, "rlcd": 1000, "rcont": 1000}
EVAL_AT = {50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000}   # dense early: CPU preflight overfit after ~100 steps
EVAL_EVERY = 0                                    # > 0 replaces EVAL_AT with a fixed interval (smoke runs)
WEIGHT_DECAY = 0.05
WINDOW = 32       # decision window: top rows by raw score the head reads at eval (= largest training pool)
TRAINER = 2      # 2: gradient-safe log1mexp (v1 heads went NaN within ~100 steps and kept their step-0 init); resume
                 # only reuses outputs written by the same trainer version
QUERIES_PER_STEP = 64
SIGMA, K_SAMPLES, KL_W = 0.15, 4, 0.1
EVAL_SPLITS = ("seldev", "calib", "val", "dev", "dl19", "dl20")
THRESH = {"dl19": 2, "dl20": 2}
# Training sample: qtrain (12k train58 queries, the default) or qtrain58 (all ~58k train58 queries, same 32 pairs per
# query; the data-size ablation). Non-default samples write to work/q/<backbone>+<sample>.
TRAIN = __import__("os").environ.get("RERANK_Q_TRAIN", "qtrain")
if __import__("os").environ.get("RERANK_Q_SMOKE"):          # CPU preflight: tiny runs, same code path
    SEEDS, LRS, EVAL_EVERY, QUERIES_PER_STEP = (13, 14), (1e-3,), 20, 16
    STEPS = {k: 40 for k in STEPS}


def qdir(cfg: Config, tag: str) -> Path:
    return cfg.work / "q" / (tag if TRAIN == "qtrain" else f"{tag}+{TRAIN}")


# ---------------------------------------------------------------- forward over pools
@torch.no_grad()
def head_outputs(head: QHead, cache: Cache, pools, device, bs: int = 128) -> dict:
    """Pool outputs on a pool's top-WINDOW rows by raw score (the head never trains on more than 32 candidates, and on
    CPU preflight a head read on 100-deep pools lost what it learned); z = alpha * r + beta then covers every row.
    Rankers move only window rows; grade logits outside the window are NaN (stored, never used)."""
    head.eval()
    z, sl, gl, re = [], [], [], []
    for i in range(0, len(pools), bs):
        chunk = pools[i:i + bs]
        wins = [np.sort(np.argsort(-cache.r[p.rows], kind="stable")[:WINDOW]) for p in chunk]
        b = cache.batch([Pool(p.qid, p.kind, p.rows[w]) for p, w in zip(chunk, wins)], device)
        o = head(b["feats"], b["r"], b["valid"], q=b.get("q"))
        alpha, beta = o["alpha"].float().cpu().numpy(), o["beta"].float().cpu().numpy()
        for j, (p, w) in enumerate(zip(chunk, wins)):
            m = len(w)
            r_all = cache.r[p.rows].astype(np.float32)
            if "r_eff" in o:
                r_all = r_all.copy()
                r_all[w] = o["r_eff"][j, :m].float().cpu().numpy()
                re.append(r_all)
            z.append((alpha[j] * r_all + beta[j]).astype(np.float32))
            if o.get("grade_logits") is not None:
                g = np.full((len(p.rows), 2), np.nan, np.float32)
                g[w] = o["grade_logits"][j, :m].float().cpu().numpy()
                gl.append(g)
        sl.append(o["set_logit"].float().cpu().numpy())
    return {"z": z, "set_logit": np.concatenate(sl), "glog": gl, "r_eff": re}


def to_export(cache: Cache, pools, outs: dict, meta: dict) -> decide.Export:
    offs = np.cumsum([0] + [len(p.rows) for p in pools])
    rows = np.concatenate([p.rows for p in pools])
    return decide.Export(meta, np.array([p.qid for p in pools]), np.array([p.kind for p in pools]), offs,
                         np.array(cache.pids)[rows],
                         np.concatenate(outs["r_eff"]) if outs.get("r_eff") else cache.r[rows],   # ranker: its own order
                         np.concatenate(outs["z"]),
                         cache.grades[rows], outs["set_logit"], np.concatenate(outs["glog"]) if outs["glog"] else None)


def save_export(ex: decide.Export, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrs = dict(meta=json.dumps(ex.meta), qid=ex.qid, kind=ex.kind, offs=ex.offs, pid=ex.pid, r=ex.r, z=ex.z,
                grade=ex.grade, set_logit=ex.set_logit)
    if ex.glog is not None:
        arrs["glog"] = ex.glog
    np.savez_compressed(path, **arrs)                    # pid strings compress ~10x; loads the same


def selection_score(head: QHead, seldev: Cache, device, hurdle: bool, calib: Cache | None = None) -> tuple:
    """(query-macro passage Brier, mean set F1 of the expected-utility policy) on seldev ordinary pools, after the
    post-hoc intercepts fitted on calib (weak negatives at 0.2 shift raw odds by design; the intercepts undo it)."""
    from rerank.decision import set_scores
    db = da = 0.0
    if calib is not None:
        cp = calib.eval_pools() + calib.counterfactual_pools(threshold=1)
        icp = decide.fit_intercepts(to_export(calib, cp, head_outputs(head, calib, cp, device), {}), hurdle)
        db, da = icp["delta_b"], icp["delta_a"]
    pools = seldev.eval_pools()
    ex = to_export(seldev, pools, head_outputs(head, seldev, pools, device), {})
    briers, f1s, rrs = [], [], []
    for i, sl in ex.pools():
        d = decide.decide_pool(ex, i, sl, hurdle, db, da, None)
        y = (ex.grade[sl] >= 1).astype(float)
        briers.append(float(np.mean((d["p"] - y) ** 2)))
        ret = list(d["order"][:d["k"]])
        f1s.append(set_scores(ret, set(np.flatnonzero(y)))["f1"])
        hit = np.flatnonzero(y[d["order"][:10]] > 0)
        rrs.append(1.0 / (hit[0] + 1) if len(hit) else 0.0)
    if getattr(head, "rank_out", None) is not None:              # rankers also report seldev MRR@10 (selection key)
        return float(np.mean(briers)), float(np.mean(f1s)), float(np.mean(rrs))
    return float(np.mean(briers)), float(np.mean(f1s))


def _nan_probe(head: QHead, batch: dict, out: dict, hurdle: bool, teacher: bool) -> dict:
    """Where a non-finite step came from: input/forward checks, then the backward op named by anomaly mode."""
    v = batch["valid"]
    info = {"feats_finite": bool(torch.isfinite(batch["feats"][v]).all()), "z_finite": bool(torch.isfinite(out["z"][v]).all()),
            "z_min": float(out["z"][v].min()), "z_max": float(out["z"][v].max()),
            "set_logit_range": [float(out["set_logit"].min()), float(out["set_logit"].max())],
            "alpha_max": float(out["alpha"].max())}
    with torch.no_grad():
        le = F.logsigmoid(-out["z"]).masked_fill(~v, 0.0).sum(1)
        info["log_empty_max"] = float(le.max())
    try:
        with torch.autograd.detect_anomaly(check_nan=True):
            o = head(batch["feats"], batch["r"], batch["valid"], q=batch.get("q"))
            l, _, _, _ = objective(o, batch, 1, hurdle, teacher=teacher)
            l.backward()
        info["anomaly"] = "none on replay (dropout differs)"
    except RuntimeError as e:
        info["anomaly"] = str(e).splitlines()[0][:240]
    head.zero_grad()
    return info


# ---------------------------------------------------------------- one training run
def run(head: QHead, train: Cache, seldev: Cache, device, mode: str, lr: float, seed: int, steps: int,
        extra: dict | None = None, ref: QHead | None = None, log=print, calib: Cache | None = None,
        select: bool = True, after0: bool = False) -> dict:
    """select=False keeps the last step (fixed-length runs compared with a matched continuation); after0 selects the
    best step after the start (teaching and its matched continuation: the start was already selected on seldev, so
    with the start eligible a continuation almost never beats it and the teacher's effect is never measured)."""
    torch.manual_seed(seed)
    sampler = TrainSampler(train, seed=seed)
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    hurdle = head.hurdle
    ranker = getattr(head, "rank_out", None) is not None
    sc0 = selection_score(head, seldev, device, hurdle, calib)              # the starting point is a candidate too
    br0, f10 = sc0[:2]
    decision = getattr(head, "variant", "") in DECISION
    key = ((lambda sc: (-round(sc[2], 6), round(sc[0], 6))) if ranker else
           (lambda sc: (-round(sc[1], 6), round(sc[0], 6))) if decision else (lambda sc: (round(sc[0], 6), -sc[1])))
    best = {"key": None if after0 else sc0, "state": copy.deepcopy(head.state_dict()), "step": 0}
    hist = [{"step": 0, "seldev_brier": br0, "seldev_f1": f10, **({"seldev_mrr10": sc0[2]} if ranker else {})}]
    log(json.dumps(hist[-1]))
    teacher = mode == "distill"                                            # a teacher only teaches decision behaviour
    skipped = 0                                                             # non-finite steps, never applied
    for step in range(1, steps + 1):
        head.train()
        batch = train.batch(sampler.pools(QUERIES_PER_STEP), device, extra)
        out = head(batch["feats"], batch["r"], batch["valid"], q=batch.get("q"))
        loss, logs, h, t = objective(out, batch, 1, hurdle, teacher=teacher)
        if getattr(head, "variant", "") in ANCHOR:
            pen = anchor_penalty(head)
            loss = loss + getattr(head, "w_anchor", W_ANCHOR) * pen
            logs["anchor"] = float(pen.detach())
        if mode in ("rlcd", "rcont"):
            tt_ = t                                               # rewards from the labels only
            if mode == "rcont":                                   # deterministic proper-score continuation
                loss = loss - brier_terms(h, tt_, batch["valid"]).mean()
            else:                                                 # RLCD: Gaussian policy on (beta, set logit)
                mu_b, mu_s = out["beta"], out["set_logit"]
                with torch.no_grad():
                    o0 = ref(batch["feats"], batch["r"], batch["valid"])
                rewards, logps = [], []
                for _ in range(K_SAMPLES):
                    eb = torch.randn_like(mu_b) * SIGMA
                    es = torch.randn_like(mu_s) * SIGMA
                    xb, xs = (mu_b + eb).detach(), (mu_s + es).detach()
                    with torch.no_grad():
                        z = out["alpha"].detach()[:, None] * batch["r"] + xb[:, None]
                        hh = hurdle_terms(z, xs if hurdle else None, batch["valid"])
                        rewards.append(brier_terms(hh, tt_, batch["valid"]))
                    logps.append(-((xb - mu_b) ** 2 + (xs - mu_s) ** 2) / (2 * SIGMA ** 2))
                R = torch.stack(rewards)                          # [K, B]
                base = (R.sum(0, keepdim=True) - R) / (K_SAMPLES - 1)  # leave-one-sample-out baseline
                rl = -((R - base).detach() * torch.stack(logps)).mean()
                kl = (((mu_b - o0["beta"]) ** 2 + (mu_s - o0["set_logit"]) ** 2) / (2 * SIGMA ** 2)).mean()
                loss = loss + rl + KL_W * kl
                logs.update(rl=float(rl), kl=float(kl), reward=float(R.mean()))
        opt.zero_grad()
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(gnorm)):            # safety net: never apply a NaN update
            opt.zero_grad()
            skipped += 1
            sched.step()
            if skipped <= 3 or skipped % 100 == 0:
                log(json.dumps({"step": step, "nonfinite_skipped": skipped, "loss": float(loss.detach()), **logs,
                                **(_nan_probe(head, batch, out, hurdle, teacher) if skipped <= 3 else {})}))
            continue
        opt.step()
        sched.step()
        if (step % EVAL_EVERY == 0 if EVAL_EVERY else step in EVAL_AT) or step == steps:
            sc = selection_score(head, seldev, device, hurdle, calib)
            hist.append({"step": step, "loss": float(loss.detach()), **logs, "nonfinite_skipped": skipped, "seldev_brier": sc[0], "seldev_f1": sc[1],
                         **({"seldev_mrr10": sc[2]} if ranker else {})})
            log(json.dumps(hist[-1]))
            if best["key"] is None or key(sc) < key(best["key"]) or not select:
                best = {"key": sc, "state": copy.deepcopy(head.state_dict()), "step": step}
    if best["key"] is None:                                                 # no evaluation after the start
        best["key"] = sc0
    head.load_state_dict(best["state"])
    return {"seldev_brier": best["key"][0], "seldev_f1": best["key"][1], "best_step": best["step"], "history": hist,
            "nonfinite_steps": skipped,
            **({"seldev_mrr10": best["key"][2]} if ranker else {})}


# ---------------------------------------------------------------- init, export
def global_platt(train: Cache) -> tuple[float, float]:
    y = (train.grades >= 1).astype(float)
    return decide.fit_platt_raw(train.r, y)


def new_head(train: Cache, variant: str, seed: int, init: dict) -> QHead:
    torch.manual_seed(seed)
    h = QHead(train.dim, variant)
    h.init_from(init["alpha0"], init["beta0"], init["pool_rate"], init["r_mean"], init["r_std"])
    return h


def export_all(cfg: Config, tag: str, model_tag: str, head: QHead, caches: dict, device, meta: dict) -> None:
    out = qdir(cfg, tag) / model_tag
    meta = meta | {"trainer": TRAINER}
    for split, cache in caches.items():
        if split == "qtrain":
            continue
        pools = cache.eval_pools()
        if split == "calib":
            pools += cache.counterfactual_pools(threshold=1)
        if split in ("dl19", "dl20"):
            pools += cache.dl_subpools(threshold=2)
        ex = to_export(cache, pools, head_outputs(head, cache, pools, device), meta | {"split": split})
        save_export(ex, out / f"{split}.npz")
    torch.save({"state_dict": head.state_dict(), "variant": head.variant, "in_dim": caches["qtrain"].dim}, out / "head.pt")
    write_json(out / "meta.json", meta)


TEACH = "decision-behaviour"    # what a teacher teaches (losses.behaviour_loss); heads taught otherwise are retrained
SEL_DEC = "best step after the start"   # decision-head teaching and its control (run(after0=True)); older runs are redone


def _finished(cfg: Config, tag: str, mt: str, caches: dict, teach: str | None = None) -> dict | None:
    """Meta of a model already trained and exported by an earlier (interrupted) run of the same stage, else None.
    teach: the model must have been taught that way (teacher-taught heads and heads started from them)."""
    d = qdir(cfg, tag) / mt
    need = [d / "meta.json", d / "head.pt"] + [d / f"{s}.npz" for s in caches if s != "qtrain"]
    if all(f.exists() for f in need):
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("trainer") == TRAINER and (teach is None or meta.get("teach") == teach):
            print(f"[{tag} {mt}] already done, skipping (resume)", flush=True)
            return meta
        if meta.get("trainer") == TRAINER:
            print(f"[{tag} {mt}] taught the old way ({meta.get('teach', 'passage targets')}), retraining", flush=True)
            return None
        print(f"[{tag} {mt}] written by trainer v{meta.get('trainer', 1)}, retraining with v{TRAINER}", flush=True)
    return None


def load_caches(cfg: Config, tag: str, device) -> dict:
    root = cfg.work / "features" / tag
    caches = {}
    for s in (TRAIN,) + EVAL_SPLITS:
        if (root / s / "scores.npy").exists():
            caches["qtrain" if s == TRAIN else s] = Cache(root / s, device if s == TRAIN else None)
    from rerank.q import qfeat                                           # query-conditioning ablation (if built)
    for s, c in caches.items():
        c.qf = qfeat.load(cfg, TRAIN if s == "qtrain" else s)
    missing = [s for s in ("qtrain", "seldev", "calib") if s not in caches]
    if missing:
        raise FileNotFoundError(f"{root}: missing cached splits {[TRAIN if m == 'qtrain' else m for m in missing]}")
    return caches


# ---------------------------------------------------------------- stages
def stage_labels(cfg: Config, tag: str, device, variants=("attn_hurdle", "attn_indep", "ffn_hurdle", "ffn_indep", "attn_indep_dec", "attn_indep_dec_xl", "attn_rank_rcr", "attn_hurdle_b2",
                                                         "attn_hurdle_score", "attn_rank", "attn_anchor_dec")) -> dict:
    caches = load_caches(cfg, tag, device)
    tr = caches["qtrain"]
    a0, b0 = global_platt(tr)
    pool_rate = float(np.mean([(tr.grades[rows] >= 1).any() for rows in tr.by_qid.values()]))
    init = {"alpha0": a0, "beta0": b0, "pool_rate": pool_rate, "r_mean": float(tr.r.mean()), "r_std": float(tr.r.std())}
    write_json(qdir(cfg, tag) / "init.json", init)
    summary = {}
    only = [x for x in __import__("os").environ.get("RERANK_Q_VARIANTS", "").split(",") if x]   # e.g. long qtrain58
    from rerank.q.head import QCOND                                      # query-conditioned arms: only when asked for
    variants = tuple(variants) + tuple(v for v in only if v in QCOND and v not in variants)
    if any(v in QCOND for v in only) and any(c.qf is None for c in caches.values()):
        raise FileNotFoundError("query-conditioned arms need rerank.q.qfeat for every split (rerank qfeat)")
    for v in variants:                                                   # retrains: train only these arms, keep the rest
        for seed in SEEDS:
            done = _finished(cfg, tag, f"labels-{v}-s{seed}", caches)
            if done is not None:
                summary[done["model"]] = done
                continue
            if only and v not in only:
                continue
            best = None
            for lr, wa in [(lr, wa) for lr in LRS for wa in (W_ANCHORS if v in ANCHOR else (None,))]:
                head = new_head(tr, v, seed, init).to(device)
                if wa is not None:
                    head.w_anchor = wa
                res = run(head, tr, caches["seldev"], device, "labels", lr, seed, STEPS["labels"], calib=caches["calib"],
                          log=lambda s: print(f"[{tag} labels-{v}-s{seed} lr={lr}{'' if wa is None else f' anchor={wa}'}] {s}",
                                              flush=True))
                res["w_anchor"] = wa
                key = ((-round(res["seldev_mrr10"], 6), round(res["seldev_brier"], 6)) if "seldev_mrr10" in res
                       else (-round(res["seldev_f1"], 6), round(res["seldev_brier"], 6)) if v in DECISION
                       else (round(res["seldev_brier"], 6), -res["seldev_f1"]))
                if best is None or key < best[0]:
                    best = (key, lr, res, copy.deepcopy(head.state_dict()))
            _, lr, res, state = best
            head = new_head(tr, v, seed, init).to(device)
            head.load_state_dict(state)
            mt = f"labels-{v}-s{seed}"
            meta = {"backbone": tag, "model": mt, "variant": v, "hurdle": v not in INDEP, "seed": seed, "lr": lr,
                    "stage": "labels", **{k: res[k] for k in ("seldev_brier", "seldev_f1", "best_step", "seldev_mrr10", "nonfinite_steps") if k in res},
                    **({"w_anchor": res["w_anchor"]} if res.get("w_anchor") is not None else {})}
            export_all(cfg, tag, mt, head, caches, device, meta)
            write_json(qdir(cfg, tag) / mt / "history.json", res["history"])
            summary[mt] = meta
    write_json(qdir(cfg, tag) / "labels_summary.json", summary)
    return summary


def _load_head(cfg, tag, mt, train, device) -> tuple[QHead, dict]:
    ck = torch.load(qdir(cfg, tag) / mt / "head.pt", map_location="cpu")
    h = QHead(ck["in_dim"], ck["variant"])
    h.load_state_dict(ck["state_dict"])
    meta = json.loads((qdir(cfg, tag) / mt / "meta.json").read_text())
    if ck["variant"] in ANCHOR:                     # continued anchored head: same anchor (Platt start) and strength
        init = json.loads((qdir(cfg, tag) / "init.json").read_text())
        h.bias0.copy_(start_bias(init["alpha0"], init["beta0"], init["pool_rate"]))
        h.w_anchor = meta.get("w_anchor", W_ANCHOR)
    if meta.get("trainer") != TRAINER:
        raise RuntimeError(f"{tag}/{mt} was trained by trainer v{meta.get('trainer', 1)}; rerun the heads stage first")
    return h.to(device), meta


def _gate(new: list[dict], base: list[dict], tol_brier: float = 0.0005, tol_f1: float = 0.002) -> dict:
    nb, bb = np.mean([m["seldev_brier"] for m in new]), np.mean([m["seldev_brier"] for m in base])
    nf, bf = np.mean([m["seldev_f1"] for m in new]), np.mean([m["seldev_f1"] for m in base])
    passed = bool((nb < bb and nf >= bf - tol_f1) or (nf > bf and nb <= bb + tol_brier))
    return {"brier_new": nb, "brier_base": bb, "f1_new": nf, "f1_base": bf, "pass": passed}


def stage_extensions(cfg: Config, tag: str, device) -> dict:
    """Laya teaching decision behaviour (losses.behaviour_loss) vs continuation, then RLCD (rewards from the labels) vs
    continuation, all from labels-attn_hurdle per seed; then the same teaching vs continuation for the decision head."""
    from rerank.q import teachers as T
    caches = load_caches(cfg, tag, device)
    tr = caches["qtrain"]
    tgt = T.targets(cfg, TRAIN)
    extra = None
    if tgt is not None:
        if list(tgt["pid"]) != list(tr.pids):
            raise ValueError("teacher rows do not line up with the qtrain cache")
        extra = {"t_rel": tgt["t_rel"], "t_grade": tgt["t_grade"]}
    report = {"teachers": tgt["teachers"] if tgt else []}
    metas = {"distill": [], "cont": []}
    for seed in SEEDS:
        for mode in (["distill"] if extra is not None else []) + ["cont"]:
            done = _finished(cfg, tag, f"{mode}-s{seed}", caches, TEACH if mode == "distill" else None)
            if done is not None:
                metas[mode].append(done)
                continue
            head, m0 = _load_head(cfg, tag, f"labels-attn_hurdle-s{seed}", tr, device)
            res = run(head, tr, caches["seldev"], device, "distill" if mode == "distill" else "labels", m0["lr"], seed,
                      STEPS[mode], extra if mode == "distill" else None, calib=caches["calib"],
                      log=lambda s: print(f"[{tag} {mode}-s{seed}] {s}", flush=True))
            mt = f"{mode}-s{seed}"
            meta = {"backbone": tag, "model": mt, "variant": "attn_hurdle", "hurdle": True, "seed": seed, "lr": m0["lr"],
                    "stage": mode, "start": f"labels-attn_hurdle-s{seed}", "teachers": report["teachers"],
                    **({"teach": TEACH} if mode == "distill" else {}),
                    **{k: res[k] for k in ("seldev_brier", "seldev_f1", "best_step", "nonfinite_steps")}}
            export_all(cfg, tag, mt, head, caches, device, meta)
            metas[mode].append(meta)
    gate = _gate(metas["distill"], metas["cont"]) if metas["distill"] else {"pass": False, "reason": "no eligible teacher"}
    report["distill_gate"] = gate
    start = "distill" if gate["pass"] else "labels-attn_hurdle"
    report["rlcd_start"] = start
    metas.update(rlcd=[], rcont=[])
    for seed in SEEDS:
        for mode in ("rlcd", "rcont"):
            done = _finished(cfg, tag, f"{mode}-s{seed}", caches, TEACH if start == "distill" else None)
            if done is not None and done.get("start") == (f"distill-s{seed}" if start == "distill" else f"labels-attn_hurdle-s{seed}"):
                metas[mode].append(done)
                continue
            mt0 = f"distill-s{seed}" if start == "distill" else f"labels-attn_hurdle-s{seed}"
            head, m0 = _load_head(cfg, tag, mt0, tr, device)
            ref = copy.deepcopy(head).eval()
            for p in ref.parameters():
                p.requires_grad_(False)
            res = run(head, tr, caches["seldev"], device, mode, m0["lr"], seed, STEPS[mode], None, ref=ref, calib=caches["calib"],
                      log=lambda s: print(f"[{tag} {mode}-s{seed}] {s}", flush=True))
            mt = f"{mode}-s{seed}"
            meta = {"backbone": tag, "model": mt, "variant": "attn_hurdle", "hurdle": True, "seed": seed, "lr": m0["lr"],
                    "stage": mode, "start": mt0, "sigma": SIGMA, "samples": K_SAMPLES, "kl": KL_W,
                    **({"teach": TEACH} if start == "distill" else {}),
                    **{k: res[k] for k in ("seldev_brier", "seldev_f1", "best_step", "nonfinite_steps")}}
            export_all(cfg, tag, mt, head, caches, device, meta)
            metas[mode].append(meta)
    report["rlcd_gate"] = _gate(metas["rlcd"], metas["rcont"])
    _dec_distillation(cfg, tag, device, caches, report, extra)
    _vote_ranking(cfg, tag, device, caches, report)
    write_json(qdir(cfg, tag) / "extensions.json", report)
    return report


def _vote_targets(cfg: Config, pids: list) -> dict | None:
    """The screened rerankers' vote on every training row: mean of their calib-standardised scores (from the
    reranker-teacher files, rr-<tag>/<split>.npz, p = sigmoid of the standardised score). None with fewer than 2."""
    from rerank.q import teachers as T
    zs, used, ref = [], [], np.asarray(pids)
    for t in T.RR_POOL:
        f = cfg.work / "teachers" / f"{T.RR}{t}" / f"{TRAIN}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        if not np.array_equal(d["pid"], ref):
            print(f"vote: {t} rows differ from the {TRAIN} cache, left out", flush=True)
            continue
        zs.append(T._logit(d["p_rel"]))
        used.append(t)
    return {"t_vote": np.mean(zs, 0).astype(np.float32), "voters": used} if len(zs) >= 2 else None


VOTE = __import__("os").environ.get("RERANK_Q_VOTE", "0") == "1"
VOTE_OFF = ("not run: ranking by the six rerankers' vote lost to Ettin-400m alone on seldev MRR@10 (0.661 vs 0.670) "
            "and dev (0.649 vs 0.656) in the CPU probe on frozen scores; RERANK_Q_VOTE=1 runs it")


def _vote_ranking(cfg: Config, tag: str, device, caches: dict, report: dict) -> None:
    """Ranking learnt from the labels and from the rerankers' vote: each labels-attn_rank_rcr seed continues with the
    vote as a listwise teacher (vote_rank) against the same steps without it (cont_rank). Both keep their last step
    (fixed length, no selection), so the comparison isolates the teacher. Off unless RERANK_Q_VOTE=1 (VOTE_OFF says
    why); the labels-trained candidate-aware rankers (attn_rank, attn_rank_rcr; on the stack a learnt fusion of both
    rerankers) remain the data-driven ranking test."""
    if not VOTE:
        report["vote_rank"] = VOTE_OFF
        return
    tr = caches["qtrain"]
    vt = _vote_targets(cfg, tr.pids)
    report["voters"] = vt["voters"] if vt else []
    metas = {"vote_rank": [], "cont_rank": []}
    for seed in SEEDS if vt else ():
        mt0 = f"labels-attn_rank_rcr-s{seed}"
        if not (qdir(cfg, tag) / mt0 / "head.pt").exists():
            continue
        for mode in ("vote_rank", "cont_rank"):
            mt, want = f"{mode}-s{seed}", (vt["voters"] if mode == "vote_rank" else [])
            done = _finished(cfg, tag, mt, caches)
            if done is not None and done.get("voters", []) == want:
                metas[mode].append(done)
                continue
            head, m0 = _load_head(cfg, tag, mt0, tr, device)
            res = run(head, tr, caches["seldev"], device, "labels", m0["lr"], seed, STEPS["distill"],
                      {"t_vote": vt["t_vote"]} if mode == "vote_rank" else None, calib=caches["calib"], select=False,
                      log=lambda s, mt=mt: print(f"[{tag} {mt}] {s}", flush=True))
            meta = {"backbone": tag, "model": mt, "variant": m0["variant"], "hurdle": m0["hurdle"], "seed": seed,
                    "lr": m0["lr"], "stage": mode, "start": mt0, "voters": want, "selection": "last step",
                    **{k: res[k] for k in ("seldev_brier", "seldev_f1", "seldev_mrr10", "best_step", "nonfinite_steps")
                       if k in res}}
            export_all(cfg, tag, mt, head, caches, device, meta)
            metas[mode].append(meta)
    if metas["vote_rank"] and metas["cont_rank"]:
        report["vote_rank"] = {m: float(np.mean([x.get("seldev_mrr10", np.nan) for x in metas[m]])) for m in metas}


FINAL = "attn_anchor_dec"       # the final architecture's head: anchored decision head (phase 2: on TREC DL it beat
                                # attn_indep_dec on expected-F1 and Brier on every backbone tested, and on seldev Brier on all
                                # nine; the width-512 head lost on the stack), taught on every backbone, folders <mode>-anc-s*
XL = "attn_indep_dec_xl"        # width 512, 2 blocks: taught by Laya on stacked backbones (folders <mode>-xl-s*; A14)


def _dec_distillation(cfg: Config, tag: str, device, caches: dict, report: dict, extra: dict | None) -> None:
    """Calibration teaching for the decision head: continue each labels-attn_indep_dec seed with a teacher, against the
    same steps without one (cont_dec, the matched control):
      distill_dec  the eligible Laya teachers' decision behaviour: answer or abstain, how many passages are relevant,
                   where to cut the ranked list (losses.behaviour_loss; no passage-level relevance targets)
      distill_rr   the same behaviour taught by the other screened rerankers (their calibrated probabilities, averaged)
    The final architecture's head (FINAL, the anchored decision head) gets the same teachers and control on every backbone
    (folders distill_dec-anc-s*, distill_rr-anc-s*, cont_dec-anc-s*); on a stacked backbone the width-512 head (XL) is
    also taught by Laya (distill_dec-xl-s*, cont_dec-xl-s*). The rerankers stay the backbones; a student never
    learns from its own reranker(s)."""
    from rerank.q import stack
    from rerank.q import teachers as T
    tr = caches["qtrain"]
    own = stack.parts(cfg, tag) or (tag.split("+")[0],)
    rr = T.targets(cfg, TRAIN, family="rr", exclude=tuple(f"{T.RR}{t}" for t in own))
    if rr is not None and list(rr["pid"]) != list(tr.pids):        # a data condition, reported rather than failing
        print("reranker-teacher rows do not line up with the qtrain cache: distill_rr skipped", flush=True)
        rr = None
    report["rr_teachers"] = rr["teachers"] if rr else []
    teach = {}
    if extra is not None:
        teach["distill_dec"] = (extra, report["teachers"])
    if rr is not None:
        teach["distill_rr"] = ({"t_rel": rr["t_rel"], "t_grade": rr["t_grade"]}, rr["teachers"])
    plans = [("attn_indep_dec", "", list(teach)), (FINAL, "-anc", list(teach))]
    if stack.parts(cfg, tag) and "distill_dec" in teach:
        plans.append((XL, "-xl", ["distill_dec"]))
    for v, suf, modes in plans:
        metas = {m: [] for m in modes + ["cont_dec"]}
        for seed in SEEDS if modes else ():
            mt0 = f"labels-{v}-s{seed}"
            if not (qdir(cfg, tag) / mt0 / "head.pt").exists():
                continue
            for mode in modes + ["cont_dec"]:
                ex, want = teach.get(mode, (None, []))
                mt = f"{mode}{suf}-s{seed}"
                done = _finished(cfg, tag, mt, caches, TEACH if ex is not None else None)
                if done is not None and done.get("selection") != SEL_DEC:
                    print(f"[{tag} {mt}] selected with the start eligible, retraining (best step after the start)", flush=True)
                    done = None
                if done is not None and done.get("teachers", []) == want:
                    metas[mode].append(done)
                    continue
                head, m0 = _load_head(cfg, tag, mt0, tr, device)
                res = run(head, tr, caches["seldev"], device, "distill" if ex is not None else "labels", m0["lr"], seed,
                          STEPS["distill"], ex, calib=caches["calib"], after0=True,
                          log=lambda s, mt=mt: print(f"[{tag} {mt}] {s}", flush=True))
                meta = {"backbone": tag, "model": mt, "variant": v, "hurdle": False, "seed": seed,
                        "lr": m0["lr"], "stage": mode, "start": mt0, "teachers": want, "selection": SEL_DEC,
                        **({"teach": TEACH} if ex is not None else {}),
                        **{k: res[k] for k in ("seldev_brier", "seldev_f1", "best_step", "nonfinite_steps")}}
                export_all(cfg, tag, mt, head, caches, device, meta)
                metas[mode].append(meta)
        for mode, key in (("distill_dec", "dec_distill_gate"), ("distill_rr", "rr_distill_gate")):
            if v != "attn_indep_dec" and mode not in modes:
                continue
            report[key + suf.replace("-", "_")] = (
                _gate(metas[mode], metas["cont_dec"]) if metas.get(mode) else
                {"pass": False, "reason": "no eligible teacher" if mode not in teach else f"no labels-{v} heads"})


def pick_backbone(cfg: Config) -> dict:
    """Stage 0 screen: raw seldev MRR@10 of every cached frozen reranker; highest wins (throughput recorded)."""
    from rerank.data import io
    from rerank.data.splits import split_spec
    from rerank.eval import metrics
    spec = split_spec(cfg, "seldev")
    qrels = spec.qrels()
    out = {}
    for d in sorted((cfg.work / "features").glob("*/seldev/scores.npy")):
        tag = d.parent.parent.name
        run_path = cfg.runs_dir / f"raw-{tag}.seldev.run"
        if not run_path.exists():
            continue
        pq = metrics.per_query(io.read_run(run_path), qrels, spec.threshold)
        meta = json.loads((d.parent / "meta.json").read_text())
        out[tag] = {"mrr@10": float(np.mean([v["mrr@10"] for v in pq.values()])), "queries": len(pq),
                    "pairs_per_second": round(meta["pairs"] / max(meta["seconds"], 1e-9), 1),
                    "has_qtrain": (d.parent.parent / "qtrain" / "scores.npy").exists()}
    ready = {k: v for k, v in out.items() if v["has_qtrain"]}
    pick = max(ready, key=lambda k: (ready[k]["mrr@10"], ready[k]["pairs_per_second"])) if ready else None
    res = {"backbones": out, "pick": pick}
    write_json(cfg.work / "q" / "pick.json", res)
    return res
