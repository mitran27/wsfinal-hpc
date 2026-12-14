"""API decision teachers (nextplan L2): Jev (typesafe/jev-1.14) and Gemini Decision 1 (google/gemini-decision-1)
through OpenRouter's Decisions API. Approved by the team on 14 Dec 2026; sends query + passage text to OpenRouter
and the model's provider, with provider.data_collection = "deny" (no provider that stores or trains on prompts).

One request per pool, the same pools as the local LLM teacher (llmteach.pools_for: the student's view, top 32 by the
backbone's raw score, best first). Two pool-level questions only -- decision behaviour, never relevance or order:
    any:   "Does any passage answer the query?"                       (noul -> P(yes))
    count: "How many passages answer the query?" 0..8 or 9 = nine+     (choice -> distribution over 10 counts)
Output work/teachers/<name>/<split>.npz in the local teacher's format (qid, offs, pid, probs [pools, 10], meta) plus
p_any [pools]; a refusal or failed pool is NaN. Every answer is appended to <split>.jsonl first, so a rerun resumes.
The key is read from OPENROUTER_API_KEY and never printed; spending stops at RERANK_API_MAX_USD (default 18) of the
`usage.cost` OpenRouter reports, summed over every split and model in work/teachers/api_spend.json.
"""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rerank.config import Config
from rerank.data import io
from rerank.data.extra import collection_path
from rerank.data.splits import split_spec
from rerank.q.llmteach import pools_for

URL = "https://openrouter.ai/api/alpha/decisions"
MODELS = {"jev": "typesafe/jev-1.14", "gemini": "google/gemini-decision-1"}
PROMPT_VERSION = 1
PASSAGE_CHARS = 1200                                 # ~200 tokens, as the local teacher
COUNTS = [f"c{k}" for k in range(10)]
QUESTIONS = {
    "any": {"type": "noul", "instructions": "Does at least one of the passages contain an answer to the query?"},
    "count": {"type": "choice", "instructions": "How many of the passages contain an answer to the query?",
              "criteria": {f"c{k}": (f"{k} passages" if k < 9 else "9 or more passages") for k in range(10)}},
}


class Budget:
    def __init__(self, path, cap: float) -> None:
        self.path, self.cap, self.lock = path, cap, threading.Lock()
        self.spent = json.loads(path.read_text())["usd"] if path.exists() else 0.0

    def add(self, usd: float) -> None:
        with self.lock:
            self.spent += usd
            self.path.write_text(json.dumps({"usd": round(self.spent, 6)}))

    def over(self) -> bool:
        return self.spent >= self.cap


def _ask(key: str, model: str, state: str) -> dict:
    body = json.dumps({"model": model, "state": state, "questions": QUESTIONS,
                       "provider": {"data_collection": "deny"}}).encode()
    req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode(errors="replace")
            if e.code in (429, 500, 502, 503, 524, 529) and attempt < 5:
                time.sleep(5 * 2 ** attempt); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt < 5:
                time.sleep(5 * 2 ** attempt); continue
            raise
    raise RuntimeError("unreachable")


def _parse(resp: dict) -> tuple[list[float] | None, float | None]:
    a = resp.get("answers", {})
    c, y = a.get("count", {}), a.get("any", {})
    probs = None
    if c.get("type") == "choice" and isinstance(c.get("probabilities"), dict):
        v = np.array([float(c["probabilities"].get(k, 0.0)) for k in COUNTS])
        if v.sum() > 0:
            probs = (v / v.sum()).tolist()
    p_any = float(y["noul"]) if y.get("type") == "noul" and "noul" in y else None
    return probs, p_any


def score_split(cfg: Config, which: str, split: str, backbone_tag: str, limit: int | None = None,
                workers: int = 8) -> dict:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("set OPENROUTER_API_KEY in this shell first (it is never printed)")
    model, name = MODELS[which], which
    out_dir = cfg.work / "teachers" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    budget = Budget(cfg.work / "teachers" / "api_spend.json", float(os.environ.get("RERANK_API_MAX_USD", "18")))
    pools = pools_for(cfg, split, backbone_tag, limit)
    spec = split_spec(cfg, split)
    queries = spec.queries()
    text = io.load_collection(collection_path(cfg, split), {p for _, ps in pools for p in ps})
    tag = split + (f"-n{limit}" if limit else "")
    log = out_dir / f"{tag}.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line); done[r["qid"]] = r
    todo = [(q, ps) for q, ps in pools if q not in done]
    lock, start, stats = threading.Lock(), time.time(), {"calls": 0, "refusals": 0, "errors": 0}

    def one(item):
        q, ps = item
        if budget.over():
            return
        state = f"Query: {queries[q]}\n\nPassages:\n" + "\n".join(
            f"[{k}] {text[p][:PASSAGE_CHARS]}" for k, p in enumerate(ps, 1))
        try:
            resp = _ask(key, model, state)
        except Exception as e:                        # noqa: BLE001 -- a failed pool stays missing (rerun retries)
            with lock:
                stats["errors"] += 1
                if stats["errors"] <= 3:
                    print(f"[{name} {tag}] {q}: {str(e)[:200]}", flush=True)
            return
        probs, p_any = _parse(resp)
        u = resp.get("usage", {})
        budget.add(float(u.get("cost") or 0.0))
        rec = {"qid": q, "probs": probs, "p_any": p_any, "in_tokens": u.get("input_tokens"),
               "cost": u.get("cost"), "model": resp.get("model"), "provider": resp.get("provider")}
        with lock:
            stats["calls"] += 1; stats["refusals"] += probs is None
            done[q] = rec
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if stats["calls"] % 200 == 0:
                print(f"[{name} {tag}] {len(done):,}/{len(pools):,} pools, ${budget.spent:.2f} spent "
                      f"({time.time() - start:.0f}s)", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    probs = np.full((len(pools), 10), np.nan, np.float32)
    p_any = np.full(len(pools), np.nan, np.float32)
    for i, (q, _) in enumerate(pools):
        r = done.get(q)
        if r and r["probs"] is not None:
            probs[i] = r["probs"]
        if r and r["p_any"] is not None:
            p_any[i] = r["p_any"]
    ok = ~np.isnan(probs[:, 0])
    served = sorted({r.get("model") or "?" for r in done.values()})
    meta = {"model": model, "served_as": served, "prompt_version": PROMPT_VERSION, "passage_chars": PASSAGE_CHARS,
            "pools_from": backbone_tag, "split": split, "pools": len(pools), "answered": int(ok.sum()),
            "valid_fraction": round(float(ok.mean()), 4), "errors_this_run": stats["errors"],
            "usd_total_all_api_runs": round(budget.spent, 4), "stopped_by_budget": budget.over(),
            "input_tokens": int(sum(r.get("in_tokens") or 0 for r in done.values())),
            "usd_this_split": round(sum(float(r.get("cost") or 0) for r in done.values()), 4)}
    offs = np.cumsum([0] + [len(p) for _, p in pools])
    np.savez_compressed(out_dir / f"{tag}.npz", meta=json.dumps(meta), qid=np.array([q for q, _ in pools]), offs=offs,
                        pid=np.array([p for _, ps in pools for p in ps]), probs=probs, p_any=p_any)
    qrels, thr = spec.qrels(), spec.threshold
    if qrels and ok.any():
        n_rel = np.array([sum(qrels.get(q, {}).get(p, 0) >= thr for p in ps) for q, ps in pools], float)[ok]
        exp = probs[ok] @ np.arange(10)
        meta["count_mae_vs_judged"] = round(float(np.mean(np.abs(exp - np.minimum(n_rel, 9)))), 3)
        meta["answerability_brier"] = round(float(np.mean(((1 - probs[ok, 0]) - (n_rel > 0)) ** 2)), 4)
        a = p_any[ok]; m = ~np.isnan(a)
        if m.any():
            meta["any_brier"] = round(float(np.mean((a[m] - (n_rel[m] > 0)) ** 2)), 4)
        meta["mean_expected_count"], meta["mean_judged_count"] = round(float(exp.mean()), 2), round(float(n_rel.mean()), 2)
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, indent=2))
    return meta
