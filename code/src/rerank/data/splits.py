"""Query splits.

Model fitting, model selection and calibration use disjoint subsets of MS MARCO
*training* queries. The course dev set and TREC DL 2019/2020 are held out for
reporting only. Training-pool queries are restricted to those whose judged
positive exists in the 1M-passage corpus, and any query whose id or normalized
text appears in a held-out set is removed.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from rerank.config import Config
from rerank.data import io

TRAIN_POOL = ("train", "val", "calib")
HELD_OUT = ("dev", "dl19", "dl20")
ALL_SPLITS = TRAIN_POOL + HELD_OUT


@dataclass(frozen=True)
class SplitSpec:
    """Where one split's queries and judgments live, and its relevance threshold."""

    name: str
    queries_path: Path
    qrels_path: Path
    threshold: int                 # grade at or above which a passage counts as relevant
    qids_path: Path | None = None  # restricts the query file; None means "the qrels queries"

    def qids(self) -> list[str]:
        if self.qids_path is not None:
            return io.read_qids(self.qids_path)
        return sorted(_qrels(self.qrels_path), key=io.qid_sort_key)

    def queries(self) -> dict[str, str]:
        wanted = self.qids()
        text = io.load_queries(self.queries_path, set(wanted))
        return {q: text[q] for q in wanted if q in text}

    def qrels(self) -> dict[str, dict[str, int]]:
        qrels = _qrels(self.qrels_path)
        if self.qids_path is None:
            return qrels
        return {q: qrels[q] for q in self.qids() if q in qrels}


@cache
def _qrels(path: Path) -> dict[str, dict[str, int]]:
    return io.load_qrels(path)


def split_spec(cfg: Config, name: str) -> SplitSpec:
    d = cfg.data
    if name in ("train58", "train500", "qtrain", "qtrain58", "qtrain100"):     # training-query pools named by their qids file
        return SplitSpec(name, d.queries_train, d.qrels_train, 1, cfg.splits_dir / f"{name}.qids")
    if name in TRAIN_POOL:
        return SplitSpec(name, d.queries_train, d.qrels_train, 1, cfg.splits_dir / f"{name}.qids")
    if name == "seldev":       # selection: MS MARCO dev queries no backbone has trained on (see build_seldev)
        return SplitSpec(name, d.queries_dev, d.qrels_dev_full, 1, cfg.splits_dir / "seldev.qids")
    if name == "dev":
        return SplitSpec(name, d.queries_dev, d.qrels_dev, 1)
    if name == "dl19":
        return SplitSpec(name, d.queries_trec, d.qrels_dl19, 2)   # TREC DL: grades 2-3 relevant
    if name == "dl20":
        return SplitSpec(name, d.queries_trec, d.qrels_dl20, 2)
    if name in ("dl21", "dl22", "dl23"):                         # TREC DL 2021-23, MS MARCO v2 (data/trecdl.py)
        from rerank.data.trecdl import split_dir
        x = split_dir(cfg, name)
        return SplitSpec(name, x / "queries.tsv", x / "qrels.tsv", 2, x / "qids.txt")
    from rerank.data import extra                               # transfer / candidate-pool variants (eval only)
    if extra.is_external(name):
        x = extra.external_dir(cfg, name)
        return SplitSpec(name, x / "queries.tsv", x / "qrels.tsv", 1)
    if extra.base_split(name) != name:
        from dataclasses import replace
        return replace(split_spec(cfg, extra.base_split(name)), name=name)
    raise ValueError(f"unknown split {name!r}; expected one of {ALL_SPLITS}")


def normalize(text: str) -> str:
    from rerank.data.bm25 import tokenize
    return " ".join(tokenize(text))


def build_splits(cfg: Config) -> dict:
    corpus = io.collection_ids(cfg.data.collection)
    qrels = io.load_qrels(cfg.data.qrels_train)
    queries = io.load_queries(cfg.data.queries_train, set(qrels))

    held_ids: set[str] = set()
    held_text: set[str] = set()
    for name in HELD_OUT:
        spec = split_spec(cfg, name)
        held = spec.queries()
        held_ids |= set(held)
        held_text |= {normalize(t) for t in held.values()}

    stats = {"train_queries_with_qrels": len(qrels), "missing_text": 0,
             "no_positive_in_corpus": 0, "overlap_id": 0, "overlap_text": 0}
    eligible = []
    for qid in sorted(qrels, key=io.qid_sort_key):
        if qid not in queries:
            stats["missing_text"] += 1
        elif not any(g >= 1 and pid in corpus for pid, g in qrels[qid].items()):
            stats["no_positive_in_corpus"] += 1
        elif qid in held_ids:
            stats["overlap_id"] += 1
        elif normalize(queries[qid]) in held_text:
            stats["overlap_text"] += 1
        else:
            eligible.append(qid)
    stats["eligible"] = len(eligible)

    s = cfg.splits
    need = s.train_queries + s.val_queries + s.calib_queries
    if len(eligible) < s.val_queries + s.calib_queries + 1:
        raise ValueError(f"only {len(eligible)} eligible training queries")
    random.Random(s.seed).shuffle(eligible)
    val = eligible[: s.val_queries]
    calib = eligible[s.val_queries: s.val_queries + s.calib_queries]
    train = eligible[s.val_queries + s.calib_queries: need]
    for name, qids in (("train", train), ("val", val), ("calib", calib)):
        io.write_qids(sorted(qids, key=io.qid_sort_key), cfg.splits_dir / f"{name}.qids")
        stats[name] = len(qids)
    (cfg.splits_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def build_seldev(cfg: Config, n: int = 1000, seed: int = 13) -> dict:
    """`seldev`: a selection split no pretrained backbone has seen.

    `val` and `calib` are held-out MS MARCO *training* queries, which published rerankers (e.g. Ettin, trained on
    MS MARCO train) may have seen, so comparing backbones on them would favour those models. `seldev` takes MS MARCO
    *dev* queries instead: outside the course's 1,000 reported dev queries and TREC DL, with no normalized-text match
    to any MS MARCO training query or reported query, and with a judged positive inside the course 1M collection.
    """
    corpus = io.collection_ids(cfg.data.collection)
    full = io.load_qrels(cfg.data.qrels_dev_full)
    texts = io.load_queries(cfg.data.queries_dev, set(full))
    reported = {}
    for name in HELD_OUT:
        reported |= split_spec(cfg, name).queries()
    banned = {normalize(t) for t in reported.values()}
    banned |= {normalize(t) for t in io.load_queries(cfg.data.queries_train).values()}
    stats = {"dev_queries_with_qrels": len(full), "reported_id": 0, "missing_text": 0, "no_positive_in_corpus": 0,
             "text_overlap": 0}
    eligible = []
    for qid in sorted(full, key=io.qid_sort_key):
        if qid in reported:
            stats["reported_id"] += 1
        elif qid not in texts:
            stats["missing_text"] += 1
        elif not any(g >= 1 and pid in corpus for pid, g in full[qid].items()):
            stats["no_positive_in_corpus"] += 1
        elif normalize(texts[qid]) in banned:
            stats["text_overlap"] += 1
        else:
            eligible.append(qid)
    stats["eligible"] = len(eligible)
    random.Random(seed).shuffle(eligible)
    chosen = sorted(eligible[:n], key=io.qid_sort_key)
    io.write_qids(chosen, cfg.splits_dir / "seldev.qids")
    stats["seldev"] = len(chosen)
    (cfg.splits_dir / "seldev.stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def build_qtrain(cfg: Config, n: int = 12000, pairs: int = 32, seed: int = 13, name: str = "qtrain") -> dict:
    """LayaRanker-Q stage 0 training sample: `n` train58 queries (fixed seed), up to `pairs` candidates each.

    Every judged positive in the BM25 top-100 pool is kept (a known positive when available); the rest are
    distractors drawn uniformly from the same pool; candidates stay in BM25 order. Writes candidates/qtrain.tsv
    and splits/qtrain.qids (or <name>.tsv / <name>.qids; qtrain58 = every train58 query, n ignored;
    qtrain100 = the same 12k queries as qtrain with their whole train58 pool: run with a large `pairs`).
    """
    import random

    pool = io.read_candidates(cfg.candidates_dir / "train58.tsv")
    rng = random.Random(seed)
    if name == "qtrain58":
        n = len(pool)
    qids = sorted(rng.sample(sorted(pool, key=io.qid_sort_key), min(n, len(pool))), key=io.qid_sort_key)
    out, with_pos = {}, 0
    for q in qids:
        cands = pool[q]
        pos = [c for c in cands if c.grade >= 1][:pairs]
        rest = [c for c in cands if c.grade < 1]
        keep = {c.pid for c in pos} | {c.pid for c in rng.sample(rest, min(pairs - len(pos), len(rest)))}
        out[q] = [c for c in cands if c.pid in keep]
        with_pos += bool(pos)
    io.write_candidates(out, cfg.candidates_dir / f"{name}.tsv")
    (cfg.splits_dir / f"{name}.qids").write_text("".join(q + "\n" for q in qids))
    stats = {"queries": len(out), "with_positive": with_pos, "pairs": sum(map(len, out.values())),
             "seed": seed, "pairs_per_query": pairs, "source": "train58"}
    (cfg.candidates_dir / f"{name}.stats.json").write_text(json.dumps(stats, indent=2))
    return stats
