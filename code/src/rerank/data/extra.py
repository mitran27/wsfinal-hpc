"""Extra evaluation splits for LayaRanker-Q (proposal section 4: transfer and candidate-set robustness).

Heads trained on MS MARCO are applied unchanged to pools they never saw:

    x-<collection>       BEIR (5), FreshStack (5) and BRIGHT (12) BM25 top-100 pools from the baseline study
                         (work/baseline/<collection>/bm25.top100.json); binary relevance, grade >= 1
    <base>-dense         dev / dl19 / dl20 pools from the bge-small-en-v1.5 dense first stage (top 100)
    <base>-hybrid        reciprocal-rank fusion (k = 60) of the BM25 and bge-small top 100, cut to 100

Depth 20/50 and shuffling reuse the existing BM25 caches (see q/apply.py). Candidate files keep the first-stage
order, so `Cache.eval_pools(depth)` cuts by first-stage rank. External collections carry their own queries,
judgments and (pooled) passages under work/external/<collection>/; MS MARCO variants reuse the course files.
`bundle` writes everything an A100 job needs into one folder (texts included: keep it private).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from rerank.config import Config
from rerank.data import io

BEIR = ("scifact", "nfcorpus", "trec-covid", "webis-touche2020", "dbpedia-entity")
FRESHSTACK = tuple(f"freshstack-{t}" for t in ("angular", "godot", "langchain", "laravel", "yolo"))
BRIGHT = tuple(f"bright-{t}" for t in ("biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow",
                                         "sustainable_living", "leetcode", "pony", "aops", "theoremqa_questions",
                                         "theoremqa_theorems"))
EXTERNAL = BEIR + FRESHSTACK + BRIGHT
MSMARCO_VARIANTS = tuple(f"{b}-{k}" for k in ("dense", "hybrid") for b in ("dev", "dl19", "dl20"))
EXTRA_SPLITS = tuple(f"x-{c}" for c in EXTERNAL) + MSMARCO_VARIANTS
GROUPS = {"external": [f"x-{c}" for c in EXTERNAL], "beir": [f"x-{c}" for c in BEIR],
          "freshstack": [f"x-{c}" for c in FRESHSTACK], "bright": [f"x-{c}" for c in BRIGHT],
          "pools": list(MSMARCO_VARIANTS), "extra": list(EXTRA_SPLITS)}
DENSE_RUN = "bge-small-en-v1.5"
RRF_K = 60


def is_external(split: str) -> bool:
    return split.startswith("x-")


def base_split(split: str) -> str:
    """dl19-dense -> dl19; anything else unchanged."""
    for k in ("-dense", "-hybrid"):
        if split.endswith(k) and split[: -len(k)] in ("dev", "dl19", "dl20"):
            return split[: -len(k)]
    return split


def external_dir(cfg: Config, split: str) -> Path:
    return cfg.work / "external" / split[2:]


def collection_path(cfg: Config, split: str) -> Path:
    """The passage file a split's candidates point into."""
    if split in ("dl21", "dl22", "dl23"):
        from rerank.data.trecdl import split_dir
        return split_dir(cfg, split) / "passages.tsv"
    return external_dir(cfg, split) / "passages.tsv" if is_external(split) else cfg.data.collection


def expand(names: list[str]) -> list[str]:
    out: list[str] = []
    for n in names:
        out += GROUPS.get(n, [n])
    return out


# ------------------------------------------------------------------ building (on the Mac, CPU)
import re

SECRET = re.compile(r"(?<![A-Za-z0-9_\-])(sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
                    r"|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{35}|hf_[A-Za-z0-9]{30,}|xox[abprs]-[A-Za-z0-9\-]{10,}"
                    r"|glpat-[A-Za-z0-9_\-]{20}|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----)")


def _redact(text: str) -> tuple[str, int]:
    """Credential-shaped strings found in public corpora (FreshStack code snippets) are replaced before the bundle
    is published; this touches a handful of passages and is recorded in extra_stats.json."""
    return SECRET.subn("[REDACTED]", text)


def _safe(x: str) -> str:
    """Ids go into whitespace-separated files: percent-encode '%' and whitespace (same mapping everywhere)."""
    x = x.replace("%", "%25")
    return "".join(f"%{ord(c):02X}" if c.isspace() else c for c in x)


def _read_run(path: Path, depth: int = 100) -> dict[str, list[tuple[str, float]]]:
    out: dict[str, list[tuple[str, float]]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            q, _, p, rank, score, _ = line.split()
            out.setdefault(q, []).append((p, float(score)))
    return {q: sorted(v, key=lambda t: -t[1])[:depth] for q, v in out.items()}


def build_msmarco_variants(cfg: Config) -> dict:
    from rerank.data.splits import split_spec
    stats = {}
    for split in MSMARCO_VARIANTS:
        base = base_split(split)
        spec = split_spec(cfg, base)
        qrels = spec.qrels()
        qids = list(io.read_candidates(cfg.candidates_dir / f"{base}.tsv"))          # same queries as the BM25 split
        dense = _read_run(cfg.work / "runs" / f"{DENSE_RUN}.{base}.run")
        if split.endswith("-dense"):
            pools = {q: dense.get(q, []) for q in qids}
        else:
            bm25 = _read_run(cfg.work / "runs" / f"bm25.{base}.run")
            pools = {}
            for q in qids:
                s: dict[str, float] = {}
                for run in (bm25.get(q, []), dense.get(q, [])):
                    for i, (p, _) in enumerate(run):
                        s[p] = s.get(p, 0.0) + 1.0 / (RRF_K + i + 1)
                pools[q] = sorted(s.items(), key=lambda t: (-t[1], t[0]))[:100]
        cands = {q: [io.Candidate(p, i + 1, sc, qrels.get(q, {}).get(p, io.UNJUDGED)) for i, (p, sc) in enumerate(v)]
                 for q, v in pools.items() if v}
        io.write_candidates(cands, cfg.candidates_dir / f"{split}.tsv")
        stats[split] = {"queries": len(cands), "pairs": sum(map(len, cands.values()))}
    return stats


def build_external(cfg: Config, names=EXTERNAL) -> dict:
    """Candidates, queries, judgments and pooled passages of each external collection (needs baseline/ and data/)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from baseline import datasets as D
    stats = {}
    for name in names:
        col = D.load(name)
        pools = json.loads((D.WORK / name / "bm25.top100.json").read_text())
        out = external_dir(cfg, f"x-{name}")
        out.mkdir(parents=True, exist_ok=True)
        cands, wanted = {}, set()
        for q, ranked in pools.items():
            if q not in col.qrels or q not in col.queries:
                continue
            excl = col.excluded.get(q, set())
            rows = [(p, s) for p, s in ranked if p not in excl][:100]
            g = col.qrels[q]
            cands[_safe(q)] = [io.Candidate(_safe(p), i + 1, float(s), int(g.get(p, io.UNJUDGED)))
                               for i, (p, s) in enumerate(rows)]
            wanted |= {p for p, _ in rows}
        io.write_candidates(cands, cfg.candidates_dir / f"x-{name}.tsv")
        redacted = 0
        with open(out / "queries.tsv", "w", encoding="utf-8") as f:
            for q in cands:
                text, k = _redact(col.queries[q])
                redacted += k
                f.write(f"{q}\t{text}\n")
        with open(out / "qrels.tsv", "w", encoding="utf-8") as f:
            for q in cands:
                for p, g in col.qrels[q].items():
                    f.write(f"{q} 0 {_safe(p)} {int(g)}\n")
        n = 0
        with open(col.corpus_tsv, encoding="utf-8") as src, open(out / "passages.tsv", "w", encoding="utf-8") as dst:
            for line in src:
                tab = line.find("\t")
                if line[:tab] in wanted:                          # first copy of a duplicated id wins
                    wanted.discard(line[:tab])
                    text, k = _redact(line[tab:])
                    redacted += k
                    dst.write(_safe(line[:tab]) + text)
                    n += 1
        if wanted:
            raise ValueError(f"{name}: {len(wanted)} pooled passages missing from {col.corpus_tsv}")
        stats[f"x-{name}"] = {"queries": len(cands), "pairs": sum(map(len, cands.values())),
                              "with_relevant": sum(any(c.grade >= 1 for c in v) for v in cands.values()),
                              "redacted_secrets": redacted}
    return stats


def bundle(cfg: Config, dest: Path) -> dict:
    """Copy every extra split's files into dest/ (laid out like work/) for upload to the cluster."""
    stats = build_msmarco_variants(cfg) | build_external(cfg)
    if dest.exists():
        shutil.rmtree(dest)
    for split in EXTRA_SPLITS:
        d = dest / "candidates"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cfg.candidates_dir / f"{split}.tsv", d / f"{split}.tsv")
        if is_external(split):
            shutil.copytree(external_dir(cfg, split), dest / "external" / split[2:])
    (dest / "extra_stats.json").write_text(json.dumps(stats, indent=2))
    return stats
