"""TREC DL 2021-2023 passage task (MS MARCO v2): dense human judgments for the decision head (nextplan L1).

Splits dl21 / dl22 / dl23: the official top-100 reranking candidates of every query NIST judged, with grades from
the passage qrels (DL22/23 qrels propagate judgments to near-duplicates: `neardupes.txt` keeps the duplicate classes that name a
candidate, so training can keep one representative per class). Relevant = grade >= 2, as for DL19/20.

    work/trecdl/<split>/queries.tsv    qid <tab> query          (judged queries only)
    work/trecdl/<split>/qrels.tsv      TREC qrels as published
    work/trecdl/<split>/passages.tsv   pid <tab> text           (candidates only; private, stays on scratch)
    work/trecdl/neardupes.txt          NIST near-duplicate lines that name a candidate (as published)
    work/candidates/<split>.tsv        candidate file, official top-100 order, grade or -1

Passage text comes from msmarco_v2_passage.tar (70 gzipped jsonl files; a pid msmarco_passage_XX_OFFSET is the line
at byte OFFSET of file XX), so nothing of the 20 GB corpus is stored. With a URL the tar is read by HTTP range requests:
its member list first, then the members in parallel, each stopped at its last needed line and saved to
work/trecdl/parts/ (private), so an interrupted run resumes per member. Without one it is read as a stream from stdin.
"""

from __future__ import annotations

import gzip
import json
import re
import tarfile
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

from rerank.config import Config
from rerank.data import io

YEARS = {"dl21": "2021", "dl22": "2022", "dl23": "2023"}


def split_dir(cfg: Config, split: str) -> Path:
    return cfg.work / "trecdl" / split


def _top100(path: Path) -> dict[str, list[tuple[str, int, float]]]:
    out: dict[str, list[tuple[str, int, float]]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            qid, _, pid, rank, score, *_ = line.split()
            out.setdefault(qid, []).append((pid, int(rank), float(score)))
    return {q: sorted(v, key=lambda t: t[1]) for q, v in out.items()}


def _offsets(pids: set[str]) -> dict[str, list[tuple[int, str]]]:
    by_file: dict[str, list[tuple[int, str]]] = {}
    for pid in pids:
        head, off = pid.rsplit("_", 1)                     # msmarco_passage_41_45753370
        by_file.setdefault(head, []).append((int(off), pid))
    return {k: sorted(v) for k, v in by_file.items()}


def _scan_member(f: BinaryIO, need: list[tuple[int, str]], out: dict[str, str]) -> None:
    """Inflate one gzipped jsonl member and pick the lines starting at the needed byte offsets."""
    d, buf, start, i = zlib.decompressobj(31), b"", 0, 0    # buf holds decompressed bytes [start, start + len(buf))
    while i < len(need):
        chunk = f.read(1 << 22)
        buf += d.decompress(chunk) if chunk else d.flush()
        while i < len(need):
            off, pid = need[i]
            rel = off - start
            if rel >= len(buf):
                break
            end = buf.find(b"\n", rel)
            if end < 0:
                if not chunk:                               # last line without a newline
                    end = len(buf)
                else:
                    break
            rec = json.loads(buf[rel:end])
            if rec.get("pid") != pid:
                raise ValueError(f"offset mismatch: wanted {pid}, found {rec.get('pid')}")
            out[pid] = " ".join(rec["passage"].split())    # tabs/newlines would break the passage file
            i += 1
        keep = need[i][0] - start if i < len(need) else len(buf)
        keep = min(keep, len(buf))
        buf, start = buf[keep:], start + keep
        if not chunk:
            break


def extract(corpus: BinaryIO, pids: set[str]) -> dict[str, str]:
    by_file, out = _offsets(pids), {}
    with tarfile.open(fileobj=corpus, mode="r|") as tar:
        for m in tar:
            name = Path(m.name).name.removesuffix(".gz")
            if m.isfile() and name in by_file:
                _scan_member(tar.extractfile(m), by_file[name], out)
                print(f"[trecdl] {name}: {len(by_file[name]):,} passages ({len(out):,} so far)", flush=True)
    return out


def _get(url: str, start: int, end: int | None = None):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{'' if end is None else end}"})
    r = urllib.request.urlopen(req, timeout=120)
    if r.status != 206:
        raise IOError(f"range request not honoured (HTTP {r.status})")
    return r


def _members(url: str) -> list[tuple[str, int, int]]:
    """(file name, data offset, size) of every regular member, from the tar headers alone."""
    out, pos, total = [], 0, None
    while True:
        with _get(url, pos, pos + 511) as r:
            total = total or int(r.headers["Content-Range"].rsplit("/", 1)[1])
            h = r.read()
        if len(h) < 512 or h == bytes(512):
            return out
        t = tarfile.TarInfo.frombuf(h, "utf-8", "surrogateescape")
        if t.isfile():
            out.append((Path(t.name).name.removesuffix(".gz"), pos + 512, t.size))
        pos += 512 + (t.size + 511) // 512 * 512
        if pos >= total:
            return out


def extract_url(url: str, pids: set[str], parts: Path, workers: int = 8) -> dict[str, str]:
    by_file, out = _offsets(pids), {}
    parts.mkdir(parents=True, exist_ok=True)
    listing = parts / "members.json"                       # tar layout only (names, offsets, sizes)
    if not listing.exists():
        listing.write_text(json.dumps(_members(url)))
    todo = [tuple(m) for m in json.loads(listing.read_text()) if m[0] in by_file]
    print(f"[trecdl] {len(todo)} corpus files hold candidates", flush=True)

    def one(m: tuple[str, int, int]) -> dict[str, str]:
        name, off, size = m
        part = parts / f"{name}.json"
        if part.exists():
            return json.loads(part.read_text(encoding="utf-8"))
        for attempt in range(5):
            try:
                got: dict[str, str] = {}
                with _get(url, off, off + size - 1) as r:
                    _scan_member(r, by_file[name], got)
                if len(got) != len(by_file[name]):
                    raise IOError(f"{name}: {len(got)} of {len(by_file[name])} passages")
                tmp = part.with_suffix(".tmp")
                tmp.write_text(json.dumps(got), encoding="utf-8")
                tmp.rename(part)
                return got
            except (OSError, zlib.error) as e:
                print(f"[trecdl] {name}: attempt {attempt + 1} failed ({e}); retrying", flush=True)
                time.sleep(10 * (attempt + 1))
        raise IOError(f"{name}: could not be read")

    with ThreadPoolExecutor(workers) as ex:
        for m, got in zip(todo, ex.map(one, todo)):
            out.update(got)
            print(f"[trecdl] {m[0]}: {len(got):,} passages ({len(out):,} so far)", flush=True)
    return out


def build(cfg: Config, src: Path, corpus: BinaryIO | None = None, url: str | None = None) -> dict:
    """src holds <year>_queries.tsv, <year>.qrels.txt, <year>_passage_top100.txt.gz and neardupes.txt.gz."""
    pools, stats = {}, {}
    for split, year in YEARS.items():
        qrels = io.load_qrels(src / f"{year}.qrels.txt")
        top = _top100(src / f"{year}_passage_top100.txt.gz")
        qids = sorted((q for q in qrels if q in top), key=io.qid_sort_key)
        pools[split] = {q: [io.Candidate(p, r, s, qrels[q].get(p, io.UNJUDGED)) for p, r, s in top[q]] for q in qids}
    pids = {c.pid for pool in pools.values() for cands in pool.values() for c in cands}
    text = extract_url(url, pids, cfg.work / "trecdl" / "parts") if url else extract(corpus, pids)
    missing = pids - text.keys()
    if missing:
        raise ValueError(f"{len(missing)} candidate passages not found in the corpus, e.g. {sorted(missing)[:3]}")
    for split, year in YEARS.items():
        d = split_dir(cfg, split)
        d.mkdir(parents=True, exist_ok=True)
        pool = pools[split]
        queries = io.load_queries(src / f"{year}_queries.tsv", set(pool))
        (d / "qids.txt").write_text("".join(q + "\n" for q in pool))
        (d / "queries.tsv").write_text("".join(f"{q}\t{queries[q]}\n" for q in pool), encoding="utf-8")
        (d / "qrels.tsv").write_text((src / f"{year}.qrels.txt").read_text())
        mine = {c.pid for cands in pool.values() for c in cands}
        with open(d / "passages.tsv", "w", encoding="utf-8") as f:
            f.writelines(f"{p}\t{text[p]}\n" for p in sorted(mine))
        io.write_candidates(pool, cfg.candidates_dir / f"{split}.tsv")
        rel = [sum(c.grade >= 2 for c in cands) for cands in pool.values()]
        stats[split] = {"queries": len(pool), "pairs": sum(map(len, pool.values())),
                        "judged_pairs": sum(c.judged for cands in pool.values() for c in cands),
                        "relevant_in_top100_mean": round(sum(rel) / max(len(rel), 1), 2),
                        "queries_without_relevant": sum(r == 0 for r in rel)}
    dup = src / "neardupes.txt.gz"                         # NIST near-duplicate classes: keep the lines naming a
    lines = []                                             # candidate, as published (classes are applied in training)
    if dup.exists():
        with gzip.open(dup, "rt", encoding="utf-8") as f:
            lines = [line for line in f if not pids.isdisjoint(re.split(r"[\s,]+", line.strip()))]
    (cfg.work / "trecdl" / "neardupes.txt").write_text("".join(lines))
    stats["neardupe_lines_with_a_candidate"] = len(lines) if dup.exists() else "not downloaded"
    (cfg.work / "trecdl" / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats
