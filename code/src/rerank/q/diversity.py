"""Diversity of a ranked candidate list, from calibrated probabilities (used by rerank.q.predict and rerank.q.report).

Redundancy is lexical: TF-IDF cosine between the passages of one pool. Near-duplicates are the main redundancy in web
collections (Bernstein & Zobel 2005), and a text similarity measures redundancy rather than shared relevance (reranker
vectors of two relevant passages are close because both are relevant; DSR, arXiv 2609.05824).

    P(novel relevant)_i = p_i * prod_{j ranked above i} (1 - p_j s_ij)        (independence approximation)

is the probability that passage i is relevant and not already covered by a relevant passage above it; summed over a
list it is the expected number of distinct relevant passages. diversify() picks greedily
argmax_i p_i * prod_{j picked} (1 - lam p_j s_ij): lam = 0 keeps the ranking, lam = 1 greedily maximises the expected
number of distinct relevant passages (an MMR-style trade-off, Carbonell & Goldstein 1998, on calibrated probabilities).
"""

from __future__ import annotations

import re

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")
DUP = 0.8                      # TF-IDF cosine above which two passages count as near-duplicates
LAMBDAS = (0.0, 0.25, 0.5, 1.0)


def similarity(texts: list[str]) -> np.ndarray:
    """[n, n] TF-IDF cosine (sublinear tf, idf over the pool), diagonal 1."""
    docs = [TOKEN.findall((t or "").lower()) for t in texts]
    df: dict[str, int] = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    col = {w: i for i, w in enumerate(df)}
    n = len(docs)
    X = np.zeros((n, max(len(df), 1)))
    for i, d in enumerate(docs):
        for w in d:
            X[i, col[w]] += 1.0
    idf = np.array([np.log((1 + n) / (1 + df[w])) + 1.0 for w in df]) if df else np.ones(1)
    X = np.log1p(X) * idf
    X /= np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)
    S = np.clip(X @ X.T, 0.0, 1.0)
    np.fill_diagonal(S, 1.0)
    return S


def novelty(p: np.ndarray, S: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Along `order`: redundancy (max similarity to a passage above) and P(novel relevant), both per position."""
    red, pn = np.zeros(len(order)), np.zeros(len(order))
    for k, i in enumerate(order):
        above = order[:k]
        if k:
            red[k] = S[i, above].max()
            pn[k] = p[i] * np.prod(1.0 - p[above] * S[i, above])
        else:
            pn[k] = p[i]
    return red, pn


def diversify(p: np.ndarray, S: np.ndarray, order: np.ndarray, lam: float, limit: int = 30) -> np.ndarray:
    """Greedy diversified order of the first `limit` positions of `order` (ties keep the ranking); the rest follows.
    The greedy uses the probabilities sorted along `order`: these are p itself when p is monotone along the ranking (a
    decision head with its reranker's order) and keep any other chosen ranking (e.g. the vote) at lam = 0."""
    q = np.empty(len(p))
    q[order] = -np.sort(-np.asarray(p, dtype=np.float64))
    head, tail = list(order[:limit]), list(order[limit:])
    cover = np.ones(len(p))
    out = []
    while head:
        g = q[head] * cover[head]
        j = head.pop(int(np.argmax(g)))                     # argmax returns the first maximum: the higher-ranked one
        out.append(j)
        cover *= 1.0 - lam * q[j] * S[:, j]
    return np.array(out + tail, dtype=int)


def list_stats(p: np.ndarray, S: np.ndarray, order: np.ndarray, k: int = 10) -> dict:
    """Diversity of the first k of a ranked list."""
    top = np.asarray(order[:k])
    m = len(top)
    sub = S[np.ix_(top, top)] if m else np.zeros((0, 0))
    pairs = int(((sub > DUP).sum() - m) // 2) if m else 0
    ils = float((sub.sum() - m) / (m * (m - 1))) if m > 1 else 0.0
    return {"expected_distinct_relevant": float(novelty(p, S, top)[1].sum()) if m else 0.0,
            "expected_relevant": float(p[top].sum()) if m else 0.0,
            "intra_list_similarity": ils, "near_duplicate_pairs": pairs}


def dedup_gains(gains: np.ndarray, S: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Gains along `order` where a relevant passage that near-duplicates a higher-ranked relevant one earns nothing."""
    out, seen = [], []
    for i in order:
        g = gains[i]
        if g > 0 and any(S[i, j] > DUP for j in seen):
            g = 0
        if gains[i] > 0:
            seen.append(i)
        out.append(g)
    return np.array(out, dtype=float)


def pool_texts(cfg, split: str, pids) -> dict:
    """Texts of a split's candidate passages, cached in work/texts/<split>.json (scratch only: never packed, never
    published), so model folders and reports do not rescan the collection."""
    import json
    import os

    from rerank.data import io
    from rerank.data.extra import collection_path
    f = cfg.work / "texts" / f"{split}.json"
    want = {str(x) for x in pids}
    have = json.loads(f.read_text()) if f.exists() else {"requested": [], "texts": {}}
    if want <= set(have["requested"]):
        return have["texts"]
    req = want | set(have["requested"])
    texts = io.load_collection(collection_path(cfg, split), req)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"requested": sorted(req), "texts": texts}))
    os.replace(tmp, f)
    return texts
