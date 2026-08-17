"""BM25 and score fusion, for comparing lexical, dense and hybrid retrieval.

No downloads and no network: BM25 is arithmetic over term frequencies. It covers
the blind spot of dense retrieval on rare exact terms, and dense covers BM25's
blind spot on paraphrase. Whether fusing them helps is data-dependent - see
docs/retrieval-evaluation.md for a measurement where it did not.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_WORD_RE = re.compile(r"[a-z0-9]+")

# Standard BM25 parameters: k1 damps repeated terms, b controls length normalisation.
_K1 = 1.5
_B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens."""
    return _WORD_RE.findall(text.lower())


class BM25:
    """BM25 index over a document collection (document = string)."""

    def __init__(self, docs: dict[str, str]) -> None:
        self._ids = list(docs)
        self._tokens = {doc_id: tokenize(text) for doc_id, text in docs.items()}
        self._lengths = {doc_id: len(toks) for doc_id, toks in self._tokens.items()}
        self._avg_len = sum(self._lengths.values()) / max(len(self._ids), 1)
        self._tf = {doc_id: Counter(toks) for doc_id, toks in self._tokens.items()}
        self._idf = self._build_idf()

    def _build_idf(self) -> dict[str, float]:
        """Inverse document frequency: rarer terms weigh more."""
        n = len(self._ids)
        df: Counter[str] = Counter()
        for toks in self._tokens.values():
            df.update(set(toks))
        return {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def scores(self, query: str) -> dict[str, float]:
        """Score every document against the query; returns {doc_id: score}."""
        q_terms = tokenize(query)
        out: dict[str, float] = {}
        for doc_id in self._ids:
            tf = self._tf[doc_id]
            length = self._lengths[doc_id]
            score = 0.0
            for term in q_terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                denom = freq + _K1 * (1 - _B + _B * length / self._avg_len)
                score += self._idf.get(term, 0.0) * freq * (_K1 + 1) / denom
            out[doc_id] = score
        return out


def normalize(scores: dict[str, float]) -> dict[str, float]:
    """Squash scores into [0, 1] so they can be summed with another signal."""
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi - lo < 1e-12:
        return {k: 0.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def fuse(dense: dict[str, float], lexical: dict[str, float], alpha: float) -> list[str]:
    """Fuse normalised scores and return doc ids, best first.

    Args:
        dense: dense-retrieval scores.
        lexical: BM25 scores.
        alpha: weight of the dense part; 0.0 is BM25 only, 1.0 is dense only.
    """
    dense_norm, lexical_norm = normalize(dense), normalize(lexical)
    keys = set(dense_norm) | set(lexical_norm)
    combined = {
        key: alpha * dense_norm.get(key, 0.0) + (1 - alpha) * lexical_norm.get(key, 0.0)
        for key in keys
    }
    return sorted(combined, key=lambda key: combined[key], reverse=True)
