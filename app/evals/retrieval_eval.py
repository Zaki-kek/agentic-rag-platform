"""End-to-end retrieval evaluation over the golden set.

Indexes a corpus with the configured embedder and vector store, runs every golden
case through retrieval and reports hit@k and MRR. Three configurations are compared
on identical data so the numbers are directly comparable:

    dense   - vector similarity only (the pipeline as shipped)
    bm25    - lexical only
    hybrid  - weighted sum of both, swept over alpha

Run it offline with the hash embedder (no API key), or point ``settings.embedder``
at a real provider for meaningful numbers. See docs/retrieval-evaluation.md for a
worked comparison and the pitfalls this harness exists to catch.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

from app.evals.corpus import CORPUS
from app.evals.hybrid import BM25, fuse
from app.evals.models import GoldenCase
from app.evals.retrieval import hit_at_k, mrr
from app.rag.chunk import chunk_text
from app.rag.embed import Embedder, HashEmbedder
from app.rag.store import InMemoryVectorStore

GOLDEN_SET = Path(__file__).with_name("golden_set.json")
DEFAULT_K_VALUES = (1, 3, 5, 10)
DEFAULT_ALPHAS = (0.3, 0.5, 0.7)
SEARCH_DEPTH = 50


@dataclass(frozen=True)
class Report:
    """Metric values for one retrieval configuration."""

    label: str
    metrics: dict[str, float]


def load_cases() -> list[GoldenCase]:
    """Read the golden set, keeping only cases whose targets exist in the corpus."""
    raw = json.loads(GOLDEN_SET.read_text(encoding="utf-8"))
    cases = [GoldenCase(**item) for item in raw]
    return [c for c in cases if all(doc_id in CORPUS for doc_id in c.relevant_doc_ids)]


async def build_store(embedder: Embedder) -> tuple[InMemoryVectorStore, list[str]]:
    """Chunk and index every corpus document; returns the store and document ids."""
    store = InMemoryVectorStore()
    await store.init()
    for doc_id, text in CORPUS.items():
        chunks = chunk_text(text)
        await store.add(doc_id, chunks, await embedder.embed(chunks))
    return store, list(CORPUS)


def _rank(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda key: scores[key], reverse=True)


def _collapse(hits: list) -> dict[str, float]:
    """Fold chunk hits into documents, keeping each document's best chunk score."""
    best: dict[str, float] = {}
    for hit in hits:
        if hit.document not in best or hit.score > best[hit.document]:
            best[hit.document] = hit.score
    return best


def evaluate(rankings: list[tuple[list[str], list[str]]], k_values: tuple[int, ...]) -> dict[str, float]:
    """Average hit@k and MRR over (ranking, relevant_ids) pairs."""
    if not rankings:
        return {}
    count = len(rankings)
    metrics = {f"hit@{k}": sum(hit_at_k(r, rel, k) for r, rel in rankings) / count for k in k_values}
    metrics["MRR"] = sum(mrr(r, rel) for r, rel in rankings) / count
    return metrics


async def run(embedder: Embedder, k_values: tuple[int, ...], alphas: tuple[float, ...]) -> list[Report]:
    """Evaluate dense, lexical and hybrid retrieval on the same golden set."""
    cases = load_cases()
    store, _ = await build_store(embedder)
    bm25 = BM25(CORPUS)

    dense_scores: list[dict[str, float]] = []
    lexical_scores: list[dict[str, float]] = []
    relevant: list[list[str]] = []
    for case in cases:
        query_vector = (await embedder.embed([case.question]))[0]
        dense_scores.append(_collapse(await store.search(query_vector, SEARCH_DEPTH)))
        lexical_scores.append(bm25.scores(case.question))
        relevant.append(case.relevant_doc_ids)

    reports = [
        Report("dense", evaluate(list(zip([_rank(s) for s in dense_scores], relevant, strict=True)), k_values)),
        Report("bm25", evaluate(list(zip([_rank(s) for s in lexical_scores], relevant, strict=True)), k_values)),
    ]
    for alpha in alphas:
        fused = [
            fuse(dense, lexical, alpha)
            for dense, lexical in zip(dense_scores, lexical_scores, strict=True)
        ]
        reports.append(Report(f"hybrid a={alpha}", evaluate(list(zip(fused, relevant, strict=True)), k_values)))
    return reports


def render(reports: list[Report], k_values: tuple[int, ...]) -> str:
    """Format reports as a fixed-width table."""
    columns = [f"hit@{k}" for k in k_values] + ["MRR"]
    header = f"{'configuration':<16}" + "".join(f"{c:>9}" for c in columns)
    lines = [header, "-" * len(header)]
    for report in reports:
        lines.append(f"{report.label:<16}" + "".join(f"{report.metrics[c]:>9.3f}" for c in columns))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality on the golden set.")
    parser.add_argument("--dim", type=int, default=256, help="hash embedder dimension")
    args = parser.parse_args()

    reports = asyncio.run(run(HashEmbedder(dim=args.dim), DEFAULT_K_VALUES, DEFAULT_ALPHAS))
    print(f"corpus: {len(CORPUS)} documents | golden cases: {len(load_cases())}\n")
    print(render(reports, DEFAULT_K_VALUES))


if __name__ == "__main__":
    main()
