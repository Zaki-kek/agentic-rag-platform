"""Tests for the end-to-end retrieval evaluation harness."""

from __future__ import annotations

import pytest

from app.evals.corpus import CORPUS
from app.evals.hybrid import BM25, fuse, normalize
from app.evals.retrieval_eval import DEFAULT_K_VALUES, evaluate, load_cases, run
from app.rag.embed import HashEmbedder


def test_every_golden_target_exists_in_corpus() -> None:
    # The metrics silently return 0.0 for unknown ids, so a typo in either file
    # would look like a quality regression rather than a broken fixture.
    missing = {
        doc_id
        for case in load_cases()
        for doc_id in case.relevant_doc_ids
        if doc_id not in CORPUS
    }
    assert not missing


def test_corpus_has_distractors() -> None:
    # Without unlabelled documents the task degenerates: any retriever scores 1.0.
    labelled = {doc_id for case in load_cases() for doc_id in case.relevant_doc_ids}
    assert len(CORPUS) > len(labelled)


def test_bm25_ranks_the_exact_term_first() -> None:
    scores = BM25(CORPUS).scores("Which chemical symbol denotes gold?")
    assert max(scores, key=lambda key: scores[key]) == "doc_periodic_table"


def test_normalize_maps_to_unit_range() -> None:
    normalised = normalize({"a": 2.0, "b": 4.0, "c": 6.0})
    assert normalised == {"a": 0.0, "b": 0.5, "c": 1.0}


def test_normalize_handles_flat_scores() -> None:
    # A flat signal carries no ranking information and must not blow up on /0.
    assert normalize({"a": 3.0, "b": 3.0}) == {"a": 0.0, "b": 0.0}


def test_fuse_alpha_selects_the_signal() -> None:
    dense = {"a": 1.0, "b": 0.0}
    lexical = {"a": 0.0, "b": 1.0}
    assert fuse(dense, lexical, alpha=1.0)[0] == "a"
    assert fuse(dense, lexical, alpha=0.0)[0] == "b"


def test_evaluate_on_a_perfect_ranking() -> None:
    metrics = evaluate([(["x", "y"], ["x"])], (1, 3))
    assert metrics["hit@1"] == 1.0
    assert metrics["MRR"] == 1.0


def test_evaluate_returns_empty_for_no_cases() -> None:
    assert evaluate([], (1, 3)) == {}


@pytest.mark.asyncio
async def test_run_reports_every_configuration() -> None:
    reports = await run(HashEmbedder(dim=64), DEFAULT_K_VALUES, (0.5,))
    labels = [report.label for report in reports]
    assert labels == ["dense", "bm25", "hybrid a=0.5"]
    for report in reports:
        assert set(report.metrics) == {f"hit@{k}" for k in DEFAULT_K_VALUES} | {"MRR"}
        assert all(0.0 <= value <= 1.0 for value in report.metrics.values())
