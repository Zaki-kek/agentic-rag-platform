# Retrieval evaluation

A runnable harness for measuring retrieval quality, plus the results it produced.

`app/evals/retrieval.py` ships `hit_at_k` and `mrr`, and `golden_set.json` carries
`relevant_doc_ids`. This adds the corpus and the runner that turn them into an
end-to-end measurement, so retrieval changes are decided by numbers rather than
by intuition.

```bash
python -m app.evals.retrieval_eval
```

Runs offline by default via the hash embedder - no API key required. Point
`settings.embedder` at a real provider to measure a production configuration.

---

## What it measures

Three configurations are evaluated on identical data, so results are directly
comparable:

- **dense** - vector similarity, the pipeline as shipped
- **bm25** - lexical retrieval (`app/evals/hybrid.py`), as a comparison baseline
- **hybrid** - min-max normalised sum of both, swept over `alpha`

Metrics are `hit@k` (was a relevant document retrieved in the top k) and `MRR`
(how high the first relevant document ranked).

---

## Results on a production-scale corpus

Measured over **2340 chunks** of real repository content, chunked with the
pipeline's own `chunk_text`, against **102 labelled queries**. Queries are
paraphrased rather than lifted from the source text, so the benchmark measures
semantic matching rather than term overlap.

File-level relevance - the operative granularity, since adjacent chunks of one
file usually answer the same question:

| configuration | hit@1 | hit@5 | MRR |
|---|---|---|---|
| dense, `text-embedding-3-small` | 0.392 | 0.735 | 0.550 |
| dense, `text-embedding-3-large` | 0.510 | 0.853 | 0.664 |
| `text-embedding-3-large` + reranking over top-20 | **0.529** | **0.873** | **0.678** |

Chunk-level, strict single-chunk relevance out of 2340 candidates:

| configuration | hit@1 | hit@5 | MRR |
|---|---|---|---|
| bm25 | 0.137 | 0.324 | 0.242 |
| dense, `text-embedding-3-small` | 0.225 | 0.529 | 0.367 |
| hybrid, alpha 0.5 | 0.235 | 0.578 | 0.389 |

The corpus itself is not committed - it is source from unrelated projects. The
tooling and method are here; point them at any directory to reproduce the shape
of the result.

---

## What the measurements established

**The embedding model is the dominant lever.** Moving from `3-small` to `3-large`
lifted file-level hit@5 from 0.735 to 0.853 - more than every other change
combined. Worth exhausting before reaching for architecture.

**Reranking is a priced trade, not a free win.** A second pass over the top 20
adds roughly 2 points across the board, at the cost of one extra model call per
query. Adopted where hit@1 matters more than latency and spend; skipped otherwise.

**Hybrid retrieval was evaluated at full sample size and not adopted.** At 102
queries the gain over dense retrieval is +1 point at chunk level and zero at file
level - inside the noise band. It stays in the repository as a baseline and is
deliberately not wired into the pipeline. Sample size matters here: a 7-query
pilot put the same gain at +14 points, which is why the decision was taken on the
full set.

**Query-side hints help weak embedders and hurt strong ones.** Prefixing each
chunk with its repository and file path added 4 points of hit@5 under `3-small`
and cost 3 points under `3-large`. The prefix substitutes for inference the
stronger model already performs, and the repeated header dilutes its signal.

**The offline fallback has a measured cost.** `HashEmbedder` is a hashed
bag-of-tokens that exists so the stack runs without credentials. At production
scale it returns hit@1 0.000 and MRR 0.016. Suitable for tests and smoke runs;
the price of running without a provider is now a number rather than an assumption.

---

## Benchmark design

Two properties are enforced deliberately, because either one silently inflates
retrieval scores:

**Distractors.** `app/evals/corpus.py` pairs each labelled document with topically
adjacent unlabelled ones - other capitals, other planets, other physical
constants. Without them retrieval picks the only candidate and every
configuration scores 1.000.

**Leakage control.** Questions must not reuse the answer's surface form. The
bundled `golden_set.json` phrases questions with the answer embedded
(*"the capital city of Japan, the metropolis Tokyo"*), which lets pure term
matching solve the task - BM25 scores 1.000 on it. That set is retained as a
smoke test for the harness; the production-scale measurements above use
paraphrased queries for this reason. A lexical baseline matching or beating dense
retrieval is the signal to inspect the questions.

---

## Scope

- The 102-query set is generated per chunk under a paraphrase constraint. This is
  standard for bootstrapping an eval set and is not equivalent to human-labelled
  relevance.
- Ground truth is one chunk per query, so chunk-level figures understate practical
  usefulness; the file-level table is the operative read.
- The committed 36-document corpus is a smoke test for the harness, not a
  benchmark, and its figures are saturated by design.
