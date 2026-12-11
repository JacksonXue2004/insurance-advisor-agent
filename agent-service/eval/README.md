# Retrieval and answer evaluation

`questions.jsonl` holds 50 Chinese questions about the 10 policy documents (all 12 products). Each one was written from the policy PDF text and carries a short reference answer, verbatim evidence quotes from the clause, and key facts for string matching.

## Setups

All setups search the child chunks of the question's product only (`product_id` filter), take the top 5 chunks and map them to parent sections in PostgreSQL, as `app/rag/retriever.py` does.

| Setup | Retrieval |
| --- | --- |
| dense | Dense vector search (Ollama `qwen3-embedding:0.6b`) |
| hybrid | Dense top 10 + Milvus BM25 top 10, fused by Milvus RRF (k = 60) |
| hybrid + rerank | The same candidates, reranked by a cross-encoder through Milvus's rerank function (`--reranker tei`: local `Alibaba-NLP/gte-multilingual-reranker-base`; `--reranker ali`: DashScope `gte-rerank-v2`, as in the app) |

## Metrics

- **Recall@5**: share of questions where a gold section is among the parents of the top 5 chunks. A gold section is a parent section of the product that contains one of the question's evidence quotes (compared after NFKC normalisation, without whitespace, Markdown or table tags).
- **Hit@1**, **MRR@5**: computed on the ranked, de-duplicated list of parent sections.
- **Answer accuracy**: an answer model replies from the retrieved sections, using the advisor's system prompt and the same section text the `retrieve_insurance_clause` tool returns. A judge model grades each reply against the reference answer as correct or incorrect.
- **Key-fact match**: share of replies that contain every labelled key fact (plain string match, a check that does not use the judge).

## Run

From the repository root, start PostgreSQL, Milvus and the local reranker:

```bash
docker compose -f deploy/docker-compose.yml -f agent-service/eval/compose.reranker.yml up -d
```

From `agent-service/`, set an OpenAI-compatible endpoint for the chat models, build the knowledge base, then run the evaluation:

```bash
export EVAL_LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
export EVAL_LLM_API_KEY=...
uv run python -m eval.build_index --cleanup-model gemini-3.1-flash-lite
uv run python -m eval.run_eval --reranker tei --answer-model gemini-3.1-flash-lite --judge-model gemini-3.8-flash
```

`eval.build_index` follows `scripts/ingest_rag.py` but runs without paid APIs: MinerU's token-free flash API (20 pages per request), the Markdown clean-up on the given model in parts of up to 15,000 characters, and `RAGPipeline` for chunking and storage. `--retrieval-only` skips the answer and judge models. Per-question results are written to `eval/results/`.

## Results, 2026-12-10

One run of the command above on all 50 questions; per-question results in `results/2026-12-10_tei.json`.

| Setup | Recall@5 | Hit@1 | MRR@5 | Answer accuracy (judge) | Key-fact match |
| --- | --- | --- | --- | --- | --- |
| dense | 0.86 (43/50) | 0.58 (29/50) | 0.692 | 0.88 (44/50) | 0.86 (43/50) |
| hybrid (RRF) | 0.84 (42/50) | 0.64 (32/50) | 0.722 | 0.84 (42/50) | 0.84 (42/50) |
| hybrid + rerank | 0.96 (48/50) | 0.74 (37/50) | 0.835 | 0.96 (48/50) | 0.94 (47/50) |

- Index: the 10 policy PDFs built with `eval.build_index` (clean-up model `gemini-3.1-flash-lite`): 1,874 parent sections and 2,047 child chunks for the 12 products. The gold section is in the index for 49 of the 50 questions; MinerU dropped the sentence that answers q38, so the highest reachable Recall@5 is 0.98.
- The clean-up model also rewrote some text: it repaired MinerU layout errors (footnote numbers, headings mixed into sentences), and for 太保福有余2025 it turned the table of contents into 44 one-line sections that are not in the policy. Gold sections are matched by verbatim quotes, so such sections can only be retrieved as extra results.
- Reranker: the local `Alibaba-NLP/gte-multilingual-reranker-base`, not the app's DashScope `gte-rerank-v2`.
- Answer model `gemini-3.1-flash-lite` (the app uses DeepSeek); judge `gemini-3.8-flash`, 25 answers per call. Both are free-tier Gemini models, temperature 0.
- Repeat runs returned the same ranked sections for every question: 4 runs of dense and hybrid on the finished index, 3 runs of hybrid + rerank. An earlier run made while Milvus was still indexing new rows gave slightly different dense and hybrid results, so the runner now waits for the index.
- An answer was judged correct exactly when its gold section was retrieved, except dense q41, which was answered correctly from one of the one-line sections above. The judge and the key-fact match disagreed on 4 of the 150 answers.
