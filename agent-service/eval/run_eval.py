"""Evaluate clause retrieval and answers under three retrieval setups.

Every setup searches the child chunks of one product (filter product_id), takes
k=5 chunks and maps them to their parent sections in PostgreSQL, the same way
app/rag/retriever.py does:
  dense          dense vector search only (Ollama qwen3-embedding:0.6b)
  hybrid         dense top-10 + Milvus BM25 top-10, fused by Milvus RRF (k=60)
  hybrid_rerank  the same candidates reranked by a cross-encoder through
                 Milvus's rerank function:
                   --reranker tei  local Alibaba-NLP/gte-multilingual-reranker-base
                                   (eval/compose.reranker.yml, free)
                   --reranker ali  DashScope gte-rerank-v2, exactly as in
                                   app/rag/retriever.py (paid API)

Retrieval: a question's gold sections are the parent sections of its product
that contain one of its evidence quotes (eval/questions.jsonl). Recall@5 is the
share of questions with a gold section among the parents of the top 5 chunks;
Hit@1 and MRR@5 use the ranked, de-duplicated parent list.

Answers: an answer model replies from the retrieved sections with the advisor's
system prompt; a judge model compares each reply with the labelled answer.
Key-fact match (every labelled key fact appears in the reply) is reported too.

Usage, from agent-service/ (EVAL_LLM_* as in eval/llm.py):
    uv run python -m eval.run_eval --reranker tei \
        --answer-model gemini-3.1-flash-lite --judge-model gemini-3.8-flash
    uv run python -m eval.run_eval --reranker tei --retrieval-only
"""

import argparse
import asyncio
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from pymilvus import Function, FunctionType
from sqlalchemy import select

from app.agents.insurance_advisor import SYSTEM_PROMPT
from app.infra.database import AsyncSessionFactory
from app.rag import embeddings, vector_store
from app.rag.models import ParentChunk
from app.rag.retriever import create_cross_encoder_ranker
from eval.llm import Throttle, chat_model, text_of
from eval.textnorm import normalize

EVAL_DIR = Path(__file__).resolve().parent
SETUPS = ["dense", "hybrid", "hybrid_rerank"]
K = 5
FETCH_K = 10  # per-route candidates, as in app/rag/retriever.py
RRF_K = 60
TEI_ENDPOINT = "http://tei:80"  # service name on the compose network

ANSWER_PROMPT = """用户问题：{question}

以下是 retrieve_insurance_clause 工具从该产品条款中检索到的内容：
{context}

请只根据上述条款内容回答用户问题，回答简洁。"""

JUDGE_PROMPT = """你是保险条款问答的评分员。下面每一项包含“问题”、“参考答案”（依据条款原文人工标注）和“模型回答”。
请判断模型回答是否正确：
- 问题问到的关键事实（数字、比例、期限、次数、条件、结论）都要与参考答案一致，表述不同但意思相同算正确；
- 补充的其他信息只要不与参考答案矛盾，不影响判定；
- 关键事实缺失、错误、与参考答案矛盾，或回答“无法确定/条款未提及”，判为错误。
只输出 JSON 数组，每项格式为 {{"id": "...", "verdict": "correct" 或 "incorrect", "reason": "一句话理由"}}，不要输出其他内容。

{items}"""


def load_questions(path: Path, limit: int | None) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    return questions[:limit] if limit else questions


async def load_parents() -> dict[str, ParentChunk]:
    async with AsyncSessionFactory() as session:
        rows = (await session.scalars(select(ParentChunk))).all()
    return {str(row.id): row for row in rows}


def wait_for_index(timeout: float = 600) -> None:
    """Search results change while Milvus is still indexing new rows, so wait until it has finished."""
    client, name = vector_store.client, vector_store.collection_name
    deadline = time.monotonic() + timeout
    while True:
        infos = [client.describe_index(name, index) for index in client.list_indexes(name)]
        if all(info.get("state") == "Finished" and not info.get("pending_index_rows") for info in infos):
            return
        if time.monotonic() > deadline:
            raise RuntimeError("Milvus is still building the index")
        time.sleep(5)


def gold_sections(question: dict, parents: dict[str, ParentChunk]) -> set[str]:
    quotes = [normalize(e) for e in question["evidence"]]
    return {
        pid
        for pid, parent in parents.items()
        if parent.product_id == question["product_id"]
        and any(q in normalize(" ".join(parent.section_path) + parent.content) for q in quotes)
    }


def ranker(setup: str, query: str, reranker: str) -> Function:
    if setup == "hybrid":
        return Function(
            name="rrf",
            input_field_names=[],
            function_type=FunctionType.RERANK,
            params={"reranker": "rrf", "k": RRF_K},
        )
    if reranker == "ali":
        return create_cross_encoder_ranker(query)
    return Function(
        name="tei_semantic_ranker",
        input_field_names=["text"],
        function_type=FunctionType.RERANK,
        params={
            "reranker": "model",
            "provider": "tei",
            "queries": [query],
            "endpoint": TEI_ENDPOINT,
            "max_client_batch_size": 32,
            "truncate": True,
        },
    )


def search(setup: str, question: dict, reranker: str) -> list[str]:
    """Parent ids of the top-K child chunks, in rank order (may repeat)."""
    expr = f"product_id == {question['product_id']}"
    if setup == "dense":
        vector = embeddings.embed_query(question["question"])
        hits = vector_store.client.search(
            vector_store.collection_name,
            data=[vector],
            anns_field="dense",
            search_params=vector_store._as_list(vector_store.search_params)[0],
            limit=K,
            filter=expr,
            output_fields=["parent_id"],
        )[0]
        return [hit["entity"]["parent_id"] for hit in hits]

    docs = vector_store.similarity_search(
        question["question"],
        k=K,
        fetch_k=FETCH_K,
        expr=expr,
        reranker=ranker(setup, question["question"], reranker),
    )
    return [doc.metadata["parent_id"] for doc in docs]


def retrieval_metrics(chunk_parents: list[str], gold: set[str]) -> dict:
    ranked = list(dict.fromkeys(chunk_parents))
    rank = next((i + 1 for i, pid in enumerate(ranked) if pid in gold), None)
    return {
        "parents": ranked,
        "gold_rank": rank,
        "hit_at_1": rank == 1,
        "recall_at_5": rank is not None,
        "rr": 1 / rank if rank else 0.0,
    }


def build_context(parent_ids: list[str], parents: dict[str, ParentChunk]) -> str:
    # Same per-section format as the retrieve_insurance_clause tool.
    return "\n\n".join(
        f"section_path: {parents[pid].section_path}\n content:{parents[pid].content}"
        for pid in parent_ids
        if pid in parents
    )


def answer_all(rows: list[dict], parents: dict[str, ParentChunk], model_name: str) -> None:
    model = chat_model(model_name, max_tokens=1024)
    throttle = Throttle(4.5)
    for i, row in enumerate(rows, 1):
        throttle.wait()
        context = build_context(row["parents"], parents)
        response = model.invoke(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": ANSWER_PROMPT.format(question=row["question"], context=context)},
            ]
        )
        row["answer"] = text_of(response).strip()
        if i % 10 == 0:
            print(f"    answered {i}/{len(rows)}", flush=True)


def parse_json_array(text: str) -> list[dict]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    return json.loads(text[start : end + 1])


def judge_all(rows: list[dict], model_name: str, batch_size: int) -> None:
    model = chat_model(model_name, max_tokens=8192)
    throttle = Throttle(15)
    pending = list(rows)
    for attempt in range(3):
        missing = []
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            items = "\n\n".join(
                f"id: {row['id']}\n问题：{row['question']}\n参考答案：{row['reference']}\n模型回答：{row['answer']}"
                for row in batch
            )
            throttle.wait()
            response = model.invoke(JUDGE_PROMPT.format(items=items))
            try:
                verdicts = {v["id"]: v for v in parse_json_array(text_of(response))}
            except (ValueError, KeyError):
                verdicts = {}
            for row in batch:
                verdict = verdicts.get(row["id"])
                if verdict and verdict.get("verdict") in ("correct", "incorrect"):
                    row["judge"] = verdict["verdict"]
                    row["judge_reason"] = verdict.get("reason", "")
                else:
                    missing.append(row)
        if not missing:
            return
        print(f"    judge returned no verdict for {len(missing)} answers, retrying", flush=True)
        pending = missing
    for row in pending:
        row["judge"] = "no_verdict"


def facts_match(answer: str, key_facts: list[list[str]]) -> bool:
    text = normalize(answer)
    return all(any(normalize(alt) in text for alt in fact) for fact in key_facts)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.jsonl")
    parser.add_argument("--setups", default=",".join(SETUPS))
    parser.add_argument("--reranker", choices=["tei", "ali"], default="tei")
    parser.add_argument("--answer-model", help="chat model that writes the answers")
    parser.add_argument("--judge-model", help="chat model that grades the answers")
    parser.add_argument("--judge-batch", type=int, default=25, help="answers graded per judge call")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--out", type=Path, help="where to write per-question results (JSON)")
    args = parser.parse_args()
    if not args.retrieval_only and not (args.answer_model and args.judge_model):
        parser.error("--answer-model and --judge-model are required unless --retrieval-only")

    setups = [s.strip() for s in args.setups.split(",") if s.strip()]
    questions = load_questions(args.questions, args.limit)
    wait_for_index()
    parents = asyncio.run(load_parents())
    gold = {q["id"]: gold_sections(q, parents) for q in questions}
    covered = sum(1 for q in questions if gold[q["id"]])
    print(f"{len(questions)} questions; gold section found in the index for {covered}", flush=True)

    results: dict[str, list[dict]] = {}
    for setup in setups:
        started = time.monotonic()
        rows = []
        for q in questions:
            row = {"id": q["id"], "product_id": q["product_id"], "question": q["question"], "reference": q["answer"]}
            row.update(retrieval_metrics(search(setup, q, args.reranker), gold[q["id"]]))
            row["parent_sections"] = [parents[p].section_path for p in row["parents"] if p in parents]
            rows.append(row)
        print(f"  {setup}: retrieval done in {time.monotonic() - started:.0f}s", flush=True)
        if not args.retrieval_only:
            answer_all(rows, parents, args.answer_model)
            judge_all(rows, args.judge_model, args.judge_batch)
            for row, q in zip(rows, questions):
                row["facts_match"] = facts_match(row["answer"], q["key_facts"])
        results[setup] = rows

    names = {"dense": "dense", "hybrid": "hybrid (RRF)", "hybrid_rerank": f"hybrid + rerank ({args.reranker})"}
    header = f"{'setup':26s} {'Recall@5':>9s} {'Hit@1':>7s} {'MRR@5':>7s}"
    if not args.retrieval_only:
        header += f" {'Answer acc (judge)':>19s} {'Key-fact match':>15s}"
    print()
    print(header)
    summary = {}
    for setup, rows in results.items():
        s = {
            "recall_at_5": mean(r["recall_at_5"] for r in rows),
            "hit_at_1": mean(r["hit_at_1"] for r in rows),
            "mrr_at_5": mean(r["rr"] for r in rows),
        }
        line = f"{names[setup]:26s} {s['recall_at_5']:9.3f} {s['hit_at_1']:7.3f} {s['mrr_at_5']:7.3f}"
        if not args.retrieval_only:
            s["answer_accuracy"] = mean(r["judge"] == "correct" for r in rows)
            s["no_verdict"] = sum(r["judge"] == "no_verdict" for r in rows)
            s["facts_match"] = mean(r["facts_match"] for r in rows)
            line += f" {s['answer_accuracy']:19.3f} {s['facts_match']:15.3f}"
        summary[setup] = s
        print(line)

    out = args.out or EVAL_DIR / "results" / f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "questions": len(questions),
        "gold_in_index": covered,
        "k": K,
        "fetch_k": FETCH_K,
        "rrf_k": RRF_K,
        "reranker": args.reranker,
        "answer_model": args.answer_model,
        "judge_model": args.judge_model,
    }
    out.write_text(
        json.dumps({"meta": meta, "summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nper-question results: {out}")


if __name__ == "__main__":
    main()
