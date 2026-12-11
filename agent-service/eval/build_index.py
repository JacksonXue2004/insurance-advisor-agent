"""Build the knowledge base for the evaluation using free services only.

Same steps as scripts/ingest_rag.py (MinerU -> LLM Markdown clean-up ->
RAGPipeline chunking -> Milvus + PostgreSQL), with these changes:
1. PDFs are parsed by MinerU's token-free flash API, 20 pages per request
   (its limit), instead of the token API.
2. The Markdown clean-up uses the same prompt on a model set by --cleanup-model
   and EVAL_LLM_* (see eval/llm.py) instead of DeepSeek, without the
   10,000-token output cap. Documents longer than 15,000 characters are
   cleaned in parts split at headings, because in one call the model dropped
   most of the long disease lists. A part that loses more than 15% of its text
   is cleaned again in two halves.
3. Parsed and cleaned Markdown is cached in data/processed/, so each PDF is
   parsed and cleaned once (products 4/5 and 10/11 share a PDF).
Chunking and storage reuse RAGPipeline unchanged.

Usage, from agent-service/:
    uv run python -m eval.build_index --cleanup-model gemini-3.1-flash-lite
"""

import argparse
import asyncio
import re
import time
from pathlib import Path

from langchain_core.embeddings import Embeddings
from mineru import MinerU
from ollama import ResponseError
from pypdf import PdfReader

from app.core.config import APP_ROOT
from app.infra.database import AsyncSessionFactory
from app.modules.product.service import ProductService
from app.rag import vector_store
from app.rag.pipeline import MARKDOWN_OPTIMIZATION_PROMPT, RAGPipeline
from eval.llm import Throttle, chat_model, text_of
from eval.textnorm import normalize

KB_DIR = APP_ROOT / "data" / "raw" / "kb"
CACHE_DIR = APP_ROOT / "data" / "processed"
FLASH_MAX_PAGES = 20
PART_CHARS = 15000
MIN_KEPT = 0.85
SEPARATORS = [(r"\n(?=#{1,6} )", "\n"), (r"\n\n", "\n\n"), (r"(?<=</tr>)", "")]
CONTINUATION_NOTE = "\n- 这是同一份条款的后续部分，前面没有目录或正文之前的内容，请完整保留输入中的所有条款。"


def parse_pdf(pdf: Path) -> str:
    cached = CACHE_DIR / "mineru" / f"{pdf.stem}.md"
    if cached.exists():
        return cached.read_text(encoding="utf-8")

    page_count = len(PdfReader(pdf).pages)
    parts = []
    with MinerU() as client:
        for start in range(1, page_count + 1, FLASH_MAX_PAGES):
            end = min(start + FLASH_MAX_PAGES - 1, page_count)
            result = client.flash_extract(str(pdf), page_range=f"{start}-{end}", timeout=900)
            if result.state != "done" or not result.markdown:
                raise RuntimeError(f"MinerU failed on {pdf.name} pages {start}-{end}: {result.error}")
            parts.append(result.markdown.strip())
            print(f"  parsed {pdf.name} pages {start}-{end}", flush=True)

    markdown = "\n\n".join(parts)
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(markdown, encoding="utf-8")
    return markdown


def split_parts(text: str, limit: int = PART_CHARS, level: int = 0) -> list[str]:
    """Split at headings, then blank lines, then table rows, into parts of at most `limit` characters."""
    if len(text) <= limit:
        return [text]
    if level == len(SEPARATORS):
        return [text[i : i + limit] for i in range(0, len(text), limit)]
    pattern, joiner = SEPARATORS[level]
    parts, current = [], ""
    for piece in re.split(pattern, text):
        if len(piece) > limit:
            if current:
                parts.append(current)
                current = ""
            parts.extend(split_parts(piece, limit, level + 1))
        elif current and len(current) + len(joiner) + len(piece) > limit:
            parts.append(current)
            current = piece
        else:
            current = f"{current}{joiner}{piece}" if current else piece
    if current:
        parts.append(current)
    return parts


def kept_share(source: str, cleaned: str) -> float:
    return len(normalize(cleaned)) / max(1, len(normalize(source)))


def clean_part(model, throttle: Throttle, markdown: str, continuation: bool) -> str:
    prompt = MARKDOWN_OPTIMIZATION_PROMPT + (CONTINUATION_NOTE if continuation else "")
    throttle.wait()
    response = model.invoke(
        [
            {"role": "system", "content": prompt},
            {"role": "user", "content": markdown},
        ]
    )
    finish = response.response_metadata.get("finish_reason")
    if finish != "stop":
        raise RuntimeError(f"clean-up stopped with finish_reason={finish}")
    return text_of(response).strip()


def clean_markdown(pdf: Path, raw: str, model_name: str, reasoning_effort: str | None = None) -> str:
    cached = CACHE_DIR / "clean" / f"{pdf.stem}.md"
    if cached.exists():
        return cached.read_text(encoding="utf-8")

    started = time.monotonic()
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    model = chat_model(model_name, max_tokens=65536, **extra)
    throttle = Throttle(4.5)
    cleaned = []
    for i, part in enumerate(split_parts(raw)):
        text = clean_part(model, throttle, part, continuation=i > 0)
        kept = kept_share(part, text)
        if kept < MIN_KEPT:
            halves = split_parts(part, len(part) // 2 + 1)
            retry = "\n\n".join(
                clean_part(model, throttle, half, continuation=i > 0 or j > 0) for j, half in enumerate(halves)
            )
            print(f"    part {i + 1} kept {kept:.0%}, again in {len(halves)} pieces: {kept_share(part, retry):.0%}", flush=True)
            if kept_share(part, retry) > kept:
                text, kept = retry, kept_share(part, retry)
        print(f"    part {i + 1}: {len(part)} -> {len(text)} chars, kept {kept:.0%}", flush=True)
        cleaned.append(text)
    markdown = "\n\n".join(cleaned)
    print(f"  cleaned {pdf.name}: {len(raw)} -> {len(markdown)} chars, kept {kept_share(raw, markdown):.0%}, "
          f"{time.monotonic() - started:.0f}s", flush=True)

    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_text(markdown, encoding="utf-8")
    return markdown


class BatchedEmbeddings(Embeddings):
    """The app's embedding model, called in small batches with retries.

    On Windows, Ollama sometimes answered a large /api/embed batch with
    "connection refused" from its model runner.
    """

    def __init__(self, inner: Embeddings, batch_size: int = 16, attempts: int = 5):
        self._inner = inner
        self._batch_size = batch_size
        self._attempts = attempts

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            for attempt in range(self._attempts):
                try:
                    vectors.extend(self._inner.embed_documents(batch))
                    break
                except ResponseError:
                    if attempt == self._attempts - 1:
                        raise
                    time.sleep(2**attempt)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._inner.embed_query(text)


class CachedPipeline(RAGPipeline):
    """RAGPipeline with the parse and clean-up step replaced; chunking and storage unchanged."""

    def __init__(self, store, cleanup_model: str, reasoning_effort: str | None):
        super().__init__(store)
        self._cleanup_model = cleanup_model
        self._reasoning_effort = reasoning_effort

    def _parse_and_optimize(self, clause_name: str) -> str:
        pdf = KB_DIR / clause_name
        return clean_markdown(pdf, parse_pdf(pdf), self._cleanup_model, self._reasoning_effort)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cleanup-model", required=True, help="chat model for the Markdown clean-up")
    parser.add_argument("--reasoning-effort", default=None, help="passed to the clean-up model if set")
    parser.add_argument("--stage", choices=["parse", "clean", "all"], default="all",
                        help="parse: MinerU only; clean: parse + clean-up; all: also write Milvus and PostgreSQL")
    args = parser.parse_args()

    async with AsyncSessionFactory() as session:
        products = await ProductService(session).list_product()
    print(f"{len(products)} products", flush=True)

    if args.stage in ("parse", "clean"):
        for pdf in sorted({KB_DIR / p.clause_name for p in products}):
            raw = parse_pdf(pdf)
            if args.stage == "clean":
                clean_markdown(pdf, raw, args.cleanup_model, args.reasoning_effort)
        return

    vector_store.embedding_func = BatchedEmbeddings(vector_store.embedding_func)
    pipeline = CachedPipeline(vector_store, args.cleanup_model, args.reasoning_effort)
    try:
        for product in products:
            await pipeline.ingest(product)
            print(f"ingested product {product.id} {product.name}", flush=True)
    finally:
        pipeline.close()
        vector_store.client.close()


if __name__ == "__main__":
    asyncio.run(main())
