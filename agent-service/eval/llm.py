"""Chat models used by the evaluation.

Any OpenAI-compatible endpoint works. Set:
    EVAL_LLM_BASE_URL  e.g. https://generativelanguage.googleapis.com/v1beta/openai/
    EVAL_LLM_API_KEY
The model name is passed per call site (clean-up, answer and judge models).
"""

import os
import time

from langchain_openai import ChatOpenAI


def chat_model(model: str, max_tokens: int | None = None, **kwargs) -> ChatOpenAI:
    base_url = os.environ.get("EVAL_LLM_BASE_URL")
    api_key = os.environ.get("EVAL_LLM_API_KEY")
    if not base_url or not api_key:
        raise RuntimeError("Set EVAL_LLM_BASE_URL and EVAL_LLM_API_KEY first.")
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        max_tokens=max_tokens,
        max_retries=8,
        timeout=900,
        **kwargs,
    )


class Throttle:
    """Keeps at least `interval` seconds between calls (free tiers limit requests per minute)."""

    def __init__(self, interval: float):
        self._interval = interval
        self._last = 0.0

    def wait(self) -> None:
        delay = self._last + self._interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


def text_of(message) -> str:
    """Message content as plain text (some providers return a list of content blocks)."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )
