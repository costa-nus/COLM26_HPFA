from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI
from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Generation:
    text: str
    finish_reason: str | None = None


class ChatClient:
    """Small retrying client for OpenAI-compatible chat-completion servers."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        env_prefix: str = "HPFA",
        timeout: float = 300,
        retries: int = 3,
    ) -> None:
        self.base_url = base_url or os.getenv(f"{env_prefix}_BASE_URL")
        self.api_key = api_key or os.getenv(f"{env_prefix}_API_KEY", "EMPTY")
        self.model = model or os.getenv(f"{env_prefix}_MODEL")
        if not self.base_url or not self.model:
            raise ValueError(
                f"Set {env_prefix}_BASE_URL and {env_prefix}_MODEL, or pass them explicitly."
            )
        self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=timeout)
        self.retries = retries

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        n: int = 1,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> list[Generation]:
        error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=n,
                    seed=seed,
                    extra_body=extra_body,
                )
                return [
                    Generation(choice.message.content or "", choice.finish_reason)
                    for choice in response.choices
                ]
            except Exception as exc:  # the SDK exposes backend-specific errors
                error = exc
                if attempt + 1 < self.retries:
                    time.sleep(min(2**attempt, 8))
        assert error is not None
        raise RuntimeError(f"Inference failed after {self.retries} attempts: {error}") from error


def user_message(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]
