import asyncio
import logging

import tiktoken
from openai import AsyncOpenAI, APIStatusError, APITimeoutError

from app.config import settings
from app.providers.base import LLMProvider

logger = logging.getLogger(__name__)

# Pricing per 1k tokens (input, output) — update as needed
_PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.005, 0.015),
    "gpt-4-turbo": (0.01, 0.03),
    "gpt-3.5-turbo": (0.0005, 0.0015),
}

SIMPLE_MODEL = "gpt-3.5-turbo"
COMPLEX_MODEL = "gpt-4o"


def _compute_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = _PRICING.get(model, (0.005, 0.015))
    return (prompt_tokens / 1000) * in_price + (completion_tokens / 1000) * out_price


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str = COMPLEX_MODEL) -> None:
        self._model = model
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)

    @property
    def model(self) -> str:
        return self._model

    async def complete(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> tuple[str, float, str]:
        try:
            resp = await asyncio.wait_for(
                self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                ),
                timeout=30.0,
            )
        except asyncio.TimeoutError:
            raise TimeoutError(f"OpenAI request timed out for model {self._model}")
        except APITimeoutError:
            raise TimeoutError(f"OpenAI API timeout for model {self._model}")
        except APIStatusError as exc:
            raise RuntimeError(f"OpenAI API error {exc.status_code}: {exc.message}") from exc

        content = resp.choices[0].message.content or ""
        usage = resp.usage
        cost = _compute_cost(self._model, usage.prompt_tokens, usage.completion_tokens)
        return content, cost, self._model
