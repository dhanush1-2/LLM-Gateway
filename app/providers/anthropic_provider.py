import asyncio
import logging

import anthropic as anthropic_sdk
from anthropic import AsyncAnthropic, APIStatusError, APITimeoutError

from app.config import settings
from app.providers.base import LLMProvider

logger = logging.getLogger(__name__)

_PRICING: dict[str, tuple[float, float]] = {
    "claude-3-5-sonnet-20241022": (0.003, 0.015),
    "claude-3-haiku-20240307": (0.00025, 0.00125),
}

DEFAULT_MODEL = "claude-3-5-sonnet-20241022"


def _compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = _PRICING.get(model, (0.003, 0.015))
    return (input_tokens / 1000) * in_price + (output_tokens / 1000) * out_price


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self._model = model
        self._client = AsyncAnthropic(api_key=settings.anthropic_api_key)

    @property
    def model(self) -> str:
        return self._model

    async def complete(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> tuple[str, float, str]:
        # Anthropic separates system messages
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        chat_messages = [m for m in messages if m["role"] != "system"]
        system_prompt = "\n".join(system_parts) if system_parts else anthropic_sdk.NOT_GIVEN

        try:
            resp = await asyncio.wait_for(
                self._client.messages.create(
                    model=self._model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system_prompt,
                    messages=chat_messages,
                ),
                timeout=30.0,
            )
        except asyncio.TimeoutError:
            raise TimeoutError(f"Anthropic request timed out for model {self._model}")
        except APITimeoutError:
            raise TimeoutError(f"Anthropic API timeout for model {self._model}")
        except APIStatusError as exc:
            raise RuntimeError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc

        content = resp.content[0].text if resp.content else ""
        cost = _compute_cost(self._model, resp.usage.input_tokens, resp.usage.output_tokens)
        return content, cost, self._model
