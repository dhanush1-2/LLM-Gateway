import asyncio
import logging

import google.generativeai as genai
from google.api_core.exceptions import GoogleAPICallError

from app.config import settings
from app.providers.base import LLMProvider

logger = logging.getLogger(__name__)

_PRICING: dict[str, tuple[float, float]] = {
    "gemini-1.5-flash": (0.00035, 0.00105),
    "gemini-1.5-pro": (0.0035, 0.0105),
}

DEFAULT_MODEL = "gemini-1.5-flash"


def _compute_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = _PRICING.get(model, (0.00035, 0.00105))
    return (input_tokens / 1000) * in_price + (output_tokens / 1000) * out_price


def _to_gemini_messages(messages: list[dict]) -> list[dict]:
    """Convert OpenAI-style messages to Gemini content format."""
    result = []
    for m in messages:
        role = "user" if m["role"] in ("user", "system") else "model"
        result.append({"role": role, "parts": [m["content"]]})
    # Gemini requires conversation to start with user role
    if result and result[0]["role"] != "user":
        result.insert(0, {"role": "user", "parts": ["Hello"]})
    return result


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self._model_name = model
        genai.configure(api_key=settings.google_api_key)
        self._model = genai.GenerativeModel(model)

    @property
    def model(self) -> str:
        return self._model_name

    async def complete(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> tuple[str, float, str]:
        gemini_messages = _to_gemini_messages(messages)
        generation_config = genai.types.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
        )

        try:
            resp = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self._model.generate_content(
                        gemini_messages,
                        generation_config=generation_config,
                    ),
                ),
                timeout=30.0,
            )
        except asyncio.TimeoutError:
            raise TimeoutError(f"Gemini request timed out for model {self._model_name}")
        except GoogleAPICallError as exc:
            raise RuntimeError(f"Gemini API error: {exc}") from exc

        content = resp.text or ""
        # Gemini usage metadata
        usage = getattr(resp, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
        output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0
        cost = _compute_cost(self._model_name, input_tokens, output_tokens)
        return content, cost, self._model_name
