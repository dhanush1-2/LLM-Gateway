from abc import ABC, abstractmethod


class LLMProvider(ABC):
    name: str = ""

    @abstractmethod
    async def complete(
        self,
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> tuple[str, float, str]:
        """Return (response_text, cost_usd, model_name)."""
