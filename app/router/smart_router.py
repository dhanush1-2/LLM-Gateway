import logging

from app.config import settings
from app.models.request import ChatRequest

logger = logging.getLogger(__name__)

# Keywords that signal a complex request regardless of length
_COMPLEXITY_KEYWORDS = {
    "analyze", "analyse", "explain", "compare", "contrast",
    "reason", "reasoning", "evaluate", "critique", "debate",
    "code", "implement", "algorithm", "architecture", "design",
    "proof", "prove", "derive", "calculate", "solve",
    "summarize", "summarise", "research", "investigate",
}

# Provider → model mappings used by the fallback chain
PROVIDER_MODELS: dict[str, str] = {
    "openai_simple": "gpt-3.5-turbo",
    "openai_complex": "gpt-4o",
    "anthropic": "claude-3-5-sonnet-20241022",
    "gemini": "gemini-1.5-flash",
}

# Ordered fallback chains
SIMPLE_CHAIN = ["openai_simple", "anthropic", "gemini"]
COMPLEX_CHAIN = ["openai_complex", "anthropic", "gemini"]


def _is_complex(request: ChatRequest) -> bool:
    full_text = " ".join(m.content for m in request.messages).lower()
    if len(full_text) >= settings.router_complexity_char_threshold:
        return True
    return any(kw in full_text for kw in _COMPLEXITY_KEYWORDS)


def route(request: ChatRequest) -> list[str]:
    """
    Return an ordered list of provider keys to try (first = primary).
    Honours model_preference if set.
    """
    if request.model_preference:
        pref = request.model_preference.lower()
        if "anthropic" in pref or "claude" in pref:
            return ["anthropic", "openai_complex", "gemini"]
        if "gemini" in pref:
            return ["gemini", "openai_complex", "anthropic"]
        # Any openai / gpt preference
        return ["openai_complex", "anthropic", "gemini"]

    if _is_complex(request):
        logger.debug("Router: complex request → %s", COMPLEX_CHAIN)
        return list(COMPLEX_CHAIN)

    logger.debug("Router: simple request → %s", SIMPLE_CHAIN)
    return list(SIMPLE_CHAIN)
