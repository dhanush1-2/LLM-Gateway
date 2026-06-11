import json
import pytest
from unittest.mock import AsyncMock, patch

from app.cache.semantic_cache import SemanticCache
from app.config import settings


SAMPLE_EMBEDDING = [0.1] * 384


@pytest.fixture
def cache(fake_redis):
    return SemanticCache(fake_redis)


class TestSemanticCache:
    @pytest.mark.asyncio
    async def test_cache_miss_returns_none(self, cache):
        with patch("app.cache.semantic_cache.embed", return_value=SAMPLE_EMBEDDING):
            result = await cache.get("What is the capital of France?")
        assert result is None

    @pytest.mark.asyncio
    async def test_cache_set_and_hit(self, cache):
        prompt = "What is the capital of France?"
        response = "Paris"

        # Patch embed to return a deterministic vector
        with patch("app.cache.semantic_cache.embed", return_value=SAMPLE_EMBEDDING):
            await cache.set(prompt, response)
            result = await cache.get(prompt)

        assert result is not None
        cached_text, score = result
        assert cached_text == response
        assert score >= settings.cache_similarity_threshold

    @pytest.mark.asyncio
    async def test_cache_miss_below_threshold(self, cache):
        """Two very different embeddings should not match."""
        embedding_a = [1.0] + [0.0] * 383
        embedding_b = [0.0] * 383 + [1.0]

        with patch("app.cache.semantic_cache.embed", return_value=embedding_a):
            await cache.set("Prompt A", "Response A")

        with patch("app.cache.semantic_cache.embed", return_value=embedding_b):
            result = await cache.get("Totally different prompt B")

        assert result is None

    @pytest.mark.asyncio
    async def test_cache_graceful_degradation_on_redis_error(self):
        """SemanticCache should return None if Redis raises an exception."""
        broken_redis = AsyncMock()
        broken_redis.scan_iter.side_effect = ConnectionError("Redis down")
        cache = SemanticCache(broken_redis)

        with patch("app.cache.semantic_cache.embed", return_value=SAMPLE_EMBEDDING):
            result = await cache.get("Any prompt")
        assert result is None
