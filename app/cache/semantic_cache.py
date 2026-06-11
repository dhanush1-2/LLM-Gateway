import hashlib
import json
import logging
import time

import redis.asyncio as aioredis

from app.cache.embeddings import embed, cosine_similarity
from app.config import settings

logger = logging.getLogger(__name__)

# Redis key prefixes
_ENTRY_PREFIX = "cache:entry:"
_INDEX_KEY = "cache:index"  # sorted set of all entry keys (score = created_at)
MAX_CACHE_ENTRIES = 10_000


def _prompt_key(prompt_text: str) -> str:
    sha = hashlib.sha256(prompt_text.encode()).hexdigest()
    return f"{_ENTRY_PREFIX}{sha}"


class SemanticCache:
    def __init__(self, redis_client: aioredis.Redis) -> None:
        self._redis = redis_client
        self._threshold = settings.cache_similarity_threshold
        self._ttl = settings.cache_ttl_seconds

    async def get(self, prompt_text: str) -> tuple[str, float] | None:
        """
        Return (cached_response, similarity_score) if a similar prompt was cached,
        else None. Falls back gracefully if Redis is unavailable.
        """
        try:
            query_embedding = embed(prompt_text)
            # Scan all cache entries and find closest match
            # For production with redis-stack, this would use FT.SEARCH KNN;
            # here we use a Redis SCAN + client-side similarity (works for < 10k entries)
            best_score = 0.0
            best_response: str | None = None

            async for key in self._redis.scan_iter(f"{_ENTRY_PREFIX}*", count=200):
                raw = await self._redis.get(key)
                if raw is None:
                    continue
                entry = json.loads(raw)
                score = cosine_similarity(query_embedding, entry["embedding"])
                if score > best_score:
                    best_score = score
                    best_response = entry["response"]

            if best_response is not None and best_score >= self._threshold:
                logger.debug("Cache hit with similarity %.4f", best_score)
                return best_response, best_score

            logger.debug("Cache miss (best similarity %.4f < threshold %.4f)", best_score, self._threshold)
            return None
        except Exception:
            logger.warning("SemanticCache.get failed — skipping cache", exc_info=True)
            return None

    async def set(self, prompt_text: str, response: str) -> None:
        """Store a prompt-response pair with its embedding. Fire-and-forget safe."""
        try:
            embedding = embed(prompt_text)
            key = _prompt_key(prompt_text)
            entry = {
                "response": response,
                "embedding": embedding,
                "created_at": time.time(),
            }
            pipe = self._redis.pipeline()
            pipe.set(key, json.dumps(entry), ex=self._ttl)
            pipe.zadd(_INDEX_KEY, {key: time.time()})
            await pipe.execute()

            # Evict oldest entries beyond MAX_CACHE_ENTRIES (LRU by insertion time)
            count = await self._redis.zcard(_INDEX_KEY)
            if count > MAX_CACHE_ENTRIES:
                oldest = await self._redis.zrange(_INDEX_KEY, 0, count - MAX_CACHE_ENTRIES - 1)
                if oldest:
                    await self._redis.delete(*oldest)
                    await self._redis.zrem(_INDEX_KEY, *oldest)
        except Exception:
            logger.warning("SemanticCache.set failed — skipping cache write", exc_info=True)
