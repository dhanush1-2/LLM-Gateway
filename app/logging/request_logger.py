import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import asyncpg

from app.config import settings

logger = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None


async def init_pool() -> None:
    global _pool
    try:
        _pool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=5)
        logger.info("PostgreSQL connection pool created")
    except Exception:
        logger.warning("Could not connect to PostgreSQL — request logging disabled", exc_info=True)


async def close_pool() -> None:
    global _pool
    if _pool:
        await _pool.close()
        _pool = None


async def log_request(
    *,
    request_id: str,
    prompt: str,
    response: str,
    provider: str,
    model: str,
    cache_hit: bool,
    latency_ms: int,
    cost_usd: float,
    status_code: int,
) -> None:
    """Fire-and-forget insert. Silently drops the log entry if DB is unavailable."""
    if _pool is None:
        return

    async def _insert() -> None:
        try:
            async with _pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO requests
                        (request_id, timestamp, prompt, response, provider, model,
                         cache_hit, latency_ms, cost_usd, status_code)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                    """,
                    uuid.UUID(request_id),
                    datetime.now(timezone.utc),
                    prompt,
                    response,
                    provider,
                    model,
                    cache_hit,
                    latency_ms,
                    cost_usd,
                    status_code,
                )
        except Exception:
            logger.warning("Failed to log request %s", request_id, exc_info=True)

    asyncio.create_task(_insert())
