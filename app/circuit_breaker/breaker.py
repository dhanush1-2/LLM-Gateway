import logging
import time
from enum import Enum

import redis.asyncio as aioredis

from app.config import settings

logger = logging.getLogger(__name__)


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


# Redis key templates
_STATE_KEY = "cb:{provider}:state"
_FAILURES_KEY = "cb:{provider}:failures"  # sorted set; member = timestamp, score = timestamp
_HALF_OPEN_LOCK = "cb:{provider}:half_open_lock"


class CircuitBreaker:
    """
    One instance per provider, state persisted in Redis so it is shared
    across multiple gateway replicas.
    """

    def __init__(self, provider: str, redis_client: aioredis.Redis) -> None:
        self._provider = provider
        self._redis = redis_client
        self._failure_threshold = settings.circuit_breaker_failure_threshold
        self._window = settings.circuit_breaker_window_seconds
        self._open_timeout = settings.circuit_breaker_open_timeout_seconds

    # ------------------------------------------------------------------ #
    # Keys                                                                 #
    # ------------------------------------------------------------------ #

    @property
    def _state_key(self) -> str:
        return _STATE_KEY.format(provider=self._provider)

    @property
    def _failures_key(self) -> str:
        return _FAILURES_KEY.format(provider=self._provider)

    @property
    def _half_open_lock_key(self) -> str:
        return _HALF_OPEN_LOCK.format(provider=self._provider)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    async def is_allowed(self) -> bool:
        """Return True if a request may proceed through this provider."""
        try:
            state = await self._get_state()

            if state == BreakerState.CLOSED:
                return True

            if state == BreakerState.OPEN:
                # Transition to HALF_OPEN if the open-timeout has expired
                open_since = await self._redis.get(f"{self._state_key}:since")
                if open_since and (time.time() - float(open_since)) >= self._open_timeout:
                    await self._set_state(BreakerState.HALF_OPEN)
                    logger.info("CircuitBreaker[%s] OPEN → HALF_OPEN", self._provider)
                    return True
                return False

            if state == BreakerState.HALF_OPEN:
                # Only one probe request allowed; use Redis SET NX as a lock
                acquired = await self._redis.set(
                    self._half_open_lock_key, "1", nx=True, ex=self._open_timeout
                )
                return bool(acquired)

        except Exception:
            logger.warning("CircuitBreaker[%s].is_allowed failed — defaulting to allowed", self._provider, exc_info=True)
            return True

        return False

    async def record_success(self) -> None:
        """Called after a successful provider response."""
        try:
            state = await self._get_state()
            if state in (BreakerState.HALF_OPEN, BreakerState.OPEN):
                await self._reset()
                logger.info("CircuitBreaker[%s] → CLOSED (success)", self._provider)
        except Exception:
            logger.warning("CircuitBreaker[%s].record_success failed", self._provider, exc_info=True)

    async def record_failure(self) -> None:
        """Called after a provider error."""
        try:
            now = time.time()
            window_start = now - self._window

            pipe = self._redis.pipeline()
            # Add failure timestamp; prune old entries outside the window
            pipe.zadd(self._failures_key, {str(now): now})
            pipe.zremrangebyscore(self._failures_key, "-inf", window_start)
            pipe.zcard(self._failures_key)
            pipe.expire(self._failures_key, self._window * 2)
            results = await pipe.execute()
            failure_count = results[2]

            logger.debug(
                "CircuitBreaker[%s] failures in window: %d / %d",
                self._provider, failure_count, self._failure_threshold,
            )

            if failure_count >= self._failure_threshold:
                state = await self._get_state()
                if state == BreakerState.CLOSED:
                    await self._set_state(BreakerState.OPEN)
                    logger.warning(
                        "CircuitBreaker[%s] CLOSED → OPEN (%d failures in %ds)",
                        self._provider, failure_count, self._window,
                    )
        except Exception:
            logger.warning("CircuitBreaker[%s].record_failure failed", self._provider, exc_info=True)

    async def get_state(self) -> BreakerState:
        try:
            return await self._get_state()
        except Exception:
            return BreakerState.CLOSED

    # ------------------------------------------------------------------ #
    # Internals                                                            #
    # ------------------------------------------------------------------ #

    async def _get_state(self) -> BreakerState:
        raw = await self._redis.get(self._state_key)
        if raw is None:
            return BreakerState.CLOSED
        return BreakerState(raw.decode() if isinstance(raw, bytes) else raw)

    async def _set_state(self, state: BreakerState) -> None:
        pipe = self._redis.pipeline()
        pipe.set(self._state_key, state.value)
        if state == BreakerState.OPEN:
            pipe.set(f"{self._state_key}:since", str(time.time()))
        await pipe.execute()

    async def _reset(self) -> None:
        pipe = self._redis.pipeline()
        pipe.delete(self._state_key)
        pipe.delete(self._failures_key)
        pipe.delete(self._half_open_lock_key)
        pipe.delete(f"{self._state_key}:since")
        await pipe.execute()


class BreakerRegistry:
    """Holds one CircuitBreaker per provider, shared via Redis."""

    def __init__(self, redis_client: aioredis.Redis) -> None:
        self._redis = redis_client
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, provider: str) -> CircuitBreaker:
        if provider not in self._breakers:
            self._breakers[provider] = CircuitBreaker(provider, self._redis)
        return self._breakers[provider]
