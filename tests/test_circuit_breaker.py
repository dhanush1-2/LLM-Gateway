import time
import pytest
from unittest.mock import AsyncMock, patch

from app.circuit_breaker.breaker import BreakerState, CircuitBreaker


@pytest.fixture
def breaker(fake_redis):
    return CircuitBreaker("openai", fake_redis)


class TestCircuitBreaker:
    @pytest.mark.asyncio
    async def test_initially_closed_and_allows_requests(self, breaker):
        assert await breaker.is_allowed() is True

    @pytest.mark.asyncio
    async def test_opens_after_failure_threshold(self, breaker):
        threshold = breaker._failure_threshold
        for _ in range(threshold):
            await breaker.record_failure()

        state = await breaker.get_state()
        assert state == BreakerState.OPEN

    @pytest.mark.asyncio
    async def test_open_breaker_blocks_requests(self, breaker):
        for _ in range(breaker._failure_threshold):
            await breaker.record_failure()

        # Set a far-future open time so timeout hasn't expired
        with patch("app.circuit_breaker.breaker.time.time", return_value=time.time() + 1):
            allowed = await breaker.is_allowed()
        assert allowed is False

    @pytest.mark.asyncio
    async def test_transitions_to_half_open_after_timeout(self, breaker):
        for _ in range(breaker._failure_threshold):
            await breaker.record_failure()

        # Simulate open timeout elapsed
        far_past = str(time.time() - breaker._open_timeout - 1)
        await breaker._redis.set(f"{breaker._state_key}:since", far_past.encode())

        allowed = await breaker.is_allowed()
        assert allowed is True
        state = await breaker.get_state()
        assert state == BreakerState.HALF_OPEN

    @pytest.mark.asyncio
    async def test_success_after_half_open_resets_to_closed(self, breaker):
        for _ in range(breaker._failure_threshold):
            await breaker.record_failure()

        # Force to HALF_OPEN state
        await breaker._set_state(BreakerState.HALF_OPEN)
        await breaker.record_success()

        state = await breaker.get_state()
        assert state == BreakerState.CLOSED

    @pytest.mark.asyncio
    async def test_failure_count_does_not_exceed_threshold_on_old_events(self, breaker):
        """Failures older than the window should not count."""
        # Manually insert a failure with a very old timestamp
        old_ts = time.time() - breaker._window - 1
        await breaker._redis.zadd(breaker._failures_key, {str(old_ts): old_ts})

        # One fresh failure — should not open the breaker (threshold > 1)
        await breaker.record_failure()
        state = await breaker.get_state()
        assert state == BreakerState.CLOSED
