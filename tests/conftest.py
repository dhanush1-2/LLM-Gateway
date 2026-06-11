import asyncio
import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock

import redis.asyncio as aioredis


@pytest.fixture(scope="session")
def event_loop():
    """Use a single event loop for the whole test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def fake_redis():
    """In-memory dict-based fake Redis for unit tests."""
    store: dict = {}
    zsets: dict = {}

    mock = AsyncMock(spec=aioredis.Redis)

    async def _get(key):
        return store.get(key)

    async def _set(key, value, ex=None, nx=False):
        if nx and key in store:
            return None
        store[key] = value
        return True

    async def _delete(*keys):
        for k in keys:
            store.pop(k, None)

    async def _ping():
        return True

    async def _zadd(key, mapping, *args, **kwargs):
        if key not in zsets:
            zsets[key] = {}
        zsets[key].update(mapping)
        return len(mapping)

    async def _zcard(key):
        return len(zsets.get(key, {}))

    async def _zrange(key, start, stop, *args, **kwargs):
        members = list(sorted(zsets.get(key, {}).items(), key=lambda x: x[1]))
        return [m[0].encode() if isinstance(m[0], str) else m[0] for m in members[start:stop + 1 if stop >= 0 else None]]

    async def _zremrangebyscore(key, min_score, max_score):
        if key not in zsets:
            return 0
        to_remove = [m for m, s in zsets[key].items() if min_score <= s <= max_score]
        for m in to_remove:
            del zsets[key][m]
        return len(to_remove)

    async def _zrem(key, *members):
        for m in members:
            zsets.get(key, {}).pop(m, None)

    async def _expire(key, seconds):
        return True

    async def _scan_iter(pattern, count=100):
        import fnmatch
        prefix = pattern.replace("*", "")
        for k in list(store.keys()):
            if k.startswith(prefix):
                yield k.encode() if isinstance(k, str) else k

    pipeline_mock = MagicMock()

    async def _pipeline_execute():
        return []

    pipeline_mock.__aenter__ = AsyncMock(return_value=pipeline_mock)
    pipeline_mock.__aexit__ = AsyncMock(return_value=False)
    pipeline_mock.execute = AsyncMock(side_effect=_pipeline_execute)
    pipeline_mock.set = MagicMock(return_value=pipeline_mock)
    pipeline_mock.zadd = MagicMock(return_value=pipeline_mock)
    pipeline_mock.zremrangebyscore = MagicMock(return_value=pipeline_mock)
    pipeline_mock.zcard = MagicMock(return_value=pipeline_mock)
    pipeline_mock.expire = MagicMock(return_value=pipeline_mock)
    pipeline_mock.delete = MagicMock(return_value=pipeline_mock)
    pipeline_mock.zrem = MagicMock(return_value=pipeline_mock)

    mock.get = AsyncMock(side_effect=_get)
    mock.set = AsyncMock(side_effect=_set)
    mock.delete = AsyncMock(side_effect=_delete)
    mock.ping = AsyncMock(side_effect=_ping)
    mock.zadd = AsyncMock(side_effect=_zadd)
    mock.zcard = AsyncMock(side_effect=_zcard)
    mock.zrange = AsyncMock(side_effect=_zrange)
    mock.zremrangebyscore = AsyncMock(side_effect=_zremrangebyscore)
    mock.zrem = AsyncMock(side_effect=_zrem)
    mock.expire = AsyncMock(side_effect=_expire)
    mock.scan_iter = _scan_iter
    mock.pipeline = MagicMock(return_value=pipeline_mock)

    return mock
