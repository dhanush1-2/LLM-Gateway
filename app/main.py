import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager

import redis.asyncio as aioredis
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.cache.semantic_cache import SemanticCache
from app.circuit_breaker.breaker import BreakerRegistry, BreakerState
from app.config import settings
from app.logging.request_logger import close_pool, init_pool, log_request
from app.metrics.prometheus import (
    cache_hits_total,
    cache_misses_total,
    circuit_breaker_state,
    http_requests_total,
    llm_cost_dollars,
    llm_latency_seconds,
    provider_errors_total,
)
from app.models.request import ChatRequest
from app.models.response import ChatResponse
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.gemini_provider import GeminiProvider
from app.providers.openai_provider import OpenAIProvider
from app.router.smart_router import PROVIDER_MODELS, route

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application state (initialised in lifespan)
# ---------------------------------------------------------------------------

_redis: aioredis.Redis | None = None
_cache: SemanticCache | None = None
_breakers: BreakerRegistry | None = None

_providers: dict = {}


def _build_providers() -> dict:
    return {
        "openai_simple": OpenAIProvider(model="gpt-3.5-turbo"),
        "openai_complex": OpenAIProvider(model="gpt-4o"),
        "anthropic": AnthropicProvider(),
        "gemini": GeminiProvider(),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _redis, _cache, _breakers, _providers

    # Redis
    try:
        _redis = aioredis.from_url(settings.redis_url, decode_responses=False)
        await _redis.ping()
        logger.info("Connected to Redis at %s", settings.redis_url)
    except Exception:
        logger.warning("Redis unavailable — caching and circuit breakers will be skipped", exc_info=True)
        _redis = None

    _cache = SemanticCache(_redis) if _redis else None
    _breakers = BreakerRegistry(_redis) if _redis else None
    _providers = _build_providers()

    # PostgreSQL
    await init_pool()

    yield

    await close_pool()
    if _redis:
        await _redis.aclose()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="LLM Gateway",
    description="Semantic caching + circuit breaker + fallback routing for LLM APIs",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _messages_to_prompt_text(messages: list) -> str:
    return "\n".join(f"{m.role}: {m.content}" for m in messages)


def _messages_to_dicts(messages: list) -> list[dict]:
    return [{"role": m.role, "content": m.content} for m in messages]


async def _update_breaker_metrics() -> None:
    if _breakers is None:
        return
    state_map = {BreakerState.CLOSED: 0, BreakerState.OPEN: 1, BreakerState.HALF_OPEN: 2}
    for key in list(_providers.keys()):
        # Normalize provider key to base name (openai_simple → openai)
        provider_name = key.split("_")[0]
        breaker = _breakers.get(provider_name)
        state = await breaker.get_state()
        circuit_breaker_state.labels(provider=provider_name).set(state_map.get(state, 0))


# ---------------------------------------------------------------------------
# Main completion endpoint
# ---------------------------------------------------------------------------

@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(request: ChatRequest) -> ChatResponse:
    start_time = time.monotonic()
    request_id = str(uuid.uuid4())
    prompt_text = _messages_to_prompt_text(request.messages)
    messages_dicts = _messages_to_dicts(request.messages)

    # 1. Semantic cache lookup
    if _cache:
        cached = await _cache.get(prompt_text)
        if cached:
            cached_response, similarity = cached
            latency_ms = int((time.monotonic() - start_time) * 1000)
            cache_hits_total.inc()
            http_requests_total.labels(
                method="POST", endpoint="/v1/chat/completions",
                provider="cache", cache_hit="true",
            ).inc()
            asyncio.create_task(
                log_request(
                    request_id=request_id,
                    prompt=prompt_text,
                    response=cached_response,
                    provider="cache",
                    model="cache",
                    cache_hit=True,
                    latency_ms=latency_ms,
                    cost_usd=0.0,
                    status_code=200,
                )
            )
            return ChatResponse(
                content=cached_response,
                provider_used="cache",
                model_used="cache",
                cache_hit=True,
                latency_ms=latency_ms,
                cost_usd=0.0,
                request_id=request_id,
            )

    cache_misses_total.inc()

    # 2. Route → fallback chain
    provider_chain = route(request)
    last_error: Exception | None = None
    result_content: str | None = None
    result_cost = 0.0
    result_model = ""
    used_provider_key = ""

    for provider_key in provider_chain:
        provider = _providers.get(provider_key)
        if provider is None:
            continue

        # Determine the breaker name (strip variant suffix)
        breaker_name = provider_key.split("_")[0]
        breaker = _breakers.get(breaker_name) if _breakers else None

        if breaker and not await breaker.is_allowed():
            logger.info("CircuitBreaker[%s] OPEN — skipping provider %s", breaker_name, provider_key)
            provider_errors_total.labels(provider=breaker_name, error_type="circuit_open").inc()
            continue

        try:
            llm_start = time.monotonic()
            content, cost, model_name = await provider.complete(
                messages=messages_dicts,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
            )
            llm_elapsed = time.monotonic() - llm_start

            llm_latency_seconds.labels(provider=breaker_name).observe(llm_elapsed)
            llm_cost_dollars.labels(provider=breaker_name).observe(cost)

            if breaker:
                await breaker.record_success()

            result_content = content
            result_cost = cost
            result_model = model_name
            used_provider_key = provider_key
            break

        except Exception as exc:
            last_error = exc
            logger.warning("Provider %s failed: %s", provider_key, exc)
            provider_errors_total.labels(provider=breaker_name, error_type=type(exc).__name__).inc()
            if breaker:
                await breaker.record_failure()

    await _update_breaker_metrics()

    if result_content is None:
        latency_ms = int((time.monotonic() - start_time) * 1000)
        asyncio.create_task(
            log_request(
                request_id=request_id,
                prompt=prompt_text,
                response="",
                provider="none",
                model="none",
                cache_hit=False,
                latency_ms=latency_ms,
                cost_usd=0.0,
                status_code=503,
            )
        )
        raise HTTPException503(str(last_error) if last_error else "All providers failed")

    # 3. Store in cache (fire-and-forget)
    if _cache:
        asyncio.create_task(_cache.set(prompt_text, result_content))

    latency_ms = int((time.monotonic() - start_time) * 1000)
    provider_base = used_provider_key.split("_")[0]

    http_requests_total.labels(
        method="POST", endpoint="/v1/chat/completions",
        provider=provider_base, cache_hit="false",
    ).inc()

    asyncio.create_task(
        log_request(
            request_id=request_id,
            prompt=prompt_text,
            response=result_content,
            provider=provider_base,
            model=result_model,
            cache_hit=False,
            latency_ms=latency_ms,
            cost_usd=result_cost,
            status_code=200,
        )
    )

    return ChatResponse(
        content=result_content,
        provider_used=provider_base,
        model_used=result_model,
        cache_hit=False,
        latency_ms=latency_ms,
        cost_usd=result_cost,
        request_id=request_id,
    )


class HTTPException503(Exception):
    pass


@app.exception_handler(HTTPException503)
async def handle_503(request: Request, exc: HTTPException503):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Health & Metrics endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    redis_ok = False
    if _redis:
        try:
            await _redis.ping()
            redis_ok = True
        except Exception:
            pass
    return {
        "status": "ok",
        "redis": redis_ok,
    }


@app.get("/metrics")
async def metrics():
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)
