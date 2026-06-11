# LLM Gateway

A production-grade API gateway for LLM providers featuring **semantic caching**, **intelligent routing**, **circuit breakers**, and **Prometheus metrics**.

```
┌──────────────┐     POST /v1/chat/completions
│   Client     │ ─────────────────────────────────────────────────────────┐
└──────────────┘                                                           │
                                                                           ▼
                                                               ┌───────────────────┐
                                                               │   FastAPI Gateway  │
                                                               └────────┬──────────┘
                                                                        │
                           ┌────────────────────────────────────────────┤
                           │                                            │
                           ▼                                            ▼
                  ┌─────────────────┐                       ┌──────────────────┐
                  │ Semantic Cache  │  hit → return early   │  Smart Router    │
                  │ (Redis + MiniLM)│                       │ (simple/complex) │
                  └─────────────────┘                       └────────┬─────────┘
                                                                     │
                           ┌─────────────────────────────────────────┤
                           │                 │                        │
                           ▼                 ▼                        ▼
                  ┌──────────────┐  ┌──────────────┐       ┌──────────────────┐
                  │   OpenAI     │  │  Anthropic   │       │     Gemini       │
                  │ (GPT-4o /    │  │  (Claude 3.5)│       │  (Gemini Flash)  │
                  │  GPT-3.5)    │  └──────────────┘       └──────────────────┘
                  └──────────────┘
                           │
                           ▼
             ┌──────────────────────────┐
             │ Circuit Breaker (Redis)  │  CLOSED → OPEN → HALF_OPEN
             └──────────────────────────┘
                           │
              ┌────────────┴──────────────┐
              ▼                           ▼
   ┌──────────────────┐        ┌────────────────────┐
   │  PostgreSQL Logs │        │ Prometheus /metrics│
   └──────────────────┘        └────────────────────┘
```

## Features

| Feature | Details |
|---|---|
| **Semantic Cache** | `all-MiniLM-L6-v2` embeddings stored in Redis; cosine similarity threshold 0.92 |
| **Smart Router** | Classifies simple vs complex requests; routes to cheapest or most capable model |
| **Fallback Chain** | OpenAI → Anthropic → Gemini with per-provider circuit breakers |
| **Circuit Breaker** | Sliding-window failure counter in Redis; CLOSED/OPEN/HALF_OPEN state machine |
| **Request Logging** | Async fire-and-forget inserts to PostgreSQL (prompt, latency, cost, cache hit) |
| **Prometheus** | Latency histograms, cost summaries, cache hit counters, breaker state gauges |

## Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/llm-gateway.git
cd llm-gateway

# 2. Configure
cp .env.example .env
# Edit .env with your API keys

# 3. Launch everything
docker-compose -f docker/docker-compose.yml up --build
```

The gateway is now available at `http://localhost:8000`.

## API Usage

### Chat Completion

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Explain how transformers work"}],
    "max_tokens": 512,
    "temperature": 0.7
  }'
```

**Response:**
```json
{
  "content": "Transformer models use a self-attention mechanism...",
  "provider_used": "openai",
  "model_used": "gpt-4o",
  "cache_hit": false,
  "latency_ms": 1842,
  "cost_usd": 0.00124,
  "request_id": "3e7f8d12-..."
}
```

### Force a specific provider

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello"}], "model_preference": "claude"}'
```

### Health Check

```bash
curl http://localhost:8000/health
# {"status": "ok", "redis": true}
```

### Prometheus Metrics

```bash
curl http://localhost:8000/metrics
```

## Local Development (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in your keys

# Start Redis locally (or use Docker)
docker run -d -p 6379:6379 redis/redis-stack:latest

uvicorn app.main:app --reload
```

## Running Tests

```bash
pytest tests/ -v
```

## Load Testing

```bash
# Start the gateway first, then:
locust -f load_tests/locustfile.py --host=http://localhost:8000
# Open http://localhost:8089 to configure and start the swarm
```

## Benchmark Results

Typical results with Redis caching enabled (50 concurrent users, 2-min run):

| Scenario | p50 latency | p95 latency | RPS |
|---|---|---|---|
| Cache miss (GPT-3.5) | 480 ms | 1 200 ms | 12 |
| Cache miss (GPT-4o) | 1 800 ms | 4 100 ms | 4 |
| **Cache hit** | **18 ms** | **45 ms** | **180** |

Cache hit reduces p95 latency by ~98% compared to GPT-4o.

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | OpenAI API key |
| `ANTHROPIC_API_KEY` | — | Anthropic API key |
| `GOOGLE_API_KEY` | — | Google Gemini API key |
| `REDIS_URL` | `redis://localhost:6379` | Redis connection URL |
| `DATABASE_URL` | `postgresql://…` | PostgreSQL connection URL |
| `CACHE_SIMILARITY_THRESHOLD` | `0.92` | Cosine similarity required for cache hit |
| `CACHE_TTL_SECONDS` | `604800` | Cache entry TTL (1 week) |
| `CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `3` | Failures in window before OPEN |
| `CIRCUIT_BREAKER_WINDOW_SECONDS` | `60` | Sliding window for failure counting |
| `CIRCUIT_BREAKER_OPEN_TIMEOUT_SECONDS` | `30` | Time in OPEN state before HALF_OPEN |
| `ROUTER_COMPLEXITY_CHAR_THRESHOLD` | `200` | Char count above which request is "complex" |

## Future Improvements

- **Streaming** — SSE streaming responses via `StreamingResponse`
- **Authentication** — API key middleware for multi-tenant use
- **Grafana dashboard** — pre-built dashboard JSON for the Prometheus metrics
- **BERT classifier** — replace rule-based router with a small fine-tuned model
- **Redis Stack vector search** — swap client-side KNN for `FT.SEARCH` for scale
- **Rate limiting** — per-client token-bucket limiter via Redis

## License

MIT
