from prometheus_client import Counter, Gauge, Histogram, Summary

http_requests_total = Counter(
    "http_requests_total",
    "Total HTTP requests processed",
    ["method", "endpoint", "provider", "cache_hit"],
)

llm_latency_seconds = Histogram(
    "llm_latency_seconds",
    "End-to-end latency for LLM completions",
    ["provider"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
)

llm_cost_dollars = Summary(
    "llm_cost_dollars",
    "Cost of LLM API calls in USD",
    ["provider"],
)

circuit_breaker_state = Gauge(
    "circuit_breaker_state",
    "Circuit breaker state per provider (0=closed, 1=open, 2=half_open)",
    ["provider"],
)

cache_hits_total = Counter(
    "cache_hits_total",
    "Total semantic cache hits",
)

cache_misses_total = Counter(
    "cache_misses_total",
    "Total semantic cache misses",
)

provider_errors_total = Counter(
    "provider_errors_total",
    "Total provider-level errors",
    ["provider", "error_type"],
)
