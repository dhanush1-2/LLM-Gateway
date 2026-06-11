CREATE TABLE IF NOT EXISTS requests (
    id          SERIAL PRIMARY KEY,
    request_id  UUID            NOT NULL,
    timestamp   TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    prompt      TEXT            NOT NULL,
    response    TEXT            NOT NULL,
    provider    VARCHAR(20)     NOT NULL,
    model       VARCHAR(50)     NOT NULL,
    cache_hit   BOOLEAN         NOT NULL DEFAULT FALSE,
    latency_ms  INTEGER         NOT NULL,
    cost_usd    NUMERIC(12, 8)  NOT NULL DEFAULT 0,
    status_code INTEGER         NOT NULL DEFAULT 200
);

CREATE INDEX IF NOT EXISTS idx_requests_timestamp   ON requests (timestamp);
CREATE INDEX IF NOT EXISTS idx_requests_provider     ON requests (provider);
CREATE INDEX IF NOT EXISTS idx_requests_cache_hit    ON requests (cache_hit);
