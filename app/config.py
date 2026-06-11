from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM Provider API Keys
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""

    # Infrastructure
    redis_url: str = "redis://localhost:6379"
    database_url: str = "postgresql://user:pass@localhost:5432/gateway"

    # Semantic Cache
    cache_similarity_threshold: float = 0.92
    cache_ttl_seconds: int = 604800  # 1 week

    # Circuit Breaker
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_window_seconds: int = 60
    circuit_breaker_open_timeout_seconds: int = 30

    # Routing
    router_complexity_char_threshold: int = 200

    # App
    log_level: str = "INFO"


settings = Settings()
