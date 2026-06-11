from pydantic import BaseModel


class ChatResponse(BaseModel):
    content: str
    provider_used: str
    model_used: str
    cache_hit: bool
    latency_ms: int
    cost_usd: float
    request_id: str
