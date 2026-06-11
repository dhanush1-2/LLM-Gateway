import pytest
from app.models.request import ChatRequest, Message
from app.router.smart_router import COMPLEX_CHAIN, SIMPLE_CHAIN, route


def make_request(content: str, model_preference: str | None = None) -> ChatRequest:
    return ChatRequest(
        messages=[Message(role="user", content=content)],
        model_preference=model_preference,
    )


class TestSmartRouter:
    def test_short_simple_message_routes_simple(self):
        req = make_request("Hello, how are you?")
        chain = route(req)
        assert chain == SIMPLE_CHAIN

    def test_long_message_routes_complex(self):
        req = make_request("a" * 250)
        chain = route(req)
        assert chain == COMPLEX_CHAIN

    def test_analyze_keyword_routes_complex(self):
        req = make_request("Please analyze this data for me")
        chain = route(req)
        assert chain == COMPLEX_CHAIN

    def test_code_keyword_routes_complex(self):
        req = make_request("Write code for a binary search tree")
        chain = route(req)
        assert chain == COMPLEX_CHAIN

    def test_explain_keyword_routes_complex(self):
        req = make_request("Explain how transformers work")
        chain = route(req)
        assert chain == COMPLEX_CHAIN

    def test_model_preference_anthropic_overrides_router(self):
        req = make_request("Hi", model_preference="claude-3")
        chain = route(req)
        assert chain[0] == "anthropic"

    def test_model_preference_gemini_overrides_router(self):
        req = make_request("Hi", model_preference="gemini-1.5")
        chain = route(req)
        assert chain[0] == "gemini"

    def test_model_preference_openai_overrides_router(self):
        req = make_request("Hi", model_preference="gpt-4")
        chain = route(req)
        assert chain[0] == "openai_complex"

    def test_short_neutral_message_routes_simple(self):
        req = make_request("What time is it?")
        chain = route(req)
        assert chain == SIMPLE_CHAIN

    def test_fallback_chain_has_multiple_providers(self):
        req = make_request("Hello")
        chain = route(req)
        assert len(chain) >= 2
