"""Tests unitaires pour le client LLM réel et le masquage des clés API."""

import httpx
import pytest

from griot_ia.llm_client import LLMClientError, generate_chat_reply


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            req = httpx.Request("POST", "https://api.example.com")
            res = httpx.Response(self.status_code, request=req)
            raise httpx.HTTPStatusError(f"Erreur HTTP {self.status_code}", request=req, response=res)

    def json(self) -> dict:
        return self._payload


def test_generate_chat_reply_requires_key_and_model():
    with pytest.raises(LLMClientError, match="Clé API"):
        generate_chat_reply("openai", "gpt-4o-mini", "", "sys", "bonjour")

    with pytest.raises(LLMClientError, match="Nom du modèle"):
        generate_chat_reply("openai", "", "sk-secret", "sys", "bonjour")


def test_generate_chat_reply_openai_anthropic_gemini(monkeypatch):
    calls: list[tuple[str, dict, dict]] = []

    class _FakeClient:
        def __init__(self, timeout=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            calls.append((url, headers or {}, json or {}))
            if "/messages" in url:
                return _FakeResponse(200, {"content": [{"type": "text", "text": "Réponse Claude OK"}]})
            if ":generateContent" in url:
                return _FakeResponse(
                    200,
                    {"candidates": [{"content": {"parts": [{"text": "Réponse Gemini OK"}]}}]},
                )
            return _FakeResponse(200, {"choices": [{"message": {"content": "Réponse OpenAI OK"}}]})

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    r_openai = generate_chat_reply("openai", "gpt-4o-mini", "sk-test-123", "Sys", "Salut")
    assert r_openai == "Réponse OpenAI OK"
    assert calls[-1][0] == "https://api.openai.com/v1/chat/completions"

    r_claude = generate_chat_reply("anthropic", "claude-3-5-sonnet", "sk-ant-123", "Sys", "Salut")
    assert r_claude == "Réponse Claude OK"
    assert calls[-1][0] == "https://api.anthropic.com/v1/messages"

    r_gemini = generate_chat_reply("gemini", "gemini-2.0-flash", "AIza-123", "Sys", "Salut")
    assert r_gemini == "Réponse Gemini OK"
    assert "gemini-2.0-flash:generateContent" in calls[-1][0]


def test_generate_chat_reply_sanitizes_secret_on_http_error(monkeypatch):
    class _BrokenClient:
        def __init__(self, timeout=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            raise httpx.ConnectError("Failure with sk-very-secret-token-999")

    monkeypatch.setattr(httpx, "Client", _BrokenClient)
    with pytest.raises(LLMClientError) as exc_info:
        generate_chat_reply("openai", "gpt-4o-mini", "sk-very-secret-token-999", "Sys", "Test")
    assert "sk-very-secret-token-999" not in str(exc_info.value)
