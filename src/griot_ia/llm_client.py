"""Client léger pour appeler les API de modèles fermés (OpenAI, Anthropic, Gemini, Mistral)."""

from __future__ import annotations

from typing import Any

import httpx

from griot_ia.config import sanitize_text


class LLMClientError(RuntimeError):
    """Erreur lisible lors de l'appel à une API de modèle externe."""


def _default_base_url(provider: str) -> str:
    return {
        "openai": "https://api.openai.com/v1",
        "anthropic": "https://api.anthropic.com/v1",
        "gemini": "https://generativelanguage.googleapis.com",
        "mistral": "https://api.mistral.ai/v1",
    }.get(provider, "https://api.openai.com/v1")


def generate_chat_reply(
    provider: str,
    model_name: str,
    api_key: str,
    system_prompt: str,
    user_message: str,
    base_url: str = "",
    timeout_seconds: float = 35.0,
) -> str:
    """Envoie une requête de génération texte au fournisseur configuré sans exposer la clé API."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        raise LLMClientError(
            "Clé API modèle fermé manquante (GRIOT_CLOSED_API_KEY). "
            "Renseignez-la dans Paramètres > Compte & Clés."
        )

    prov = (provider or "openai").strip().lower()
    url_root = (base_url or _default_base_url(prov)).strip().rstrip("/")
    model = (model_name or "").strip()
    if not model:
        raise LLMClientError("Nom du modèle API manquant dans Paramètres > Mémoire & API.")

    try:
        with httpx.Client(timeout=timeout_seconds) as client:
            if prov == "anthropic":
                resp = client.post(
                    f"{url_root}/messages",
                    headers={
                        "x-api-key": clean_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": model,
                        "max_tokens": 512,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_message}],
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                blocks = data.get("content", [])
                text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict)).strip()
                if not text:
                    raise LLMClientError("Réponse vide renvoyée par Anthropic.")
                return text

            if prov == "gemini":
                endpoint = f"{url_root}/v1beta/models/{model}:generateContent"
                resp = client.post(
                    endpoint,
                    headers={
                        "x-goog-api-key": clean_key,
                        "content-type": "application/json",
                    },
                    json={
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_message}]}],
                        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 512},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates", [])
                parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
                text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                if not text:
                    raise LLMClientError("Réponse vide renvoyée par Gemini.")
                return text

            # OpenAI, Mistral ou tout serveur compatible OpenAI (/chat/completions)
            resp = client.post(
                f"{url_root}/chat/completions",
                headers={
                    "Authorization": f"Bearer {clean_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                    "temperature": 0.2,
                    "max_tokens": 512,
                },
            )
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            choices = data.get("choices", [])
            text = (choices[0].get("message", {}).get("content", "") if choices else "").strip()
            if not text:
                raise LLMClientError("Réponse vide renvoyée par l'API du modèle.")
            return text

    except httpx.HTTPStatusError as exc:
        detail = sanitize_text(exc.response.text[:250], [clean_key])
        raise LLMClientError(
            f"L'API {prov} a refusé la requête (HTTP {exc.response.status_code}) : {detail}"
        ) from exc
    except httpx.HTTPError as exc:
        msg = sanitize_text(str(exc), [clean_key])
        raise LLMClientError(f"Impossible de joindre l'API {prov} : {msg}") from exc
