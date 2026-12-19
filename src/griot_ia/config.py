"""Gestion sécurisée de la configuration et des clés API via variables d'environnement."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


def load_env_file(env_path: Path | None = None) -> bool:
    """Charge un fichier .env dans os.environ sans écraser les variables déjà définies."""
    target = env_path or (Path.cwd() / ".env")
    if not target.is_file():
        return False

    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=target, override=False)
        return True
    except ImportError:
        # Repli minimal si python-dotenv n'est pas installé.
        for raw_line in target.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
        return True


def mask_secret(value: str | None) -> str:
    """Masque un secret pour éviter toute fuite dans les journaux."""
    if not value:
        return "<non défini>"
    if len(value) <= 6:
        return "***"
    return f"{value[:2]}***{value[-2:]}"


def sanitize_text(text: str, secrets: list[str | None]) -> str:
    """Remplace toute occurrence de secret connue dans une chaîne avant journalisation."""
    cleaned = text
    for secret in secrets:
        if secret and len(secret) >= 4:
            cleaned = cleaned.replace(secret, "***")
    return cleaned


def _is_placeholder(value: str | None) -> bool:
    if not value:
        return True
    lowered = value.strip().lower()
    return lowered.startswith("votre_") or lowered in {"changeme", "xxx", "none"}


def normalize_kaggle_username(value: str | None) -> str | None:
    """Extrait l'identifiant depuis une URL de profil Kaggle ou un @pseudo."""
    if not value:
        return None
    cleaned = value.strip()
    for prefix in ("https://www.kaggle.com/", "http://www.kaggle.com/", "https://kaggle.com/", "http://kaggle.com/"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix):]
            break
    cleaned = cleaned.strip("/").lstrip("@")
    if "/" in cleaned:
        cleaned = cleaned.split("/", 1)[0]
    return cleaned or None


@dataclass(frozen=True)
class AppConfig:
    """Configuration applicative issue uniquement des variables d'environnement."""

    kaggle_username: str | None
    kaggle_key: str | None
    kaggle_api_token: str | None
    hf_token: str | None
    hf_repo: str | None
    closed_api_key: str | None = None

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        env_path: Path | None = None,
    ) -> "AppConfig":
        if environ is None:
            load_env_file(env_path)
            source: Mapping[str, str] = os.environ
        else:
            source = environ

        def _clean(name: str) -> str | None:
            val = source.get(name, "").strip()
            return None if _is_placeholder(val) else val

        return cls(
            kaggle_username=normalize_kaggle_username(_clean("KAGGLE_USERNAME")),
            kaggle_key=_clean("KAGGLE_KEY"),
            kaggle_api_token=_clean("KAGGLE_API_TOKEN"),
            hf_token=_clean("HF_TOKEN"),
            hf_repo=_clean("GRIOT_HF_REPO"),
            closed_api_key=_clean("GRIOT_CLOSED_API_KEY"),
        )

    @property
    def has_kaggle_credentials(self) -> bool:
        return bool(self.kaggle_username and (self.kaggle_api_token or self.kaggle_key))

    @property
    def has_hf_credentials(self) -> bool:
        return bool(self.hf_token and self.hf_repo)

    @property
    def has_closed_api_key(self) -> bool:
        return bool(self.closed_api_key)

    def secret_values(self) -> list[str | None]:
        return [self.kaggle_key, self.kaggle_api_token, self.hf_token, self.closed_api_key]

    def status_report(self) -> dict[str, str]:
        """Retourne un résumé sans aucun secret en clair."""
        return {
            "KAGGLE_USERNAME": self.kaggle_username or "<non défini>",
            "KAGGLE_API_TOKEN": "configuré" if self.kaggle_api_token else "<non défini>",
            "KAGGLE_KEY": "configurée" if self.kaggle_key else "<non définie>",
            "HF_TOKEN": "configuré" if self.hf_token else "<non défini>",
            "GRIOT_HF_REPO": self.hf_repo or "<non défini>",
            "GRIOT_CLOSED_API_KEY": "configurée" if self.closed_api_key else "<non définie>",
        }
