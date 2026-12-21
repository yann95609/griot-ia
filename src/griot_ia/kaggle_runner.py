"""Pilotage de l'entraînement sur Kaggle depuis le PC (Phase 1 — exigence F6)."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from griot_ia.config import AppConfig, sanitize_text

DEFAULT_KERNEL_SLUG = "griot-ia-poc-unsloth"
DEFAULT_KERNEL_TITLE = "Griot IA - POC Unsloth"


class KaggleRunnerError(RuntimeError):
    """Erreur lisible lors de l'interaction avec l'API Kaggle."""


@dataclass(frozen=True)
class KernelSpec:
    """Métadonnées nécessaires pour pousser un notebook sur Kaggle."""

    username: str
    slug: str = DEFAULT_KERNEL_SLUG
    title: str = DEFAULT_KERNEL_TITLE
    code_file: str = "poc_unsloth_train.ipynb"
    is_private: bool = True
    enable_gpu: bool = True
    enable_internet: bool = True
    dataset_sources: tuple[str, ...] = ()

    @property
    def kernel_ref(self) -> str:
        return f"{self.username}/{self.slug}"

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "id": self.kernel_ref,
            "title": self.title,
            "code_file": self.code_file,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": self.is_private,
            "enable_gpu": self.enable_gpu,
            "enable_tpu": False,
            "enable_internet": self.enable_internet,
            "dataset_sources": list(self.dataset_sources),
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }


def prepare_staging_dir(
    notebook_path: Path,
    staging_dir: Path,
    spec: KernelSpec,
) -> Path:
    """Prépare un dossier isolé contenant le notebook et kernel-metadata.json."""
    if not notebook_path.is_file():
        raise KaggleRunnerError(f"Notebook introuvable : {notebook_path}")

    staging_dir.mkdir(parents=True, exist_ok=True)
    target_nb = staging_dir / spec.code_file
    shutil.copy2(notebook_path, target_nb)

    metadata_path = staging_dir / "kernel-metadata.json"
    metadata_path.write_text(
        json.dumps(spec.to_metadata_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return staging_dir


def _translate_kaggle_error(raw_error: str) -> str:
    lowered = raw_error.lower()
    if "too new to run notebooks" in lowered:
        return (
            "Votre compte Kaggle est trop récent : Kaggle bloque temporairement "
            "l'exécution de notebooks sur les nouveaux comptes (patientez quelques heures "
            "à 24 h puis réessayez)."
        )
    if "phone verification" in lowered:
        return (
            "Vérification par téléphone requise sur Kaggle (Compte > Phone verification) "
            "pour utiliser le GPU et Internet."
        )
    return raw_error


def _build_authenticated_api(config: AppConfig) -> Any:
    if not config.has_kaggle_credentials:
        raise KaggleRunnerError(
            "Identifiants Kaggle manquants. Définissez KAGGLE_USERNAME et "
            "KAGGLE_API_TOKEN (ou KAGGLE_KEY) dans votre environnement ou dans .env."
        )

    assert config.kaggle_username is not None
    os.environ["KAGGLE_USERNAME"] = config.kaggle_username
    if config.kaggle_api_token:
        os.environ.setdefault("KAGGLE_API_TOKEN", config.kaggle_api_token)
    if config.kaggle_key:
        os.environ.setdefault("KAGGLE_KEY", config.kaggle_key)
    # Évite que kaggle tente de créer ~/.kaggle au moment de l'import
    os.environ.setdefault("KAGGLE_CONFIG_DIR", tempfile.gettempdir())

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise KaggleRunnerError(
            "Le paquet 'kaggle' n'est pas installé. Exécutez : pip install -r requirements.txt"
        ) from exc

    try:
        api = KaggleApi()
        api.authenticate()
        return api
    except Exception as exc:  # noqa: BLE001
        msg = sanitize_text(str(exc), config.secret_values())
        raise KaggleRunnerError(
            f"Impossible de se connecter à Kaggle ({msg}). "
            "Vérifiez votre nom d'utilisateur, votre clé API et la vérification téléphone sur Kaggle."
        ) from exc


def test_kaggle_connection(config: AppConfig) -> str:
    """Vérifie que l'authentification et un appel léger à l'API Kaggle fonctionnent."""
    api = _build_authenticated_api(config)
    try:
        api.kernels_list(user=config.kaggle_username, page_size=1)
    except Exception as exc:  # noqa: BLE001
        msg = sanitize_text(str(exc), config.secret_values())
        friendly = _translate_kaggle_error(msg)
        raise KaggleRunnerError(
            f"La connexion à Kaggle a échoué : {friendly}"
        ) from exc
    return f"Connexion réussie au compte Kaggle « {config.kaggle_username} »."


def upload_private_dataset(
    config: AppConfig,
    files: list[Path],
    staging_dir: Path,
    dataset_slug: str,
    title: str = "Griot IA Dataset",
) -> str:
    """Crée ou met à jour un dataset privé Kaggle contenant les fichiers préparés."""
    api = _build_authenticated_api(config)
    assert config.kaggle_username is not None

    clean_slug = re.sub(r"[^a-z0-9-]+", "-", dataset_slug.strip().lower()).strip("-")
    clean_slug = re.sub(r"-{2,}", "-", clean_slug)[:50].strip("-")
    if len(clean_slug) < 6:
        clean_slug = f"griot-data-{clean_slug}".strip("-")[:50].ljust(10, "0")
    clean_title = " ".join(title.split())[:50]
    if len(clean_title) < 6:
        clean_title = f"Griot IA - {clean_title}"[:50]

    dataset_ref = f"{config.kaggle_username}/{clean_slug}"
    staging_dir.mkdir(parents=True, exist_ok=True)
    for item in staging_dir.iterdir():
        if item.is_file():
            item.unlink()

    for src in files:
        if not src.is_file():
            raise KaggleRunnerError(f"Fichier de données manquant : {src}")
        shutil.copy2(src, staging_dir / src.name)

    meta = {
        "title": clean_title,
        "id": dataset_ref,
        "licenses": [{"name": "other"}],
    }
    (staging_dir / "dataset-metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    try:
        exists = True
        try:
            api.dataset_status(dataset_ref)
        except Exception:  # noqa: BLE001
            exists = False

        if exists:
            result = api.dataset_create_version(
                str(staging_dir),
                version_notes="Mise à jour Griot IA",
                quiet=True,
                convert_to_csv=False,
            )
        else:
            result = api.dataset_create_new(
                str(staging_dir),
                public=False,
                quiet=True,
                convert_to_csv=False,
            )
    except Exception as exc:  # noqa: BLE001
        msg = sanitize_text(str(exc), config.secret_values())
        raise KaggleRunnerError(
            f"Impossible d'envoyer les données privées sur Kaggle : {_translate_kaggle_error(msg)}"
        ) from exc

    err = getattr(result, "error", None)
    if err:
        msg = sanitize_text(str(err), config.secret_values())
        raise KaggleRunnerError(
            f"Kaggle a refusé l'envoi du jeu de données : {_translate_kaggle_error(msg)}"
        )

    if not exists:
        # Laisse à Kaggle quelques secondes pour indexer le nouveau dataset avant kernels_push
        for _ in range(5):
            try:
                api.dataset_status(dataset_ref)
                break
            except Exception:  # noqa: BLE001
                time.sleep(1.5)

    return dataset_ref


def push_notebook(
    config: AppConfig,
    notebook_path: Path,
    staging_dir: Path,
    slug: str = DEFAULT_KERNEL_SLUG,
    title: str = DEFAULT_KERNEL_TITLE,
    is_private: bool = True,
    enable_gpu: bool = True,
    enable_internet: bool = True,
    dataset_sources: tuple[str, ...] = (),
) -> str:
    """Envoie et lance le notebook sur Kaggle. Retourne la référence <user>/<slug>."""
    api = _build_authenticated_api(config)
    assert config.kaggle_username is not None
    spec = KernelSpec(
        username=config.kaggle_username,
        slug=slug,
        title=title,
        code_file=notebook_path.name,
        is_private=is_private,
        enable_gpu=enable_gpu,
        enable_internet=enable_internet,
        dataset_sources=dataset_sources,
    )
    prepared = prepare_staging_dir(notebook_path, staging_dir, spec)
    try:
        result = api.kernels_push(str(prepared))
    except Exception as exc:  # noqa: BLE001
        msg = sanitize_text(str(exc), config.secret_values())
        raise KaggleRunnerError(f"Échec de l'envoi du notebook sur Kaggle : {msg}") from exc

    if result is None:
        raise KaggleRunnerError("Réponse vide lors de l'envoi du notebook sur Kaggle.")

    push_error = getattr(result, "error", None)
    if push_error:
        msg = sanitize_text(str(push_error), config.secret_values())
        friendly = _translate_kaggle_error(msg)
        raise KaggleRunnerError(
            f"Kaggle a refusé le lancement du notebook : {friendly}"
        )

    url = getattr(result, "url", None)
    version = getattr(result, "versionNumber", None) or getattr(result, "version_number", None)
    if url:
        version_info = f" (version {version})" if version else ""
        print(f"URL Kaggle{version_info} : {url}", flush=True)

    return spec.kernel_ref


def _format_status(response: Any) -> tuple[str, str | None]:
    raw_status = getattr(response, "status", response)
    status_name = getattr(raw_status, "name", None) or str(raw_status)
    failure_message = getattr(response, "failure_message", None)
    return str(status_name), (str(failure_message) if failure_message else None)


def get_kernel_status(
    config: AppConfig,
    kernel_ref: str,
    api: Any | None = None,
) -> str:
    """Retourne le statut courant d'un notebook Kaggle."""
    client = api or _build_authenticated_api(config)
    try:
        response = client.kernels_status(kernel_ref)
        status, failure_message = _format_status(response)
        if failure_message:
            status = f"{status} ({failure_message})"
        return sanitize_text(status, config.secret_values())
    except Exception as exc:  # noqa: BLE001
        msg = sanitize_text(str(exc), config.secret_values())
        raise KaggleRunnerError(f"Impossible de lire le statut Kaggle : {msg}") from exc


def wait_for_completion(
    config: AppConfig,
    kernel_ref: str,
    poll_seconds: int = 20,
    timeout_seconds: int = 3600,
    max_consecutive_errors: int = 10,
) -> str:
    """Attend la fin d'exécution d'un notebook Kaggle en tolérant les coupures réseau."""
    started = time.monotonic()
    api = _build_authenticated_api(config)
    consecutive_errors = 0

    while True:
        elapsed = int(time.monotonic() - started)
        try:
            status = get_kernel_status(config, kernel_ref, api=api)
            consecutive_errors = 0
        except KaggleRunnerError as exc:
            consecutive_errors += 1
            print(
                f"[{elapsed:>4d}s] Coupure ou erreur réseau temporaire ({consecutive_errors}/{max_consecutive_errors}) : {exc}",
                flush=True,
            )
            if consecutive_errors >= max_consecutive_errors or elapsed >= timeout_seconds:
                raise
            time.sleep(poll_seconds)
            # Reconnexion propre au prochain tour
            try:
                api = _build_authenticated_api(config)
            except KaggleRunnerError:
                pass
            continue

        print(f"[{elapsed:>4d}s] Statut Kaggle ({kernel_ref}) : {status}", flush=True)

        lowered = status.lower()
        if "complete" in lowered:
            return status
        if "error" in lowered or "cancel" in lowered:
            raise KaggleRunnerError(
                f"L'exécution Kaggle s'est arrêtée avec le statut : {status}"
            )
        if elapsed >= timeout_seconds:
            raise KaggleRunnerError(
                f"Délai d'attente local dépassé ({timeout_seconds}s). "
                "L'entraînement continue sur Kaggle ; relancez --status plus tard."
            )
        time.sleep(poll_seconds)


def download_kernel_output(
    config: AppConfig,
    kernel_ref: str,
    output_dir: Path,
) -> Path:
    """Télécharge les fichiers produits par le notebook Kaggle."""
    api = _build_authenticated_api(config)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        api.kernels_output(kernel_ref, path=str(output_dir))
    except Exception as exc:  # noqa: BLE001
        msg = sanitize_text(str(exc), config.secret_values())
        raise KaggleRunnerError(f"Échec du téléchargement des résultats Kaggle : {msg}") from exc
    return output_dir
