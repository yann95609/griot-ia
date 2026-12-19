"""Canal de suivi privé Hugging Face, estimation des étapes et reprise (F5, F7, F8, F9)."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from griot_ia.config import AppConfig, sanitize_text


class HFTrackerError(RuntimeError):
    """Erreur lisible lors des échanges avec le dépôt privé Hugging Face."""


@dataclass(frozen=True)
class StepEstimate:
    """Estimation du nombre d'étapes réalisables dans la durée fixée (F5)."""

    duration_minutes: int
    setup_overhead_minutes: float
    training_budget_minutes: float
    seconds_per_step: float
    estimated_steps: int
    recommended_checkpoint_every: int


@dataclass
class TrainingProgress:
    """Instantané des métriques et points de contrôle d'un entraînement (F7, F8, F9)."""

    run_id: str
    step: int
    estimated_total_steps: int
    loss: float | None = None
    elapsed_seconds: int = 0
    remaining_seconds: int = 0
    checkpoint_name: str = ""
    status: str = "en_attente"  # en_attente, en_cours, arrete_limite, termine, erreur
    stopped_cleanly: bool = False
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    versions: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingProgress":
        return cls(
            run_id=str(data.get("run_id", "run-1")),
            step=int(data.get("step", 0)),
            estimated_total_steps=int(data.get("estimated_total_steps", 0)),
            loss=float(data["loss"]) if data.get("loss") is not None else None,
            elapsed_seconds=int(data.get("elapsed_seconds", 0)),
            remaining_seconds=int(data.get("remaining_seconds", 0)),
            checkpoint_name=str(data.get("checkpoint_name", "")),
            status=str(data.get("status", "en_attente")),
            stopped_cleanly=bool(data.get("stopped_cleanly", False)),
            updated_at=str(data.get("updated_at", "")),
            versions=dict(data.get("versions", {})),
        )


def estimate_steps_for_duration(
    duration_minutes: int,
    seconds_per_step: float = 4.5,
    setup_overhead_minutes: float = 4.0,
    safety_factor: float = 0.90,
) -> StepEstimate:
    """Estime le nombre d'étapes dans la durée choisie sans dépasser la limite (F5, F9)."""
    if duration_minutes <= 0:
        raise ValueError("La durée d'entraînement doit être positive.")
    if seconds_per_step <= 0:
        raise ValueError("La durée par étape doit être positive.")

    effective_overhead = min(setup_overhead_minutes, duration_minutes * 0.4)
    budget_minutes = max(1.0, (duration_minutes - effective_overhead) * safety_factor)
    budget_seconds = budget_minutes * 60.0
    steps = max(5, int(budget_seconds // seconds_per_step))
    checkpoint_every = max(5, min(25, steps // 4 or 5))

    return StepEstimate(
        duration_minutes=duration_minutes,
        setup_overhead_minutes=round(effective_overhead, 1),
        training_budget_minutes=round(budget_minutes, 1),
        seconds_per_step=round(seconds_per_step, 2),
        estimated_steps=steps,
        recommended_checkpoint_every=checkpoint_every,
    )


def _build_hf_api(config: AppConfig) -> Any:
    if not config.has_hf_credentials:
        raise HFTrackerError(
            "Identifiants Hugging Face manquants. Renseignez HF_TOKEN et GRIOT_HF_REPO "
            "pour activer le canal de suivi privé."
        )
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise HFTrackerError(
            "La bibliothèque 'huggingface_hub' est requise. Exécutez : pip install -r requirements.txt"
        ) from exc
    return HfApi(token=config.hf_token)


def ensure_private_repo(config: AppConfig, api: Any | None = None) -> str:
    """Vérifie ou crée le dépôt privé Hugging Face utilisé pour le suivi (F7, F8)."""
    client = api or _build_hf_api(config)
    assert config.hf_repo is not None
    try:
        client.create_repo(
            repo_id=config.hf_repo,
            repo_type="model",
            private=True,
            exist_ok=True,
        )
    except Exception as exc:  # noqa: BLE001
        msg = sanitize_text(str(exc), config.secret_values())
        raise HFTrackerError(
            f"Impossible d'accéder au dépôt privé Hugging Face '{config.hf_repo}' : {msg}"
        ) from exc
    return config.hf_repo


def publish_progress(
    config: AppConfig,
    progress: TrainingProgress,
    api: Any | None = None,
) -> str:
    """Publie l'état courant du suivi (étape, perte, temps) dans le dépôt privé HF."""
    client = api or _build_hf_api(config)
    repo_id = ensure_private_repo(config, api=client)
    remote_path = f"runs/{progress.run_id}/progress.json"

    with tempfile.TemporaryDirectory() as tmp_dir:
        local_file = Path(tmp_dir) / "progress.json"
        local_file.write_text(
            json.dumps(progress.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        try:
            client.upload_file(
                path_or_fileobj=str(local_file),
                path_in_repo=remote_path,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Suivi étape {progress.step}",
            )
        except Exception as exc:  # noqa: BLE001
            msg = sanitize_text(str(exc), config.secret_values())
            raise HFTrackerError(f"Échec d'envoi des métriques sur Hugging Face : {msg}") from exc
    return remote_path


def fetch_progress(
    config: AppConfig,
    run_id: str,
    api: Any | None = None,
) -> TrainingProgress | None:
    """Lit les dernières métriques disponibles depuis le dépôt privé Hugging Face."""
    client = api or _build_hf_api(config)
    assert config.hf_repo is not None
    remote_path = f"runs/{run_id}/progress.json"
    try:
        local_path = client.hf_hub_download(
            repo_id=config.hf_repo,
            filename=remote_path,
            repo_type="model",
            token=config.hf_token,
        )
        data = json.loads(Path(local_path).read_text(encoding="utf-8"))
        return TrainingProgress.from_dict(data)
    except Exception as exc:  # noqa: BLE001
        msg = sanitize_text(str(exc), config.secret_values())
        if "404" in msg or "entry not found" in msg.lower() or "not found" in msg.lower():
            return None
        raise HFTrackerError(f"Impossible de lire le suivi sur Hugging Face : {msg}") from exc


def list_checkpoints(
    config: AppConfig,
    run_id: str,
    api: Any | None = None,
) -> list[str]:
    """Liste les points de contrôle enregistrés sur Hugging Face pour reprendre après coupure (F8)."""
    client = api or _build_hf_api(config)
    assert config.hf_repo is not None
    prefix = f"runs/{run_id}/checkpoints/"
    try:
        files = client.list_repo_files(repo_id=config.hf_repo, repo_type="model")
    except Exception as exc:  # noqa: BLE001
        msg = sanitize_text(str(exc), config.secret_values())
        raise HFTrackerError(f"Impossible de lister les points de contrôle : {msg}") from exc

    checkpoints = sorted(
        {
            f[len(prefix):].split("/", 1)[0]
            for f in files
            if f.startswith(prefix) and len(f) > len(prefix)
        }
    )
    return checkpoints
