"""Gestion complète des projets Griot IA (F1 à F15), préférences de l'application et .env sécurisé."""

from __future__ import annotations

import json
import os
import platform
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from griot_ia.config import normalize_kaggle_username

MODEL_PRESETS: list[dict[str, str]] = [
    {
        "id": "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
        "label": "Qwen 2.5 — 0.5B (léger, rapide sur Kaggle gratuit)",
    },
    {
        "id": "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
        "label": "Qwen 2.5 — 1.5B (meilleur équilibre français)",
    },
    {
        "id": "unsloth/gemma-2-2b-it-bnb-4bit",
        "label": "Gemma 2 — 2B (précision accrue)",
    },
    {
        "id": "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
        "label": "Llama 3.2 — 1B (compact et polyvalent)",
    },
]

DURATION_PRESETS: dict[str, dict[str, int | str]] = {
    "Essai rapide (15 min)": {"minutes": 15, "estimated_steps": 30, "label": "rapide"},
    "Normal (45 min)": {"minutes": 45, "estimated_steps": 120, "label": "normal"},
    "Approfondi (2 h)": {"minutes": 120, "estimated_steps": 350, "label": "approfondi"},
}

CLOSED_API_PROVIDERS: list[dict[str, str]] = [
    {"id": "openai", "label": "OpenAI / Compatible OpenAI", "base_url": "https://api.openai.com/v1"},
    {"id": "anthropic", "label": "Anthropic (Claude)", "base_url": "https://api.anthropic.com/v1"},
    {"id": "gemini", "label": "Google Gemini API", "base_url": "https://generativelanguage.googleapis.com"},
    {"id": "mistral", "label": "Mistral AI", "base_url": "https://api.mistral.ai/v1"},
    {"id": "custom", "label": "Serveur compatible personnalisé", "base_url": ""},
]


@dataclass(frozen=True)
class TrainingSettings:
    """Paramètres techniques et de reproductibilité de l'entraînement (F5, F6, F8, F9, F11)."""

    model_name: str = MODEL_PRESETS[0]["id"]
    max_seq_length: int = 1024
    lora_r: int = 16
    lora_alpha: int = 16
    learning_rate: float = 2e-4
    batch_size: int = 2
    gradient_accumulation_steps: int = 2
    checkpoint_every_steps: int = 10
    max_chunk_chars: int = 700
    overlap_lines: int = 1
    system_prompt: str = (
        "Tu es un assistant spécialisé sur le domaine fourni. "
        "Réponds de manière claire, exacte et en français."
    )
    custom_script_path: str = ""


@dataclass
class AppSettings:
    """Préférences complètes du compte, de l'application et des réglages par défaut (sans secret)."""

    # Apparence & Interface (thème Kora)
    theme: str = "light"  # "light" | "dark" | "system"
    density: str = "comfortable"  # "comfortable" | "compact"
    language: str = "fr"
    show_technical_hints: bool = True

    # Compte & Exécution Kaggle / Hugging Face
    kaggle_kernel_slug: str = "griot-ia-poc-unsloth"
    kaggle_private_notebook: bool = True
    kaggle_enable_gpu: bool = True
    kaggle_enable_internet: bool = True
    poll_interval_seconds: int = 20
    max_network_retries: int = 10
    auto_resume_from_checkpoint: bool = True
    clean_stop_on_limit: bool = True
    time_margin_pct: int = 10

    # API Modèle fermé (Mode Mémoire F12, F13)
    closed_provider: str = "openai"
    closed_model_name: str = "gpt-4o-mini"
    closed_base_url: str = "https://api.openai.com/v1"
    memory_auto_summarize: bool = True
    memory_max_entries: int = 12
    memory_keep_recent: int = 6
    memory_top_k: int = 3

    # Confidentialité & Sécurité
    reject_sensitive_by_default: bool = True
    require_cloud_consent: bool = True
    keep_datasets_private: bool = True

    # Évaluation & Jeu de test
    default_test_percent: int = 15
    eval_pass_threshold_pct: int = 40
    eval_min_gain_pct: float = 1.0

    # Mode avancé développeur (F11)
    developer_mode_enabled: bool = False
    default_duration_preset: str = "Essai rapide (15 min)"
    default_seed: int = 42
    training_defaults: TrainingSettings = field(default_factory=TrainingSettings)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "AppSettings":
        raw_td = data.get("training_defaults") or {}
        defaults_td = TrainingSettings()
        td = TrainingSettings(
            model_name=str(raw_td.get("model_name", defaults_td.model_name)),
            max_seq_length=int(raw_td.get("max_seq_length", defaults_td.max_seq_length)),
            lora_r=int(raw_td.get("lora_r", defaults_td.lora_r)),
            lora_alpha=int(raw_td.get("lora_alpha", defaults_td.lora_alpha)),
            learning_rate=float(raw_td.get("learning_rate", defaults_td.learning_rate)),
            batch_size=int(raw_td.get("batch_size", defaults_td.batch_size)),
            gradient_accumulation_steps=int(
                raw_td.get("gradient_accumulation_steps", defaults_td.gradient_accumulation_steps)
            ),
            checkpoint_every_steps=int(
                raw_td.get("checkpoint_every_steps", defaults_td.checkpoint_every_steps)
            ),
            max_chunk_chars=int(raw_td.get("max_chunk_chars", defaults_td.max_chunk_chars)),
            overlap_lines=int(raw_td.get("overlap_lines", defaults_td.overlap_lines)),
            system_prompt=str(raw_td.get("system_prompt", defaults_td.system_prompt)),
            custom_script_path=str(raw_td.get("custom_script_path", defaults_td.custom_script_path)),
        )
        base = cls()
        return cls(
            theme=str(data.get("theme", base.theme)) if data.get("theme") in {"light", "dark", "system"} else base.theme,
            density=str(data.get("density", base.density)) if data.get("density") in {"comfortable", "compact"} else base.density,
            language=str(data.get("language", base.language)),
            show_technical_hints=bool(data.get("show_technical_hints", base.show_technical_hints)),
            kaggle_kernel_slug=str(data.get("kaggle_kernel_slug", base.kaggle_kernel_slug)).strip() or base.kaggle_kernel_slug,
            kaggle_private_notebook=bool(data.get("kaggle_private_notebook", base.kaggle_private_notebook)),
            kaggle_enable_gpu=bool(data.get("kaggle_enable_gpu", base.kaggle_enable_gpu)),
            kaggle_enable_internet=bool(data.get("kaggle_enable_internet", base.kaggle_enable_internet)),
            poll_interval_seconds=max(5, min(300, int(data.get("poll_interval_seconds", base.poll_interval_seconds)))),
            max_network_retries=max(1, min(50, int(data.get("max_network_retries", base.max_network_retries)))),
            auto_resume_from_checkpoint=bool(data.get("auto_resume_from_checkpoint", base.auto_resume_from_checkpoint)),
            clean_stop_on_limit=bool(data.get("clean_stop_on_limit", base.clean_stop_on_limit)),
            time_margin_pct=max(5, min(25, int(data.get("time_margin_pct", base.time_margin_pct)))),
            closed_provider=str(data.get("closed_provider", base.closed_provider)),
            closed_model_name=str(data.get("closed_model_name", base.closed_model_name)).strip() or base.closed_model_name,
            closed_base_url=str(data.get("closed_base_url", base.closed_base_url)).strip(),
            memory_auto_summarize=bool(data.get("memory_auto_summarize", base.memory_auto_summarize)),
            memory_max_entries=max(4, min(100, int(data.get("memory_max_entries", base.memory_max_entries)))),
            memory_keep_recent=max(2, min(50, int(data.get("memory_keep_recent", base.memory_keep_recent)))),
            memory_top_k=max(1, min(10, int(data.get("memory_top_k", base.memory_top_k)))),
            reject_sensitive_by_default=bool(data.get("reject_sensitive_by_default", base.reject_sensitive_by_default)),
            require_cloud_consent=bool(data.get("require_cloud_consent", base.require_cloud_consent)),
            keep_datasets_private=bool(data.get("keep_datasets_private", base.keep_datasets_private)),
            default_test_percent=max(10, min(20, int(data.get("default_test_percent", base.default_test_percent)))),
            eval_pass_threshold_pct=max(10, min(95, int(data.get("eval_pass_threshold_pct", base.eval_pass_threshold_pct)))),
            eval_min_gain_pct=max(0.1, min(20.0, float(data.get("eval_min_gain_pct", base.eval_min_gain_pct)))),
            developer_mode_enabled=bool(data.get("developer_mode_enabled", base.developer_mode_enabled)),
            default_duration_preset=str(data.get("default_duration_preset", base.default_duration_preset)),
            default_seed=int(data.get("default_seed", base.default_seed)),
            training_defaults=td,
        )


def load_app_settings(settings_path: Path) -> AppSettings:
    """Charge les préférences applicatives locales (ou les valeurs par défaut)."""
    if not settings_path.is_file():
        return AppSettings()
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
        return AppSettings.from_dict(data if isinstance(data, dict) else {})
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return AppSettings()


def save_app_settings(settings_path: Path, settings: AppSettings) -> Path:
    """Enregistre les préférences non-secrètes dans un fichier JSON local."""
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(
        json.dumps(settings.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return settings_path


def get_system_versions() -> dict[str, str]:
    """Retourne les versions des bibliothèques installées pour la reproductibilité."""
    packages = ("kaggle", "huggingface_hub", "pypdf", "python-docx", "fastapi", "uvicorn")
    versions: dict[str, str] = {"python": platform.python_version(), "os": platform.system()}
    for pkg in packages:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = "non installé"
    return versions


@dataclass(frozen=True)
class ProjectConfig:
    """Configuration enregistrée d'un projet d'entraînement spécialisé."""

    name: str
    slug: str
    domain: str
    duration_preset: str
    duration_minutes: int
    seed: int
    created_at: str
    settings: TrainingSettings = field(default_factory=TrainingSettings)

    def to_dict(self) -> dict:
        return asdict(self)


def slugify_project(name: str) -> str:
    """Transforme un nom de projet libre en identifiant de dossier propre."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return cleaned or "mon-projet-griot"


def resolve_duration_minutes(duration_preset: str, custom_minutes: int | None = None) -> int:
    """Retourne la durée cible en minutes (préréglage ou durée personnalisée)."""
    if custom_minutes is not None and custom_minutes > 0:
        return max(5, min(540, int(custom_minutes)))
    preset = DURATION_PRESETS.get(duration_preset)
    if preset is None:
        raise ValueError(f"Durée inconnue : {duration_preset}")
    return int(preset["minutes"])


def create_project(
    projects_root: Path,
    name: str,
    domain: str,
    duration_preset: str,
    seed: int = 42,
    duration_minutes: int | None = None,
    settings: TrainingSettings | None = None,
) -> tuple[ProjectConfig, Path]:
    """Crée ou met à jour le dossier et la fiche de configuration d'un projet (F1)."""
    if not name.strip():
        raise ValueError("Donnez un nom à votre projet avant de continuer.")
    if not domain.strip():
        raise ValueError("Décrivez votre domaine en une phrase.")

    resolved_minutes = resolve_duration_minutes(duration_preset, duration_minutes)
    slug = slugify_project(name)
    project_dir = projects_root / slug
    project_dir.mkdir(parents=True, exist_ok=True)

    cfg = ProjectConfig(
        name=name.strip(),
        slug=slug,
        domain=domain.strip(),
        duration_preset=duration_preset,
        duration_minutes=resolved_minutes,
        seed=int(seed),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        settings=settings or TrainingSettings(),
    )
    (project_dir / "project.json").write_text(
        json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return cfg, project_dir


def _count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def list_saved_projects(projects_root: Path) -> list[dict]:
    """Liste les projets enregistrés localement, du plus récent au plus ancien."""
    if not projects_root.is_dir():
        return []

    summaries: list[dict] = []
    for folder in projects_root.iterdir():
        if not folder.is_dir():
            continue
        meta_file = folder / "project.json"
        if not meta_file.is_file():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        qa_file = folder / "qa_reviewed.jsonl"
        if not qa_file.is_file():
            qa_file = folder / "qa_proposals.jsonl"
        sources_file = folder / "sources_meta.json"
        sources_count = 0
        if sources_file.is_file():
            try:
                sources_count = len(json.loads(sources_file.read_text(encoding="utf-8")).get("files", []))
            except (OSError, json.JSONDecodeError):
                pass

        summaries.append(
            {
                "slug": folder.name,
                "name": str(meta.get("name", folder.name)),
                "domain": str(meta.get("domain", "")),
                "duration_preset": str(meta.get("duration_preset", "Essai rapide (15 min)")),
                "duration_minutes": int(meta.get("duration_minutes", 15)),
                "created_at": str(meta.get("created_at", "")),
                "qa_count": _count_jsonl_lines(qa_file),
                "train_count": _count_jsonl_lines(folder / "train.jsonl"),
                "test_count": _count_jsonl_lines(folder / "test.jsonl"),
                "sources_count": sources_count,
                "project_dir": str(folder),
            }
        )

    summaries.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return summaries


def resolve_safe_project_dir(projects_root: Path, slug: str) -> Path:
    """Résout un dossier projet de manière sûre sans traversal de chemin."""
    clean_slug = slugify_project(slug)
    root_resolved = projects_root.resolve()
    target = (root_resolved / clean_slug).resolve()
    if target == root_resolved or not target.is_relative_to(root_resolved):
        raise ValueError("Identifiant de projet invalide.")
    return target


def save_env_credentials(
    env_path: Path,
    kaggle_username: str = "",
    kaggle_api_token: str = "",
    kaggle_key: str = "",
    hf_token: str = "",
    hf_repo: str = "",
    closed_api_key: str = "",
) -> Path:
    """Enregistre les identifiants dans .env local et met à jour os.environ sans rien journaliser."""
    existing: dict[str, str] = {}
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            existing[k.strip()] = v.strip()

    updates: dict[str, str] = {}
    normalized_user = normalize_kaggle_username(kaggle_username)
    if normalized_user:
        updates["KAGGLE_USERNAME"] = normalized_user
    if kaggle_api_token.strip():
        updates["KAGGLE_API_TOKEN"] = kaggle_api_token.strip()
    if kaggle_key.strip():
        updates["KAGGLE_KEY"] = kaggle_key.strip()
    if hf_token.strip():
        updates["HF_TOKEN"] = hf_token.strip()
    if hf_repo.strip():
        updates["GRIOT_HF_REPO"] = hf_repo.strip()
    if closed_api_key.strip():
        updates["GRIOT_CLOSED_API_KEY"] = closed_api_key.strip()

    existing.update(updates)
    for k, v in updates.items():
        os.environ[k] = v

    ordered_keys = [
        "KAGGLE_USERNAME",
        "KAGGLE_API_TOKEN",
        "KAGGLE_KEY",
        "HF_TOKEN",
        "GRIOT_HF_REPO",
        "GRIOT_CLOSED_API_KEY",
    ]
    lines = ["# Configuration locale Griot IA (ne jamais partager ni commiter)"]
    for key in ordered_keys:
        if key in existing:
            lines.append(f"{key}={existing[key]}")
    for key, val in existing.items():
        if key not in ordered_keys:
            lines.append(f"{key}={val}")

    env_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        # En environnement cloud en lecture seule, les variables restent actives en mémoire (os.environ)
        pass
    return env_path
