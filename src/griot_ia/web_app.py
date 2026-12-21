"""Serveur web FastAPI pour l'interface sur mesure Griot IA (F1 à F15 + Paramètres complets)."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from griot_ia.auth import SESSION_COOKIE_NAME, AccessGuard
from griot_ia.config import AppConfig, load_env_file
from griot_ia.data_prep import DataPrepError, SensitiveDataError, ingest_documents
from griot_ia.evaluator import (
    EvalSample,
    evaluate_before_after,
    render_markdown_report,
    token_f1_score,
)
from griot_ia.hf_tracker import (
    HFTrackerError,
    ensure_private_repo,
    estimate_steps_for_duration,
    fetch_progress,
    list_checkpoints,
)
from griot_ia.kaggle_runner import (
    KaggleRunnerError,
    download_kernel_output,
    get_kernel_status,
    push_notebook,
    test_kaggle_connection,
    upload_private_dataset,
)
from griot_ia.llm_client import LLMClientError, generate_chat_reply
from griot_ia.memory_store import (
    add_memory_entry,
    load_memory_entries,
    retrieve_relevant_entries,
    set_memory_status,
    summarize_memory_if_needed,
)
from griot_ia.project import (
    CLOSED_API_PROVIDERS,
    DURATION_PRESETS,
    MODEL_PRESETS,
    AppSettings,
    TrainingSettings,
    create_project,
    get_system_versions,
    list_saved_projects,
    load_app_settings,
    resolve_safe_project_dir,
    save_app_settings,
    save_env_credentials,
)
from griot_ia.qa_dataset import (
    DatasetSplitError,
    QAItem,
    export_sft_jsonl,
    load_qa_jsonl,
    propose_qa_from_documents,
    save_qa_jsonl,
    split_train_test,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_PROJECTS_DIR = PROJECT_ROOT / "data" / "projects"
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "data" / "settings.json"
DEFAULT_MEMORY_PATH = PROJECT_ROOT / "memory.md"
DEFAULT_LOGO_PATH = PROJECT_ROOT / "assets" / "logo.png"
DEFAULT_TRAIN_NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "griot_train.ipynb"
DEFAULT_STAGING_DIR = PROJECT_ROOT / "poc_work" / "staging"
DEFAULT_DATASET_STAGING_DIR = PROJECT_ROOT / "poc_work" / "dataset_staging"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "poc_work" / "outputs"


class CredentialsPayload(BaseModel):
    kaggle_username: str = ""
    kaggle_api_token: str = ""
    kaggle_key: str = ""
    hf_token: str = ""
    hf_repo: str = ""
    closed_api_key: str = ""


class QAItemPayload(BaseModel):
    id: str
    question: str
    answer: str
    source: str = ""
    status: str = "pending"


class SplitPayload(BaseModel):
    items: list[QAItemPayload]
    test_percent: int = 15
    seed: int = 42
    project_dir: str = ""
    system_prompt: str = ""


class EstimatePayload(BaseModel):
    duration_minutes: int = 15
    seconds_per_step: float = 4.5


class KaggleRefPayload(BaseModel):
    kernel_ref: str = ""
    project_dir: str = ""


class KaggleLaunchPayload(BaseModel):
    project_dir: str = ""


class TestLLMPayload(BaseModel):
    provider: str = ""
    model_name: str = ""
    base_url: str = ""


class EvaluateProjectPayload(BaseModel):
    pass_threshold: float = 0.40
    min_gain_pct: float = 1.0


class ChatPayload(BaseModel):
    message: str
    mode: str = "training"  # "training" | "memory"
    items: list[QAItemPayload] = []
    system_prompt: str = ""
    project_dir: str = ""


class MemoryCreatePayload(BaseModel):
    question: str
    wrong_answer: str = ""
    correction: str
    source: str = "validation_humaine"
    auto_validate: bool = False


class MemoryStatusPayload(BaseModel):
    status: str


class LoginPayload(BaseModel):
    code: str = ""


def _connection_state(env_path: Path) -> dict[str, Any]:
    cfg = AppConfig.from_env(env_path=env_path)
    return {
        "kaggle_ready": cfg.has_kaggle_credentials,
        "kaggle_username": cfg.kaggle_username or "",
        "kaggle_token_set": bool(cfg.kaggle_api_token),
        "kaggle_key_set": bool(cfg.kaggle_key),
        "hf_ready": cfg.has_hf_credentials,
        "hf_repo": cfg.hf_repo or "",
        "hf_token_set": bool(cfg.hf_token),
        "closed_api_key_set": cfg.has_closed_api_key,
        "env_status": cfg.status_report(),
    }


def _load_project_eval_samples(project_dir: Path) -> tuple[list[EvalSample], dict[str, Any]]:
    """Charge uniquement les résultats réels du projet s'ils existent sur disque."""
    candidates = [
        project_dir / "eval_samples.json",
        project_dir / "outputs" / "eval_samples.json",
    ]
    meta: dict[str, Any] = {}
    for meta_candidate in (
        project_dir / "eval_meta.json",
        project_dir / "poc_metrics.json",
        project_dir / "outputs" / "poc_metrics.json",
    ):
        if meta_candidate.is_file():
            try:
                loaded_meta = json.loads(meta_candidate.read_text(encoding="utf-8"))
                if isinstance(loaded_meta, dict):
                    meta.update(loaded_meta)
            except (OSError, json.JSONDecodeError):
                pass

    for path in candidates:
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                samples = [
                    EvalSample(
                        question=str(item["question"]),
                        reference_answer=str(item["reference_answer"]),
                        before_answer=str(item["before_answer"]),
                        after_answer=str(item["after_answer"]),
                    )
                    for item in raw
                    if isinstance(item, dict) and item.get("question")
                ]
                if samples:
                    return samples, meta
            except (OSError, json.JSONDecodeError, KeyError, TypeError):
                pass
    return [], meta


def create_web_app(
    env_path: Path = DEFAULT_ENV_PATH,
    projects_dir: Path | None = None,
    memory_path: Path | None = None,
    settings_path: Path | None = None,
    access_code: str | None = None,
) -> FastAPI:
    """Construit l'application FastAPI Griot IA."""
    load_env_file(env_path)

    custom_data_dir = os.environ.get("GRIOT_DATA_DIR", "").strip()
    if custom_data_dir:
        data_root = Path(custom_data_dir)
        resolved_projects_dir = projects_dir or (data_root / "projects")
        resolved_settings_path = settings_path or (data_root / "settings.json")
        resolved_memory_path = memory_path or (data_root / "memory.md")
        staging_dir = data_root / "work" / "staging"
        dataset_staging_dir = data_root / "work" / "dataset_staging"
        output_dir = data_root / "work" / "outputs"
    else:
        resolved_projects_dir = projects_dir or DEFAULT_PROJECTS_DIR
        resolved_settings_path = settings_path or DEFAULT_SETTINGS_PATH
        resolved_memory_path = memory_path or DEFAULT_MEMORY_PATH
        staging_dir = DEFAULT_STAGING_DIR
        dataset_staging_dir = DEFAULT_DATASET_STAGING_DIR
        output_dir = DEFAULT_OUTPUT_DIR

    projects_dir = resolved_projects_dir
    settings_path = resolved_settings_path
    memory_path = resolved_memory_path

    effective_code = access_code if access_code is not None else os.environ.get("GRIOT_ACCESS_CODE", "")
    guard = AccessGuard(
        access_code=effective_code,
        session_secret=os.environ.get("GRIOT_SESSION_SECRET", ""),
    )

    app = FastAPI(title="Griot IA", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def access_control_middleware(request: Request, call_next):
        if not guard.enabled:
            return await call_next(request)

        path = request.url.path
        if path in {"/", "/assets/logo.png", "/api/health", "/api/auth/status", "/api/auth/login", "/api/auth/logout"} or path.startswith("/static/"):
            return await call_next(request)

        token = request.cookies.get(SESSION_COOKIE_NAME)
        if not guard.verify_session_token(token):
            return JSONResponse(
                {"ok": False, "message": "Accès protégé : authentification requise."},
                status_code=401,
            )
        return await call_next(request)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index(request: Request) -> HTMLResponse:
        if guard.enabled and not guard.verify_session_token(request.cookies.get(SESSION_COOKIE_NAME)):
            login_file = STATIC_DIR / "login.html"
            if login_file.is_file():
                return HTMLResponse(login_file.read_text(encoding="utf-8"))
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            return HTMLResponse("<h1>Interface introuvable</h1>", status_code=404)
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/api/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        return {
            "enabled": guard.enabled,
            "authenticated": guard.verify_session_token(request.cookies.get(SESSION_COOKIE_NAME)),
        }

    @app.post("/api/auth/login")
    def auth_login(payload: LoginPayload, request: Request) -> JSONResponse:
        if not guard.enabled:
            return JSONResponse({"ok": True, "enabled": False})

        client_ip = request.client.host if request.client else "unknown"
        limited, retry_after = guard.is_rate_limited(client_ip)
        if limited:
            return JSONResponse(
                {
                    "ok": False,
                    "message": f"Trop de tentatives. Réessayez dans {retry_after} seconde(s).",
                },
                status_code=429,
            )

        if not guard.verify_code(payload.code):
            guard.record_failure(client_ip)
            return JSONResponse(
                {"ok": False, "message": "Code d’accès incorrect."},
                status_code=401,
            )

        guard.clear_failures(client_ip)
        token = guard.create_session_token()
        resp = JSONResponse({"ok": True, "enabled": True})
        is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            secure=is_https,
            max_age=guard.session_ttl_seconds,
        )
        return resp

    @app.post("/api/auth/logout")
    def auth_logout() -> JSONResponse:
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(SESSION_COOKIE_NAME)
        return resp

    @app.get("/assets/logo.png")
    def serve_logo() -> FileResponse:
        return FileResponse(str(DEFAULT_LOGO_PATH), media_type="image/png")

    @app.get("/api/defaults")
    def get_defaults() -> dict[str, Any]:
        return {
            "models": MODEL_PRESETS,
            "durations": DURATION_PRESETS,
            "closed_api_providers": CLOSED_API_PROVIDERS,
            "training_settings": asdict(TrainingSettings()),
        }

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "durations": list(DURATION_PRESETS.keys()),
        }

    # --- Compte & Connexions ---
    @app.get("/api/connections")
    def get_connections() -> dict[str, Any]:
        return _connection_state(env_path)

    @app.post("/api/connections")
    def save_connections(payload: CredentialsPayload) -> dict[str, Any]:
        save_env_credentials(
            env_path=env_path,
            kaggle_username=payload.kaggle_username,
            kaggle_api_token=payload.kaggle_api_token,
            kaggle_key=payload.kaggle_key,
            hf_token=payload.hf_token,
            hf_repo=payload.hf_repo,
            closed_api_key=payload.closed_api_key,
        )
        state = _connection_state(env_path)
        state["message"] = "Identifiants enregistrés localement dans .env (jamais exposés)."
        return state

    @app.post("/api/connections/test-kaggle")
    def check_kaggle_connection() -> JSONResponse:
        cfg = AppConfig.from_env(env_path=env_path)
        try:
            msg = test_kaggle_connection(cfg)
            return JSONResponse({"ok": True, "message": msg})
        except KaggleRunnerError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    @app.post("/api/connections/test-hf")
    def check_hf_connection() -> JSONResponse:
        cfg = AppConfig.from_env(env_path=env_path)
        try:
            repo = ensure_private_repo(cfg)
            return JSONResponse({"ok": True, "message": f"Dépôt privé Hugging Face prêt : {repo}"})
        except HFTrackerError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    @app.post("/api/connections/test-llm")
    def check_llm_connection(payload: TestLLMPayload | None = None) -> JSONResponse:
        cfg = AppConfig.from_env(env_path=env_path)
        app_settings = load_app_settings(settings_path)
        if not cfg.has_closed_api_key or not cfg.closed_api_key:
            return JSONResponse(
                {
                    "ok": False,
                    "message": "Aucune clé API modèle (GRIOT_CLOSED_API_KEY) enregistrée.",
                },
                status_code=400,
            )
        provider = (payload.provider if payload else "").strip() or app_settings.closed_provider
        model_name = (payload.model_name if payload else "").strip() or app_settings.closed_model_name
        base_url = (payload.base_url if payload else "").strip() or app_settings.closed_base_url
        try:
            reply = generate_chat_reply(
                provider=provider,
                model_name=model_name,
                api_key=cfg.closed_api_key,
                system_prompt="Réponds brièvement en français.",
                user_message="Réponds exactement par : Connexion API modèle réussie.",
                base_url=base_url,
                timeout_seconds=20.0,
            )
            return JSONResponse(
                {
                    "ok": True,
                    "message": f"API modèle ({provider} / {model_name}) connectée.",
                    "preview": reply[:120],
                }
            )
        except LLMClientError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

    # --- Paramètres complets (App, Compte, Modèle, Confidentialité, Système) ---
    @app.get("/api/settings")
    def get_settings() -> dict[str, Any]:
        app_settings = load_app_settings(settings_path)
        projects_count = len([p for p in projects_dir.iterdir() if p.is_dir()]) if projects_dir.is_dir() else 0
        return {
            "settings": app_settings.to_dict(),
            "connections": _connection_state(env_path),
            "catalogs": {
                "models": MODEL_PRESETS,
                "durations": DURATION_PRESETS,
                "closed_api_providers": CLOSED_API_PROVIDERS,
            },
            "system": {
                "versions": get_system_versions(),
                "paths": {
                    "env_file": str(env_path),
                    "settings_file": str(settings_path),
                    "projects_dir": str(projects_dir),
                    "memory_file": str(memory_path),
                },
                "projects_count": projects_count,
            },
        }

    @app.put("/api/settings")
    def update_settings(payload: dict[str, Any]) -> JSONResponse:
        try:
            merged = load_app_settings(settings_path).to_dict()
            for k, v in payload.items():
                if k == "training_defaults" and isinstance(v, dict):
                    td = dict(merged.get("training_defaults", {}))
                    td.update(v)
                    merged["training_defaults"] = td
                else:
                    merged[k] = v
            updated = AppSettings.from_dict(merged)
            save_app_settings(settings_path, updated)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"ok": False, "message": f"Paramètre invalide : {exc}"}, status_code=400)
        return JSONResponse(
            {
                "ok": True,
                "settings": updated.to_dict(),
                "message": "Paramètres de l'application enregistrés.",
            }
        )

    @app.post("/api/settings/reset")
    def reset_settings() -> dict[str, Any]:
        defaults = AppSettings()
        save_app_settings(settings_path, defaults)
        return {
            "ok": True,
            "settings": defaults.to_dict(),
            "message": "Paramètres réinitialisés aux valeurs par défaut.",
        }

    @app.get("/api/settings/export", response_class=PlainTextResponse)
    def export_settings() -> PlainTextResponse:
        app_settings = load_app_settings(settings_path)
        payload = {
            "griot_ia_config": app_settings.to_dict(),
            "connections_summary": _connection_state(env_path)["env_status"],
            "system_versions": get_system_versions(),
        }
        return PlainTextResponse(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            headers={"Content-Disposition": "attachment; filename=griot_config.json"},
        )

    # --- Projets & Documents ---
    @app.post("/api/projects/prepare")
    async def prepare_project(
        project_name: str = Form(...),
        domain: str = Form(...),
        duration_preset: str = Form("Essai rapide (15 min)"),
        duration_minutes: int | None = Form(None),
        seed: int = Form(42),
        model_name: str = Form(MODEL_PRESETS[0]["id"]),
        max_seq_length: int = Form(1024),
        lora_r: int = Form(16),
        lora_alpha: int = Form(16),
        learning_rate: float = Form(2e-4),
        batch_size: int = Form(2),
        checkpoint_every_steps: int = Form(10),
        max_chunk_chars: int = Form(700),
        overlap_lines: int = Form(1),
        system_prompt: str = Form(TrainingSettings().system_prompt),
        custom_script_path: str = Form(""),
        accepted_privacy: bool = Form(False),
        allow_sensitive: bool = Form(False),
        files: list[UploadFile] = File(default=[]),
    ) -> JSONResponse:
        app_settings = load_app_settings(settings_path)
        if app_settings.require_cloud_consent and not accepted_privacy:
            return JSONResponse(
                {
                    "ok": False,
                    "message": "Veuillez confirmer que vos documents quittent votre PC vers votre compte Kaggle privé.",
                },
                status_code=400,
            )

        effective_allow_sensitive = allow_sensitive or (not app_settings.reject_sensitive_by_default)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_paths: list[Path] = []

            for idx, upload in enumerate(files):
                if not upload.filename:
                    continue
                safe_name = Path(upload.filename).name
                slot_dir = tmp_path / f"up_{idx:03d}"
                slot_dir.mkdir(parents=True, exist_ok=True)
                dest = slot_dir / safe_name
                with dest.open("wb") as out_f:
                    shutil.copyfileobj(upload.file, out_f)
                input_paths.append(dest)

            if not input_paths:
                return JSONResponse(
                    {"ok": False, "message": "Importez au moins un document réel (.pdf, .docx, .txt, .md, .jsonl)."},
                    status_code=400,
                )

            settings = TrainingSettings(
                model_name=model_name.strip() or app_settings.training_defaults.model_name,
                max_seq_length=max(256, min(4096, int(max_seq_length))),
                lora_r=max(4, min(128, int(lora_r))),
                lora_alpha=max(4, min(256, int(lora_alpha))),
                learning_rate=float(learning_rate),
                batch_size=max(1, min(16, int(batch_size))),
                gradient_accumulation_steps=app_settings.training_defaults.gradient_accumulation_steps,
                checkpoint_every_steps=max(2, min(200, int(checkpoint_every_steps))),
                max_chunk_chars=max(200, min(2000, int(max_chunk_chars))),
                overlap_lines=max(0, min(5, int(overlap_lines))),
                system_prompt=system_prompt.strip() or app_settings.training_defaults.system_prompt,
                custom_script_path=custom_script_path.strip(),
            )

            try:
                cfg, project_dir = create_project(
                    projects_root=projects_dir,
                    name=project_name,
                    domain=domain,
                    duration_preset=duration_preset,
                    duration_minutes=duration_minutes,
                    seed=seed,
                    settings=settings,
                )
                ingest_report = ingest_documents(input_paths, allow_sensitive=effective_allow_sensitive)
                proposals = propose_qa_from_documents(
                    ingest_report,
                    domain=cfg.domain,
                    max_chunk_chars=settings.max_chunk_chars,
                    overlap_lines=settings.overlap_lines,
                )
                save_qa_jsonl(proposals, project_dir / "qa_proposals.jsonl")
                sources_meta = {
                    "files": [
                        {
                            "name": doc.source,
                            "removed_empty_lines": doc.removed_empty_lines,
                            "removed_duplicate_lines": doc.removed_duplicate_lines,
                        }
                        for doc in ingest_report.documents
                    ],
                    "stats": {
                        "documents_count": len(ingest_report.documents),
                        "removed_empty_lines": ingest_report.total_removed_empty_lines,
                        "removed_duplicate_lines": ingest_report.total_removed_duplicate_lines,
                        "proposed_count": len(proposals),
                    },
                }
                (project_dir / "sources_meta.json").write_text(
                    json.dumps(sources_meta, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                estimate = estimate_steps_for_duration(cfg.duration_minutes)
            except SensitiveDataError as exc:
                return JSONResponse({"ok": False, "message": str(exc), "sensitive": True}, status_code=400)
            except (ValueError, DataPrepError) as exc:
                return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

        return JSONResponse(
            {
                "ok": True,
                "project": cfg.to_dict(),
                "project_dir": str(project_dir),
                "estimate": asdict(estimate),
                "sources": sources_meta["files"],
                "stats": sources_meta["stats"],
                "items": [item.to_dict() for item in proposals],
            }
        )

    @app.get("/api/projects")
    def get_projects() -> dict[str, Any]:
        return {"ok": True, "projects": list_saved_projects(projects_dir)}

    @app.get("/api/projects/{slug}")
    def get_project_detail(slug: str) -> JSONResponse:
        try:
            project_dir = resolve_safe_project_dir(projects_dir, slug)
        except ValueError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

        meta_file = project_dir / "project.json"
        if not meta_file.is_file():
            return JSONResponse({"ok": False, "message": "Projet introuvable."}, status_code=404)

        proj = json.loads(meta_file.read_text(encoding="utf-8"))
        qa_file = project_dir / "qa_reviewed.jsonl"
        if not qa_file.is_file():
            qa_file = project_dir / "qa_proposals.jsonl"
        items = load_qa_jsonl(qa_file) if qa_file.is_file() else []

        sources_meta: dict[str, Any] = {"files": [], "stats": {}}
        sources_file = project_dir / "sources_meta.json"
        if sources_file.is_file():
            try:
                sources_meta = json.loads(sources_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass

        train_count = (
            len([l for l in (project_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
            if (project_dir / "train.jsonl").is_file()
            else 0
        )
        test_count = (
            len([l for l in (project_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()])
            if (project_dir / "test.jsonl").is_file()
            else 0
        )
        estimate = estimate_steps_for_duration(int(proj.get("duration_minutes", 15)))
        kaggle_run: dict[str, Any] = {}
        kaggle_run_file = project_dir / "kaggle_run.json"
        if kaggle_run_file.is_file():
            try:
                kaggle_run = json.loads(kaggle_run_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        eval_samples, _ = _load_project_eval_samples(project_dir)
        return JSONResponse(
            {
                "ok": True,
                "project": proj,
                "project_dir": str(project_dir),
                "estimate": asdict(estimate),
                "sources": sources_meta.get("files", []),
                "stats": sources_meta.get("stats", {}),
                "items": [item.to_dict() for item in items],
                "train_count": train_count,
                "test_count": test_count,
                "kaggle_run": kaggle_run,
                "has_evaluation": bool(eval_samples),
            }
        )

    @app.post("/api/projects/{slug}/qa")
    def save_project_qa(slug: str, items: list[QAItemPayload]) -> JSONResponse:
        try:
            project_dir = resolve_safe_project_dir(projects_dir, slug)
        except ValueError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        if not project_dir.is_dir():
            return JSONResponse({"ok": False, "message": "Projet introuvable."}, status_code=404)

        qa_items = [
            QAItem(
                id=item.id,
                question=item.question,
                answer=item.answer,
                source=item.source,
                status=item.status if item.status in {"pending", "approved", "rejected"} else "pending",
            )
            for item in items
        ]
        save_qa_jsonl(qa_items, project_dir / "qa_reviewed.jsonl")
        return JSONResponse({"ok": True, "saved_count": len(qa_items)})

    @app.delete("/api/projects/{slug}")
    def remove_project(slug: str) -> JSONResponse:
        try:
            project_dir = resolve_safe_project_dir(projects_dir, slug)
        except ValueError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        if not project_dir.is_dir():
            return JSONResponse({"ok": False, "message": "Projet introuvable."}, status_code=404)
        shutil.rmtree(project_dir)
        return JSONResponse({"ok": True})

    @app.post("/api/qa/split")
    def split_dataset(payload: SplitPayload) -> JSONResponse:
        qa_items = [
            QAItem(
                id=item.id,
                question=item.question,
                answer=item.answer,
                source=item.source,
                status=item.status if item.status in {"pending", "approved", "rejected"} else "pending",
            )
            for item in payload.items
        ]
        target_dir = Path(payload.project_dir) if payload.project_dir else (projects_dir / "projet-courant")
        target_dir.mkdir(parents=True, exist_ok=True)
        save_qa_jsonl(qa_items, target_dir / "qa_reviewed.jsonl")

        try:
            split = split_train_test(
                qa_items,
                test_ratio=round(payload.test_percent / 100.0, 2),
                seed=payload.seed,
                only_approved=True,
            )
            sys_prompt = payload.system_prompt.strip() or TrainingSettings().system_prompt
            train_path = export_sft_jsonl(split.train, target_dir / "train.jsonl", system_prompt=sys_prompt)
            test_path = save_qa_jsonl(split.test, target_dir / "test.jsonl")
        except DatasetSplitError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

        return JSONResponse(
            {
                "ok": True,
                "train_count": len(split.train),
                "test_count": len(split.test),
                "test_percent": payload.test_percent,
                "seed": payload.seed,
                "train_file": train_path.name,
                "test_file": test_path.name,
                "project_dir": str(target_dir),
                "meets_recette_50": len(split.test) >= 50,
            }
        )

    @app.post("/api/training/estimate")
    def estimate_training(payload: EstimatePayload) -> JSONResponse:
        try:
            est = estimate_steps_for_duration(
                duration_minutes=payload.duration_minutes,
                seconds_per_step=payload.seconds_per_step,
            )
        except ValueError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse({"ok": True, "estimate": asdict(est)})

    @app.post("/api/kaggle/launch")
    def kaggle_launch(payload: KaggleLaunchPayload | None = None) -> JSONResponse:
        cfg = AppConfig.from_env(env_path=env_path)
        app_settings = load_app_settings(settings_path)
        proj_dir_str = payload.project_dir.strip() if payload else ""
        proj_dir = Path(proj_dir_str) if proj_dir_str else None

        if not (
            proj_dir
            and (proj_dir / "project.json").is_file()
            and (proj_dir / "train.jsonl").is_file()
            and (proj_dir / "test.jsonl").is_file()
        ):
            return JSONResponse(
                {
                    "ok": False,
                    "message": "Préparez d'abord un projet et générez le jeu train/test (étape 3) avant de lancer l'entraînement Kaggle.",
                },
                status_code=400,
            )

        if not DEFAULT_TRAIN_NOTEBOOK_PATH.is_file():
            return JSONResponse(
                {"ok": False, "message": "Notebook d'entraînement griot_train.ipynb introuvable."},
                status_code=500,
            )

        try:
            proj_meta = json.loads((proj_dir / "project.json").read_text(encoding="utf-8"))
            proj_slug = str(proj_meta.get("slug", "projet"))
            dataset_ref = upload_private_dataset(
                config=cfg,
                files=[proj_dir / "project.json", proj_dir / "train.jsonl", proj_dir / "test.jsonl"],
                staging_dir=dataset_staging_dir,
                dataset_slug=f"griot-ia-data-{proj_slug}",
                title=f"Griot IA Data - {proj_meta.get('name', proj_slug)}",
            )
            ref = push_notebook(
                config=cfg,
                notebook_path=DEFAULT_TRAIN_NOTEBOOK_PATH,
                staging_dir=staging_dir,
                slug=app_settings.kaggle_kernel_slug,
                is_private=app_settings.kaggle_private_notebook,
                enable_gpu=app_settings.kaggle_enable_gpu,
                enable_internet=app_settings.kaggle_enable_internet,
                dataset_sources=(dataset_ref,),
            )
            (proj_dir / "kaggle_run.json").write_text(
                json.dumps({"kernel_ref": ref, "dataset_ref": dataset_ref}, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except KaggleRunnerError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse({"ok": True, "kernel_ref": ref, "dataset_ref": dataset_ref, "message": f"Entraînement privé lancé : {ref}"})

    @app.get("/api/kaggle/status")
    def kaggle_status(kernel_ref: str = "") -> JSONResponse:
        cfg = AppConfig.from_env(env_path=env_path)
        app_settings = load_app_settings(settings_path)
        ref = kernel_ref.strip() or (
            f"{cfg.kaggle_username}/{app_settings.kaggle_kernel_slug}" if cfg.kaggle_username else ""
        )
        if not ref:
            return JSONResponse({"ok": False, "message": "Compte Kaggle non configuré."}, status_code=400)
        try:
            status = get_kernel_status(cfg, ref)
        except KaggleRunnerError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse({"ok": True, "kernel_ref": ref, "status": status})

    @app.post("/api/kaggle/download")
    def kaggle_download(payload: KaggleRefPayload) -> JSONResponse:
        cfg = AppConfig.from_env(env_path=env_path)
        app_settings = load_app_settings(settings_path)
        ref = payload.kernel_ref.strip() or (
            f"{cfg.kaggle_username}/{app_settings.kaggle_kernel_slug}" if cfg.kaggle_username else ""
        )
        if not ref:
            return JSONResponse({"ok": False, "message": "Compte Kaggle non configuré."}, status_code=400)
        try:
            dest = download_kernel_output(cfg, ref, output_dir)
        except KaggleRunnerError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)

        synced_files: list[str] = []
        proj_dir_str = payload.project_dir.strip()
        if proj_dir_str:
            proj_dir = Path(proj_dir_str)
            if proj_dir.is_dir():
                for fname in ("eval_samples.json", "poc_metrics.json"):
                    for candidate in (dest / fname, dest / "outputs" / fname):
                        if candidate.is_file():
                            shutil.copy2(candidate, proj_dir / fname)
                            synced_files.append(fname)
                            break
                if "eval_samples.json" in synced_files:
                    (proj_dir / "eval_meta.json").write_text(
                        json.dumps({"source": "kaggle", "kernel_ref": ref}, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )

        return JSONResponse(
            {
                "ok": True,
                "output_dir": str(dest),
                "synced_files": synced_files,
                "message": f"Résultats téléchargés dans {dest}"
                + (f" ({', '.join(synced_files)} importés dans le projet)" if synced_files else ""),
            }
        )

    @app.get("/api/hf/progress")
    def hf_progress(run_id: str = "") -> JSONResponse:
        cfg = AppConfig.from_env(env_path=env_path)
        if not cfg.has_hf_credentials:
            return JSONResponse(
                {"ok": False, "message": "Canal Hugging Face non configuré (HF_TOKEN et GRIOT_HF_REPO)."},
                status_code=400,
            )
        target_run = run_id.strip() or "default"
        try:
            progress = fetch_progress(cfg, target_run)
            checkpoints = list_checkpoints(cfg, target_run)
        except HFTrackerError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse(
            {
                "ok": True,
                "progress": progress.to_dict() if progress else None,
                "checkpoints": checkpoints,
            }
        )

    @app.get("/api/projects/{slug}/evaluation")
    def project_evaluation(slug: str, pass_threshold: float = 0.40, min_gain_pct: float = 1.0) -> JSONResponse:
        try:
            project_dir = resolve_safe_project_dir(projects_dir, slug)
        except ValueError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        if not project_dir.is_dir():
            return JSONResponse({"ok": False, "message": "Projet introuvable."}, status_code=404)

        samples, meta = _load_project_eval_samples(project_dir)
        if not samples:
            return JSONResponse(
                {
                    "ok": True,
                    "has_report": False,
                    "project_slug": slug,
                    "message": "Aucune évaluation enregistrée pour ce projet. Téléchargez les résultats Kaggle ou lancez une évaluation via votre API modèle.",
                }
            )
        report = evaluate_before_after(
            samples,
            pass_threshold=max(0.1, min(0.95, pass_threshold)),
            min_gain_pct=max(0.1, min(20.0, min_gain_pct)),
        )
        out = report.to_dict()
        out["ok"] = True
        out["has_report"] = True
        out["source"] = meta.get("source", "kaggle")
        out["meta"] = meta
        return JSONResponse(out)

    @app.post("/api/projects/{slug}/evaluate")
    def run_project_api_evaluation(slug: str, payload: EvaluateProjectPayload | None = None) -> JSONResponse:
        try:
            project_dir = resolve_safe_project_dir(projects_dir, slug)
        except ValueError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        if not project_dir.is_dir():
            return JSONResponse({"ok": False, "message": "Projet introuvable."}, status_code=404)

        cfg = AppConfig.from_env(env_path=env_path)
        app_settings = load_app_settings(settings_path)
        if not cfg.has_closed_api_key or not cfg.closed_api_key:
            return JSONResponse(
                {
                    "ok": False,
                    "message": "Configurez une clé API modèle (GRIOT_CLOSED_API_KEY) dans Paramètres > Mémoire & API ou téléchargez vos résultats Kaggle.",
                },
                status_code=400,
            )

        test_items: list[QAItem] = []
        test_file = project_dir / "test.jsonl"
        if test_file.is_file():
            test_items = load_qa_jsonl(test_file)
        if not test_items:
            qa_file = project_dir / "qa_reviewed.jsonl"
            if not qa_file.is_file():
                qa_file = project_dir / "qa_proposals.jsonl"
            if qa_file.is_file():
                loaded = load_qa_jsonl(qa_file)
                approved = [x for x in loaded if x.status == "approved"]
                test_items = approved or loaded

        if not test_items:
            return JSONResponse(
                {"ok": False, "message": "Aucune paire Q/R ou jeu test.jsonl dans ce projet."},
                status_code=400,
            )

        # Limite à 15 questions par appel pour un retour rapide et fiable
        selected = test_items[:15]
        knowledge_file = project_dir / "qa_reviewed.jsonl"
        if not knowledge_file.is_file():
            knowledge_file = project_dir / "qa_proposals.jsonl"
        all_qa = load_qa_jsonl(knowledge_file) if knowledge_file.is_file() else []
        knowledge_pool = [x for x in all_qa if x.status == "approved"] or all_qa

        sys_prompt = app_settings.training_defaults.system_prompt
        meta_file = project_dir / "project.json"
        if meta_file.is_file():
            try:
                proj_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                sys_prompt = str(proj_meta.get("settings", {}).get("system_prompt") or sys_prompt)
            except (OSError, json.JSONDecodeError):
                pass

        eval_samples: list[EvalSample] = []
        try:
            for item in selected:
                before = generate_chat_reply(
                    provider=app_settings.closed_provider,
                    model_name=app_settings.closed_model_name,
                    api_key=cfg.closed_api_key,
                    system_prompt="Tu es un assistant généraliste. Réponds brièvement sans connaître le contexte interne.",
                    user_message=item.question,
                    base_url=app_settings.closed_base_url,
                    timeout_seconds=25.0,
                )

                _, mem_hits = retrieve_relevant_entries(
                    memory_path, item.question, top_k=app_settings.memory_top_k, min_score=0.20
                )
                ranked_ctx = sorted(
                    [k for k in knowledge_pool if k.question != item.question],
                    key=lambda k: max(token_f1_score(item.question, k.question), token_f1_score(item.question, k.answer)),
                    reverse=True,
                )[:4]
                ctx_lines: list[str] = []
                if mem_hits:
                    ctx_lines.append("Règles prioritaires validées (memory.md) :")
                    for m in mem_hits:
                        ctx_lines.append(f"- {m.correction}")
                if ranked_ctx:
                    ctx_lines.append("Extraits métier du projet :")
                    for c in ranked_ctx:
                        ctx_lines.append(f"- Q: {c.question} | R: {c.answer}")

                after_sys = sys_prompt
                if ctx_lines:
                    after_sys = f"{sys_prompt}\n\n" + "\n".join(ctx_lines)

                after = generate_chat_reply(
                    provider=app_settings.closed_provider,
                    model_name=app_settings.closed_model_name,
                    api_key=cfg.closed_api_key,
                    system_prompt=after_sys,
                    user_message=item.question,
                    base_url=app_settings.closed_base_url,
                    timeout_seconds=25.0,
                )
                eval_samples.append(
                    EvalSample(
                        question=item.question,
                        reference_answer=item.answer,
                        before_answer=before,
                        after_answer=after,
                    )
                )
        except LLMClientError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=502)

        (project_dir / "eval_samples.json").write_text(
            json.dumps([asdict(s) for s in eval_samples], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        eval_meta = {
            "source": "api",
            "provider": app_settings.closed_provider,
            "model_name": app_settings.closed_model_name,
            "evaluated_count": len(eval_samples),
        }
        (project_dir / "eval_meta.json").write_text(
            json.dumps(eval_meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        thresh = payload.pass_threshold if payload else 0.40
        gain = payload.min_gain_pct if payload else 1.0
        report = evaluate_before_after(
            eval_samples,
            pass_threshold=max(0.1, min(0.95, thresh)),
            min_gain_pct=max(0.1, min(20.0, gain)),
        )
        out = report.to_dict()
        out["ok"] = True
        out["has_report"] = True
        out["source"] = "api"
        out["meta"] = eval_meta
        return JSONResponse(out)

    @app.get("/api/projects/{slug}/evaluation/markdown", response_class=PlainTextResponse)
    def project_evaluation_markdown(slug: str, pass_threshold: float = 0.40, min_gain_pct: float = 1.0) -> PlainTextResponse:
        try:
            project_dir = resolve_safe_project_dir(projects_dir, slug)
        except ValueError as exc:
            return PlainTextResponse(str(exc), status_code=400)
        samples, _ = _load_project_eval_samples(project_dir)
        if not samples:
            return PlainTextResponse("Aucune évaluation disponible pour ce projet.", status_code=404)
        report = evaluate_before_after(
            samples,
            pass_threshold=max(0.1, min(0.95, pass_threshold)),
            min_gain_pct=max(0.1, min(20.0, min_gain_pct)),
        )
        return PlainTextResponse(
            render_markdown_report(report),
            headers={"Content-Disposition": f"attachment; filename=rapport_{slug}.md"},
        )

    # Mode mémoire (memory.md) — F12, F13
    @app.get("/api/memory")
    def get_memory() -> dict[str, Any]:
        summary, entries = load_memory_entries(memory_path)
        return {
            "path": str(memory_path),
            "summary": summary,
            "total": len(entries),
            "validated_count": sum(1 for e in entries if e.status == "validée"),
            "entries": [asdict(e) for e in entries],
        }

    @app.post("/api/memory")
    def create_memory(payload: MemoryCreatePayload) -> JSONResponse:
        try:
            entry = add_memory_entry(
                memory_path=memory_path,
                question=payload.question,
                wrong_answer=payload.wrong_answer,
                correction=payload.correction,
                source=payload.source,
                auto_validate=payload.auto_validate,
            )
            app_settings = load_app_settings(settings_path)
            if app_settings.memory_auto_summarize:
                summarize_memory_if_needed(
                    memory_path,
                    max_entries=app_settings.memory_max_entries,
                    keep_recent=app_settings.memory_keep_recent,
                )
        except ValueError as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse({"ok": True, "entry": asdict(entry)})

    @app.patch("/api/memory/{entry_id}")
    def update_memory_status(entry_id: str, payload: MemoryStatusPayload) -> JSONResponse:
        try:
            entry = set_memory_status(memory_path, entry_id=entry_id, new_status=payload.status)
        except (ValueError, KeyError) as exc:
            return JSONResponse({"ok": False, "message": str(exc)}, status_code=400)
        return JSONResponse({"ok": True, "entry": asdict(entry)})

    @app.post("/api/memory/summarize")
    def compact_memory(max_entries: int | None = None, keep_recent: int | None = None) -> dict[str, Any]:
        app_settings = load_app_settings(settings_path)
        did_compact, archived = summarize_memory_if_needed(
            memory_path,
            max_entries=max_entries or app_settings.memory_max_entries,
            keep_recent=keep_recent or app_settings.memory_keep_recent,
        )
        summary, entries = load_memory_entries(memory_path)
        return {
            "ok": True,
            "compacted": did_compact,
            "archived_count": archived,
            "remaining_count": len(entries),
            "summary": summary,
        }

    @app.post("/api/chat")
    def chat_preview(payload: ChatPayload) -> JSONResponse:
        question = payload.message.strip()
        if not question:
            return JSONResponse({"ok": True, "reply": "", "source": "", "used_memory": False, "mode": "empty"})

        app_settings = load_app_settings(settings_path)
        cfg = AppConfig.from_env(env_path=env_path)
        _, mem_hits = retrieve_relevant_entries(
            memory_path, question, top_k=app_settings.memory_top_k, min_score=0.25
        )

        # Récupère les Q/R du projet actif (payload ou disque)
        items = list(payload.items)
        if not items and payload.project_dir.strip():
            p_dir = Path(payload.project_dir.strip())
            qa_path = p_dir / "qa_reviewed.jsonl"
            if not qa_path.is_file():
                qa_path = p_dir / "qa_proposals.jsonl"
            if qa_path.is_file():
                items = [
                    QAItemPayload(
                        id=it.id,
                        question=it.question,
                        answer=it.answer,
                        source=it.source,
                        status=it.status,
                    )
                    for it in load_qa_jsonl(qa_path)
                ]

        approved = [i for i in items if i.status == "approved"] or items

        # Mode mémoire strict sans appel externe si aucune correspondance dans memory.md
        if payload.mode == "memory" and not mem_hits:
            return JSONResponse(
                {
                    "ok": True,
                    "reply": (
                        "Aucune correction validée dans memory.md ne correspond encore à cette question. "
                        "Cliquez sur « Corriger dans memory.md » ou passez en mode Entraînement."
                    ),
                    "source": "memory.md",
                    "used_memory": True,
                    "mode": "memory_miss",
                }
            )

        # Si une vraie clé API modèle est configurée, appel LLM réel enrichi par memory.md + contexte projet
        if cfg.has_closed_api_key and cfg.closed_api_key:
            sys_prompt = payload.system_prompt.strip() or app_settings.training_defaults.system_prompt
            context_blocks: list[str] = []
            if mem_hits:
                context_blocks.append(
                    "RÈGLES PRIORITAIRES VALIDÉES (memory.md) — respecte-les strictement :\n"
                    + "\n".join(f"- {h.correction} (source: {h.source})" for h in mem_hits)
                )
            if payload.mode != "memory" and approved:
                ranked = sorted(
                    approved,
                    key=lambda it: max(token_f1_score(question, it.question), token_f1_score(question, it.answer)),
                    reverse=True,
                )[:4]
                relevant = [
                    it
                    for it in ranked
                    if max(token_f1_score(question, it.question), token_f1_score(question, it.answer)) >= 0.08
                ]
                if relevant:
                    context_blocks.append(
                        "EXTRAITS VALIDÉS DU PROJET :\n"
                        + "\n".join(f"- Q: {it.question}\n  R: {it.answer} (source: {it.source})" for it in relevant)
                    )

            full_system = sys_prompt
            if context_blocks:
                full_system = f"{sys_prompt}\n\n" + "\n\n".join(context_blocks)

            try:
                reply = generate_chat_reply(
                    provider=app_settings.closed_provider,
                    model_name=app_settings.closed_model_name,
                    api_key=cfg.closed_api_key,
                    system_prompt=full_system,
                    user_message=question,
                    base_url=app_settings.closed_base_url,
                    timeout_seconds=35.0,
                )
                src = f"{app_settings.closed_provider} / {app_settings.closed_model_name}"
                if mem_hits:
                    src += f" + memory.md ({mem_hits[0].entry_id})"
                return JSONResponse(
                    {
                        "ok": True,
                        "reply": reply,
                        "source": src,
                        "used_memory": bool(mem_hits),
                        "mode": "llm",
                    }
                )
            except LLMClientError as exc:
                return JSONResponse({"ok": False, "message": str(exc)}, status_code=502)

        # Sans clé API externe : recherche exacte locale (memory.md puis Q/R validées)
        if mem_hits:
            hit = mem_hits[0]
            return JSONResponse(
                {
                    "ok": True,
                    "reply": hit.correction,
                    "source": f"memory.md ({hit.entry_id} • {hit.source})",
                    "used_memory": True,
                    "mode": "local_memory",
                }
            )

        if not approved:
            return JSONResponse(
                {
                    "ok": True,
                    "reply": (
                        "Aucune connaissance n'est encore chargée dans ce projet et aucune API modèle n'est configurée. "
                        "Importez vos documents à l'étape 2 ou configurez une clé API dans Paramètres > Mémoire & API."
                    ),
                    "source": "",
                    "used_memory": False,
                    "mode": "empty",
                }
            )

        best = max(
            approved,
            key=lambda it: max(token_f1_score(question, it.question), token_f1_score(question, it.answer)),
        )
        score = max(token_f1_score(question, best.question), token_f1_score(question, best.answer))
        if score < 0.12:
            return JSONResponse(
                {
                    "ok": True,
                    "reply": (
                        "Aucune correspondance directe dans vos Q/R validées locales. "
                        "Ajoutez une paire Q/R à l'étape 3 ou configurez une clé API dans Paramètres > Mémoire & API pour des réponses génératives complètes."
                    ),
                    "source": "",
                    "used_memory": False,
                    "mode": "local_miss",
                }
            )
        return JSONResponse(
            {
                "ok": True,
                "reply": best.answer,
                "source": f"Base locale ({best.source})",
                "used_memory": False,
                "mode": "local_qa",
            }
        )

    return app
