"""Tests unitaires et API pour la gestion de projet (F1) et l'interface web FastAPI."""

from pathlib import Path

from fastapi.testclient import TestClient

from griot_ia.project import create_project, save_env_credentials, slugify_project
from griot_ia.web_app import _load_latest_eval_samples, create_web_app


def test_slugify_and_create_project(tmp_path: Path):
    assert slugify_project("  Mon Projet Cybersécurité! ") == "mon-projet-cybers-curit"
    cfg, project_dir = create_project(
        projects_root=tmp_path,
        name="Démo Cyber",
        domain="Sensibilisation à la cybersécurité",
        duration_preset="Essai rapide (15 min)",
    )
    assert cfg.duration_minutes == 15
    assert (project_dir / "project.json").is_file()


def test_save_env_credentials_normalizes_user_and_preserves_existing(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "")
    env_file = tmp_path / ".env"
    env_file.write_text("KAGGLE_KEY=legacy_key\n", encoding="utf-8")

    save_env_credentials(
        env_path=env_file,
        kaggle_username="https://www.kaggle.com/adams331",
        kaggle_api_token="tok_secret_value",
    )
    content = env_file.read_text(encoding="utf-8")
    assert "KAGGLE_USERNAME=adams331" in content
    assert "KAGGLE_API_TOKEN=tok_secret_value" in content
    assert "KAGGLE_KEY=legacy_key" in content


def test_web_app_full_local_workflow(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "")
    env_file = tmp_path / ".env"
    projects_dir = tmp_path / "projects"
    memory_file = tmp_path / "memory.md"
    settings_file = tmp_path / "settings.json"

    app = create_web_app(
        env_path=env_file,
        projects_dir=projects_dir,
        memory_path=memory_file,
        settings_path=settings_file,
    )
    client = TestClient(app)

    # Page d'accueil et logo
    home = client.get("/")
    assert home.status_code == 200
    assert "Griot IA" in home.text
    assert "mobile-tabbar" in home.text

    logo = client.get("/assets/logo.png")
    assert logo.status_code == 200

    # Sauvegarde des identifiants sans fuite de secret
    conn = client.post(
        "/api/connections",
        json={
            "kaggle_username": "https://www.kaggle.com/adams331",
            "kaggle_api_token": "tok_secret_1234",
        },
    )
    assert conn.status_code == 200
    body = conn.json()
    assert body["kaggle_ready"] is True
    assert body["kaggle_username"] == "adams331"
    assert "tok_secret_1234" not in str(body)

    # Refus sans acceptation de confidentialité
    denied = client.post(
        "/api/projects/prepare",
        data={
            "project_name": "Cyber",
            "domain": "Cybersécurité",
            "duration_preset": "Essai rapide (15 min)",
            "accepted_privacy": "false",
            "use_demo": "true",
        },
    )
    assert denied.status_code == 400

    # Chargement avec le corpus de démo cybersécurité et paramètres avancés
    prep = client.post(
        "/api/projects/prepare",
        data={
            "project_name": "Cyber",
            "domain": "Sensibilisation à la cybersécurité",
            "duration_preset": "Essai rapide (15 min)",
            "duration_minutes": "20",
            "seed": "123",
            "model_name": "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
            "lora_r": "32",
            "accepted_privacy": "true",
            "use_demo": "true",
        },
    )
    assert prep.status_code == 200
    prep_data = prep.json()
    assert prep_data["ok"] is True
    assert prep_data["project"]["duration_minutes"] == 20
    assert prep_data["project"]["seed"] == 123
    assert prep_data["project"]["settings"]["lora_r"] == 32
    assert prep_data["estimate"]["estimated_steps"] >= 5
    assert prep_data["stats"]["documents_count"] == 3
    items = prep_data["items"]
    assert len(items) >= 2

    # Approbation et split train / test
    for item in items:
        item["status"] = "approved"
    split = client.post(
        "/api/qa/split",
        json={
            "items": items,
            "test_percent": 20,
            "project_dir": prep_data["project_dir"],
        },
    )
    assert split.status_code == 200
    split_data = split.json()
    assert split_data["train_count"] >= 1
    assert split_data["test_count"] >= 1
    assert (Path(prep_data["project_dir"]) / "train.jsonl").is_file()
    assert (Path(prep_data["project_dir"]) / "test.jsonl").is_file()

    # Vérifie le listing et la reprise multi-projets (façon NotebookLM)
    list_resp = client.get("/api/projects")
    assert list_resp.status_code == 200
    projects = list_resp.json()["projects"]
    assert len(projects) == 1
    slug = projects[0]["slug"]
    assert projects[0]["sources_count"] == 3

    detail_resp = client.get(f"/api/projects/{slug}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["train_count"] == split_data["train_count"]

    # Sauvegarde auto des Q/R éditées
    items[0]["question"] = "Question mise à jour ?"
    save_qa_resp = client.post(f"/api/projects/{slug}/qa", json=items)
    assert save_qa_resp.status_code == 200
    reloaded = client.get(f"/api/projects/{slug}").json()["items"]
    assert reloaded[0]["question"] == "Question mise à jour ?"

    # Suppression d'un projet
    del_resp = client.delete(f"/api/projects/{slug}")
    assert del_resp.status_code == 200
    assert client.get("/api/projects").json()["projects"] == []

    # Rapport de démo et chat aperçu
    eval_resp = client.get("/api/evaluation/demo")
    assert eval_resp.status_code == 200
    assert eval_resp.json()["verdict"] == "amelioration"

    chat_resp = client.post("/api/chat", json={"message": "SMS bancaire urgent", "items": items})
    assert chat_resp.status_code == 200
    assert len(chat_resp.json()["reply"]) > 10

    # Mode mémoire memory.md (F12, F13) via API
    mem_add = client.post(
        "/api/memory",
        json={
            "question": "Que faire face au phishing vocal ?",
            "wrong_answer": "Donner son code.",
            "correction": "Raccrocher immédiatement et rappeler le numéro officiel.",
            "auto_validate": True,
        },
    )
    assert mem_add.status_code == 200
    mem_chat = client.post("/api/chat", json={"message": "phishing vocal ?", "mode": "memory", "items": []})
    assert mem_chat.status_code == 200
    assert mem_chat.json()["used_memory"] is True
    assert "Raccrocher immédiatement" in mem_chat.json()["reply"]


def test_app_settings_persistence_and_export(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GRIOT_CLOSED_API_KEY", "")
    env_file = tmp_path / ".env"
    settings_file = tmp_path / "settings.json"
    app = create_web_app(
        env_path=env_file,
        projects_dir=tmp_path / "projects",
        memory_path=tmp_path / "memory.md",
        settings_path=settings_file,
    )
    client = TestClient(app)

    # Lecture initiale des paramètres
    res = client.get("/api/settings")
    assert res.status_code == 200
    data = res.json()
    assert data["settings"]["theme"] == "light"
    assert "python" in data["system"]["versions"]

    # Enregistrement d'une clé API fermée sans jamais l'exposer
    client.post("/api/connections", json={"closed_api_key": "sk-super-secret-closed-key"})

    # Mise à jour complète des paramètres applicatifs
    upd = client.put(
        "/api/settings",
        json={
            "theme": "dark",
            "density": "compact",
            "poll_interval_seconds": 30,
            "developer_mode_enabled": True,
            "closed_provider": "anthropic",
            "closed_model_name": "claude-3-5-sonnet",
            "training_defaults": {"lora_r": 32, "max_seq_length": 2048},
        },
    )
    assert upd.status_code == 200
    assert upd.json()["settings"]["theme"] == "dark"
    assert upd.json()["settings"]["training_defaults"]["lora_r"] == 32
    assert settings_file.is_file()

    # Export sans fuite de secret
    exported = client.get("/api/settings/export")
    assert exported.status_code == 200
    assert "sk-super-secret-closed-key" not in exported.text
    assert "claude-3-5-sonnet" in exported.text

    # Réinitialisation
    rst = client.post("/api/settings/reset")
    assert rst.status_code == 200
    assert rst.json()["settings"]["theme"] == "light"

    # Changement partiel du thème -> persiste après redémarrage de l'application
    patch_theme = client.put("/api/settings", json={"theme": "dark"})
    assert patch_theme.status_code == 200
    assert patch_theme.json()["settings"]["theme"] == "dark"

    restarted_client = TestClient(
        create_web_app(
            env_path=env_file,
            projects_dir=tmp_path / "projects",
            memory_path=tmp_path / "memory.md",
            settings_path=settings_file,
        )
    )
    assert restarted_client.get("/api/settings").json()["settings"]["theme"] == "dark"


def test_load_latest_eval_samples_prefers_real_kaggle_output(tmp_path: Path):
    import json

    samples_demo, is_demo = _load_latest_eval_samples(tmp_path)
    assert is_demo is True
    assert len(samples_demo) == 3

    out_sub = tmp_path / "outputs"
    out_sub.mkdir()
    (out_sub / "eval_samples.json").write_text(
        json.dumps(
            [
                {
                    "question": "Q réelle",
                    "reference_answer": "Réponse attendue",
                    "before_answer": "Avant",
                    "after_answer": "Réponse attendue",
                }
            ]
        ),
        encoding="utf-8",
    )
    samples_real, is_demo_after = _load_latest_eval_samples(tmp_path)
    assert is_demo_after is False
    assert samples_real[0].question == "Q réelle"
