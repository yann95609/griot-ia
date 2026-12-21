"""Tests unitaires et API pour la gestion de projet (F1) et l'interface web FastAPI."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from griot_ia.project import create_project, save_env_credentials, slugify_project
from griot_ia.web_app import _load_project_eval_samples, create_web_app


def test_slugify_and_create_project(tmp_path: Path):
    assert slugify_project("  Mon Projet Procédures! ") == "mon-projet-proc-dures"
    cfg, project_dir = create_project(
        projects_root=tmp_path,
        name="Guides SAV",
        domain="Réponses aux demandes de garantie et retours",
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
    monkeypatch.setenv("GRIOT_CLOSED_API_KEY", "")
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

    # Page d'accueil et logo (sans données de démo pré-remplies)
    home = client.get("/")
    assert home.status_code == 200
    assert "Griot IA" in home.text
    assert "mobile-tabbar" in home.text
    assert "btn-quick-demo" not in home.text
    assert "btn-demo-prepare" not in home.text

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

    # Refus sans acceptation de confidentialité ou sans fichier réel
    denied = client.post(
        "/api/projects/prepare",
        data={
            "project_name": "Support Client",
            "domain": "Procédures SAV",
            "duration_preset": "Essai rapide (15 min)",
            "accepted_privacy": "false",
        },
    )
    assert denied.status_code == 400

    no_files = client.post(
        "/api/projects/prepare",
        data={
            "project_name": "Support Client",
            "domain": "Procédures SAV",
            "duration_preset": "Essai rapide (15 min)",
            "accepted_privacy": "true",
        },
    )
    assert no_files.status_code == 400

    # Chargement avec de vrais documents envoyés par l'utilisateur (même sur un court fichier multi-lignes)
    doc_1 = (
        "Délai de retour produit : le client dispose de 30 jours après réception pour retourner un article neuf.\n"
        "Garantie constructeur : tous les appareils électroniques sont couverts pendant 24 mois contre les pannes matérielles.\n"
    ).encode("utf-8")
    doc_2 = (
        "Livraison express : toute commande validée avant 14 heures est expédiée le jour même par transporteur suivi.\n"
        "Facturation entreprise : les factures acquittées au format PDF sont disponibles dès l'expédition du colis.\n"
    ).encode("utf-8")

    prep = client.post(
        "/api/projects/prepare",
        data={
            "project_name": "Support Client",
            "domain": "Procédures de service après-vente",
            "duration_preset": "Essai rapide (15 min)",
            "duration_minutes": "20",
            "seed": "123",
            "model_name": "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
            "lora_r": "32",
            "accepted_privacy": "true",
        },
        files=[
            ("files", ("retours.txt", doc_1, "text/plain")),
            ("files", ("livraison.md", doc_2, "text/markdown")),
        ],
    )
    assert prep.status_code == 200
    prep_data = prep.json()
    assert prep_data["ok"] is True
    assert prep_data["project"]["duration_minutes"] == 20
    assert prep_data["project"]["seed"] == 123
    assert prep_data["project"]["settings"]["lora_r"] == 32
    assert prep_data["estimate"]["estimated_steps"] >= 5
    assert prep_data["stats"]["documents_count"] == 2
    items = prep_data["items"]
    assert len(items) >= 4

    # Lancement Kaggle refusé tant que train/test n'est pas préparé
    not_split = client.post("/api/kaggle/launch", json={"project_dir": prep_data["project_dir"]})
    assert not_split.status_code == 400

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

    # Vérifie le listing et la reprise multi-projets
    list_resp = client.get("/api/projects")
    assert list_resp.status_code == 200
    projects = list_resp.json()["projects"]
    assert len(projects) == 1
    slug = projects[0]["slug"]
    assert projects[0]["sources_count"] == 2

    detail_resp = client.get(f"/api/projects/{slug}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["train_count"] == split_data["train_count"]

    # Aucune fausse donnée d'évaluation avant entraînement/évaluation réelle
    empty_eval = client.get(f"/api/projects/{slug}/evaluation")
    assert empty_eval.status_code == 200
    assert empty_eval.json()["has_report"] is False
    assert client.get(f"/api/projects/{slug}/evaluation/markdown").status_code == 404

    # Sauvegarde auto des Q/R éditées
    items[0]["question"] = "Quel est le délai de retour produit ?"
    save_qa_resp = client.post(f"/api/projects/{slug}/qa", json=items)
    assert save_qa_resp.status_code == 200
    reloaded = client.get(f"/api/projects/{slug}").json()["items"]
    assert reloaded[0]["question"] == "Quel est le délai de retour produit ?"

    # Chat local sans clé API
    chat_resp = client.post("/api/chat", json={"message": "délai retour produit ?", "items": items})
    assert chat_resp.status_code == 200
    assert "30 jours" in chat_resp.json()["reply"]

    # Mode mémoire memory.md (F12, F13) via API
    mem_add = client.post(
        "/api/memory",
        json={
            "question": "Quel transporteur pour l'international ?",
            "wrong_answer": "La poste standard.",
            "correction": "Utiliser uniquement le transporteur express suivi international.",
            "auto_validate": True,
        },
    )
    assert mem_add.status_code == 200
    mem_chat = client.post(
        "/api/chat",
        json={"message": "transporteur international ?", "mode": "memory", "items": []},
    )
    assert mem_chat.status_code == 200
    assert mem_chat.json()["used_memory"] is True
    assert "transporteur express suivi" in mem_chat.json()["reply"]

    # Chat et évaluation réelle avec une clé API modèle (appel LLM mocké)
    client.post("/api/connections", json={"closed_api_key": "sk-live-mock"})
    captured_calls: list[str] = []

    def _fake_llm(provider, model_name, api_key, system_prompt, user_message, base_url="", timeout_seconds=35.0):
        captured_calls.append(system_prompt)
        if "sans connaître le contexte interne" in system_prompt:
            return "Je ne connais pas votre règlement interne."
        return "Le client dispose de 30 jours après réception pour retourner un article neuf."

    monkeypatch.setattr("griot_ia.web_app.generate_chat_reply", _fake_llm)

    test_llm = client.post("/api/connections/test-llm", json={"provider": "openai", "model_name": "gpt-4o-mini"})
    assert test_llm.status_code == 200
    assert test_llm.json()["ok"] is True

    llm_chat = client.post(
        "/api/chat",
        json={
            "message": "Quel est le délai de retour ?",
            "items": items,
            "project_dir": prep_data["project_dir"],
        },
    )
    assert llm_chat.status_code == 200
    assert llm_chat.json()["mode"] == "llm"
    assert "30 jours" in llm_chat.json()["reply"]

    api_eval = client.post(f"/api/projects/{slug}/evaluate", json={})
    assert api_eval.status_code == 200
    eval_body = api_eval.json()
    assert eval_body["has_report"] is True
    assert eval_body["source"] == "api"
    assert len(eval_body["examples"]) == split_data["test_count"]

    eval_md = client.get(f"/api/projects/{slug}/evaluation/markdown")
    assert eval_md.status_code == 200
    assert "Rapport d'évaluation" in eval_md.text

    # Suppression d'un projet
    del_resp = client.delete(f"/api/projects/{slug}")
    assert del_resp.status_code == 200
    assert client.get("/api/projects").json()["projects"] == []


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

    res = client.get("/api/settings")
    assert res.status_code == 200
    data = res.json()
    assert data["settings"]["theme"] == "light"
    assert "python" in data["system"]["versions"]

    client.post("/api/connections", json={"closed_api_key": "sk-super-secret-closed-key"})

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

    exported = client.get("/api/settings/export")
    assert exported.status_code == 200
    assert "sk-super-secret-closed-key" not in exported.text
    assert "claude-3-5-sonnet" in exported.text

    rst = client.post("/api/settings/reset")
    assert rst.status_code == 200
    assert rst.json()["settings"]["theme"] == "light"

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


def test_load_project_eval_samples_returns_empty_until_real_output(tmp_path: Path):
    samples_empty, meta_empty = _load_project_eval_samples(tmp_path)
    assert samples_empty == []
    assert meta_empty == {}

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
    samples_real, _ = _load_project_eval_samples(tmp_path)
    assert len(samples_real) == 1
    assert samples_real[0].question == "Q réelle"
