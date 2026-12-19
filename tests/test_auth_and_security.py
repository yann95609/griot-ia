"""Tests unitaires et API pour la protection par code d'accès et le déploiement sécurisé."""

from pathlib import Path

from fastapi.testclient import TestClient

from griot_ia.auth import AccessGuard
from griot_ia.web_app import create_web_app


def test_access_guard_token_and_rate_limit():
    guard = AccessGuard(access_code="MonCodeSecret123!", session_secret="cle_session", max_attempts=3)
    assert guard.enabled is True
    assert guard.verify_code("MonCodeSecret123!") is True
    assert guard.verify_code("mauvais") is False

    token = guard.create_session_token()
    assert guard.verify_session_token(token) is True
    assert guard.verify_session_token(token + "tamper") is False

    for _ in range(3):
        guard.record_failure("1.2.3.4")
    limited, retry_after = guard.is_rate_limited("1.2.3.4")
    assert limited is True
    assert retry_after >= 1


def test_protected_web_app_blocks_without_code_and_unlocks_on_login(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GRIOT_DATA_DIR", str(tmp_path / "cloud_data"))
    monkeypatch.setenv("GRIOT_ACCESS_CODE", "EquipeGriot2026")

    app = create_web_app(env_path=tmp_path / ".env")
    client = TestClient(app)

    # Santé publique OK, mais routes sensibles verrouillées
    assert client.get("/api/health").status_code == 200
    assert client.get("/assets/logo.png").status_code == 200

    home_locked = client.get("/")
    assert home_locked.status_code == 200
    assert "Accès protégé" in home_locked.text

    for protected in ("/api/connections", "/api/settings", "/api/memory", "/api/evaluation/demo"):
        resp = client.get(protected)
        assert resp.status_code == 401

    assert client.post("/api/kaggle/launch", json={}).status_code == 401

    # Mauvais code refusé
    bad = client.post("/api/auth/login", json={"code": "wrong"})
    assert bad.status_code == 401

    # Bon code -> pose le cookie HttpOnly et déverrouille tout
    ok = client.post("/api/auth/login", json={"code": "EquipeGriot2026"})
    assert ok.status_code == 200
    assert ok.json()["ok"] is True

    home_unlocked = client.get("/")
    assert home_unlocked.status_code == 200
    assert "Atelier Studio" in home_unlocked.text

    settings_resp = client.get("/api/settings")
    assert settings_resp.status_code == 200
    assert "EquipeGriot2026" not in settings_resp.text

    # Logout reverrouille l'accès
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/settings").status_code == 401
