"""Tests unitaires pour la gestion sécurisée de la configuration."""

from pathlib import Path

from griot_ia.config import AppConfig, mask_secret, sanitize_text


def test_mask_secret_never_exposes_full_value():
    assert mask_secret(None) == "<non défini>"
    assert mask_secret("abc") == "***"
    masked = mask_secret("my-super-secret-token-1234")
    assert "super-secret" not in masked
    assert masked == "my***34"


def test_sanitize_text_redacts_known_secrets():
    raw = "Erreur auth avec clé sk_secret_987654 et hf_token_abcdef"
    cleaned = sanitize_text(raw, ["sk_secret_987654", "hf_token_abcdef", None])
    assert "sk_secret_987654" not in cleaned
    assert "hf_token_abcdef" not in cleaned
    assert "***" in cleaned


def test_config_ignores_placeholders():
    cfg = AppConfig.from_env(
        environ={
            "KAGGLE_USERNAME": "votre_nom_utilisateur_kaggle",
            "KAGGLE_KEY": "votre_cle_api_kaggle",
            "HF_TOKEN": "",
            "GRIOT_HF_REPO": "alice/griot-runs",
        }
    )
    assert not cfg.has_kaggle_credentials
    assert not cfg.has_hf_credentials
    report = cfg.status_report()
    assert report["KAGGLE_USERNAME"] == "<non défini>"
    assert report["KAGGLE_KEY"] == "<non définie>"


def test_config_accepts_kaggle_api_token():
    cfg = AppConfig.from_env(
        environ={
            "KAGGLE_USERNAME": "dev_griot",
            "KAGGLE_API_TOKEN": "tok_kaggle_new_1234",
        }
    )
    assert cfg.has_kaggle_credentials
    report = cfg.status_report()
    assert report["KAGGLE_API_TOKEN"] == "configuré"
    assert "tok_kaggle_new_1234" not in str(report)


def test_config_normalizes_kaggle_profile_url():
    cfg = AppConfig.from_env(
        environ={
            "KAGGLE_USERNAME": "https://www.kaggle.com/adams331/",
            "KAGGLE_API_TOKEN": "tok_kaggle_new_1234",
        }
    )
    assert cfg.kaggle_username == "adams331"


def test_config_reads_env_file_and_hides_secrets_in_report(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "KAGGLE_USERNAME=dev_griot\n"
        "KAGGLE_KEY=secret_kaggle_key_value\n"
        "HF_TOKEN=secret_hf_token_value\n"
        "GRIOT_HF_REPO=dev_griot/griot-runs\n",
        encoding="utf-8",
    )
    cfg = AppConfig.from_env(environ=None, env_path=env_file)
    # Si le shell n'avait pas déjà ces variables, elles viennent du .env
    assert cfg.kaggle_username is not None
    report_text = str(cfg.status_report())
    assert "secret_kaggle_key_value" not in report_text
    assert "secret_hf_token_value" not in report_text
