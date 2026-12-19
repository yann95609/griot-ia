"""Tests unitaires pour l'estimation des étapes et le suivi privé Hugging Face (F5, F7, F8)."""

from pathlib import Path

import pytest

from griot_ia.config import AppConfig
from griot_ia.hf_tracker import (
    HFTrackerError,
    TrainingProgress,
    ensure_private_repo,
    estimate_steps_for_duration,
    fetch_progress,
    list_checkpoints,
    publish_progress,
)


def test_estimate_steps_respects_budget_and_limits():
    est = estimate_steps_for_duration(duration_minutes=45, seconds_per_step=4.5)
    assert est.duration_minutes == 45
    assert est.estimated_steps > 100
    assert 5 <= est.recommended_checkpoint_every <= 25

    with pytest.raises(ValueError):
        estimate_steps_for_duration(duration_minutes=0)


def test_hf_tracker_publish_fetch_and_checkpoints(tmp_path: Path):
    cfg = AppConfig(
        kaggle_username="alice",
        kaggle_key=None,
        kaggle_api_token="tok",
        hf_token="hf_secret",
        hf_repo="alice/griot-private-runs",
    )
    stored: dict[str, bytes] = {}

    class FakeHfApi:
        def create_repo(self, repo_id, repo_type, private, exist_ok):
            assert private is True
            assert exist_ok is True

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
            stored[path_in_repo] = Path(path_or_fileobj).read_bytes()

        def hf_hub_download(self, repo_id, filename, repo_type, token):
            out = tmp_path / "downloaded.json"
            out.write_bytes(stored[filename])
            return str(out)

        def list_repo_files(self, repo_id, repo_type):
            return [
                "runs/run-1/progress.json",
                "runs/run-1/checkpoints/step-10/adapter_model.safetensors",
                "runs/run-1/checkpoints/step-20/adapter_model.safetensors",
            ]

    api = FakeHfApi()
    assert ensure_private_repo(cfg, api=api) == "alice/griot-private-runs"

    progress = TrainingProgress(
        run_id="run-1",
        step=20,
        estimated_total_steps=60,
        loss=0.84,
        elapsed_seconds=90,
        remaining_seconds=180,
        checkpoint_name="step-20",
        status="en_cours",
    )
    remote = publish_progress(cfg, progress, api=api)
    assert remote == "runs/run-1/progress.json"

    loaded = fetch_progress(cfg, "run-1", api=api)
    assert loaded is not None
    assert loaded.step == 20
    assert loaded.loss == 0.84

    ckpts = list_checkpoints(cfg, "run-1", api=api)
    assert ckpts == ["step-10", "step-20"]


def test_hf_tracker_requires_credentials():
    cfg = AppConfig(kaggle_username=None, kaggle_key=None, kaggle_api_token=None, hf_token=None, hf_repo=None)
    with pytest.raises(HFTrackerError, match="Hugging Face manquants"):
        ensure_private_repo(cfg)
