"""Tests unitaires pour la préparation du notebook Kaggle (sans appel réseau)."""

import json
from pathlib import Path

import pytest

from griot_ia.config import AppConfig
from griot_ia.kaggle_runner import (
    KaggleRunnerError,
    KernelSpec,
    _format_status,
    prepare_staging_dir,
    push_notebook,
    wait_for_completion,
)


def test_kernel_spec_metadata_enables_gpu_internet_and_privacy():
    spec = KernelSpec(username="alice", slug="griot-poc", dataset_sources=("alice/griot-data",))
    meta = spec.to_metadata_dict()
    assert meta["id"] == "alice/griot-poc"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["kernel_type"] == "notebook"
    assert meta["dataset_sources"] == ["alice/griot-data"]


def test_prepare_staging_dir_copies_notebook_and_writes_metadata(tmp_path: Path):
    nb = tmp_path / "poc_unsloth_train.ipynb"
    nb.write_text('{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}', encoding="utf-8")
    staging = tmp_path / "staging"
    spec = KernelSpec(username="alice", code_file=nb.name)

    prepare_staging_dir(nb, staging, spec)

    assert (staging / nb.name).is_file()
    meta = json.loads((staging / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "alice/griot-ia-poc-unsloth"


def test_push_notebook_fails_cleanly_without_credentials(tmp_path: Path):
    cfg = AppConfig(
        kaggle_username=None,
        kaggle_key=None,
        kaggle_api_token=None,
        hf_token=None,
        hf_repo=None,
    )
    nb = tmp_path / "poc.ipynb"
    nb.write_text("{}", encoding="utf-8")

    with pytest.raises(KaggleRunnerError, match="Identifiants Kaggle manquants"):
        push_notebook(cfg, nb, tmp_path / "staging")


def test_format_status_handles_enum_and_failure_message():
    class FakeEnum:
        name = "ERROR"

    class FakeResp:
        status = FakeEnum()
        failure_message = "GPU quota exceeded"

    status, failure = _format_status(FakeResp())
    assert status == "ERROR"
    assert failure == "GPU quota exceeded"


def test_wait_for_completion_tolerates_transient_network_errors(monkeypatch):
    cfg = AppConfig(
        kaggle_username="alice",
        kaggle_key=None,
        kaggle_api_token="tok_1234",
        hf_token=None,
        hf_repo=None,
    )
    calls = {"n": 0}

    def fake_build_api(_config):
        return object()

    def fake_get_status(_config, _ref, api=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise KaggleRunnerError("RemoteDisconnected")
        return "COMPLETE"

    monkeypatch.setattr("griot_ia.kaggle_runner._build_authenticated_api", fake_build_api)
    monkeypatch.setattr("griot_ia.kaggle_runner.get_kernel_status", fake_get_status)
    monkeypatch.setattr("griot_ia.kaggle_runner.time.sleep", lambda _s: None)

    final_status = wait_for_completion(cfg, "alice/griot-ia-poc-unsloth", poll_seconds=1)
    assert final_status == "COMPLETE"
    assert calls["n"] == 2


def test_push_notebook_raises_when_kaggle_returns_result_error(tmp_path: Path, monkeypatch):
    cfg = AppConfig(
        kaggle_username="alice",
        kaggle_key=None,
        kaggle_api_token="tok_1234",
        hf_token=None,
        hf_repo=None,
    )
    nb = tmp_path / "poc.ipynb"
    nb.write_text('{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}', encoding="utf-8")

    class FakePushResult:
        error = "Phone verification required to enable GPU"
        url = None
        versionNumber = None

    class FakeApi:
        def kernels_push(self, _folder):
            return FakePushResult()

    monkeypatch.setattr("griot_ia.kaggle_runner._build_authenticated_api", lambda _c: FakeApi())

    with pytest.raises(KaggleRunnerError, match="Vérification par téléphone requise"):
        push_notebook(cfg, nb, tmp_path / "staging")


def test_push_notebook_translates_new_account_cooldown(tmp_path: Path, monkeypatch):
    cfg = AppConfig(
        kaggle_username="alice",
        kaggle_key=None,
        kaggle_api_token="tok_1234",
        hf_token=None,
        hf_repo=None,
    )
    nb = tmp_path / "poc.ipynb"
    nb.write_text('{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}', encoding="utf-8")

    class FakePushResult:
        error = "Your account is too new to run notebooks. Please try again later."
        url = None
        versionNumber = None

    class FakeApi:
        def kernels_push(self, _folder):
            return FakePushResult()

    monkeypatch.setattr("griot_ia.kaggle_runner._build_authenticated_api", lambda _c: FakeApi())

    with pytest.raises(KaggleRunnerError, match="compte Kaggle est trop récent"):
        push_notebook(cfg, nb, tmp_path / "staging")
