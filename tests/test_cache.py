from huggingface_hub.errors import LocalEntryNotFoundError

import wyoming_cohere_transcribe.cache as cache_module
from wyoming_cohere_transcribe.cache import cached_model_path


def test_cached_model_path_returns_complete_snapshot(monkeypatch):
    calls = {}

    def fake_snapshot_download(**kwargs):
        calls.update(kwargs)
        return "/cache/model-snapshot"

    monkeypatch.setattr(cache_module, "snapshot_download", fake_snapshot_download)

    assert cached_model_path("org/model", "/cache") == "/cache/model-snapshot"
    assert calls["local_files_only"] is True
    assert calls["cache_dir"] == "/cache"
    assert "model.safetensors" in calls["allow_patterns"]


def test_cached_model_path_returns_none_for_incomplete_cache(monkeypatch):
    def fake_snapshot_download(**kwargs):
        raise LocalEntryNotFoundError("incomplete")

    monkeypatch.setattr(cache_module, "snapshot_download", fake_snapshot_download)

    assert cached_model_path("org/model") is None


def test_local_model_directory_is_used_directly(tmp_path):
    assert cached_model_path(str(tmp_path)) == str(tmp_path)
