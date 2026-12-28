import json
import urllib.request
from urllib.error import HTTPError

import pytest

from wyoming_cohere_transcribe.audio import WavAudioStore
from wyoming_cohere_transcribe.history import DetectionHistory
from wyoming_cohere_transcribe.webui import WebUI


def test_web_ui_serves_dashboard_state_and_audio(tmp_path):
    store = WavAudioStore(tmp_path)
    history = DetectionHistory(20)
    ui = WebUI(history, store, host="127.0.0.1", port=0, device="cuda")
    ui.start()
    try:
        with urllib.request.urlopen(ui.url) as response:
            assert response.status == 200
            body = response.read()
            assert b"Cohere Transcribe" in body
            assert b'relativeUrl("api/state"' in body
            assert b'id="theme-auto"' in body
            assert b'id="inference-device"' in body
            assert b"--bg: #0b0d10" in body

        history.add(
            record_id="abc123",
            transcript="hello",
            audio_seconds=0.01,
            inference_seconds=0.002,
            audio_filename=store.save(b"\x00\x00" * 160, "abc123"),
        )
        with urllib.request.urlopen(f"{ui.url}/api/state") as response:
            state = json.load(response)
        assert state["detections"][0]["transcript"] == "hello"
        assert state["device"] == "cuda"
        assert state["detections"][0]["audio_url"] == "api/audio/abc123.wav"

        with urllib.request.urlopen(f"{ui.url}/api/audio/abc123.wav") as response:
            assert response.headers.get_content_type() == "audio/wav"
            assert response.read().startswith(b"RIFF")
    finally:
        ui.stop()


def test_web_ui_ha_auth_rejects_non_supervisor_clients(tmp_path):
    ui = WebUI(
        DetectionHistory(20),
        WavAudioStore(tmp_path),
        host="127.0.0.1",
        port=0,
        ha_auth=True,
        supervisor_ip="192.0.2.1",
    )
    ui.start()
    try:
        with pytest.raises(HTTPError) as error:
            urllib.request.urlopen(f"{ui.url}/api/state")
        assert error.value.code == 403
    finally:
        ui.stop()


def test_web_ui_ha_auth_allows_supervisor_client(tmp_path):
    ui = WebUI(
        DetectionHistory(20),
        WavAudioStore(tmp_path),
        host="127.0.0.1",
        port=0,
        ha_auth=True,
        supervisor_ip="127.0.0.1",
    )
    ui.start()
    try:
        with urllib.request.urlopen(f"{ui.url}/api/state") as response:
            assert response.status == 200
    finally:
        ui.stop()


def test_web_ui_accepts_forwarded_ingress_prefix(tmp_path):
    ui = WebUI(
        DetectionHistory(20),
        WavAudioStore(tmp_path),
        host="127.0.0.1",
        port=0,
    )
    ui.start()
    try:
        request = urllib.request.Request(
            f"{ui.url}/api/hassio_ingress/test/api/state",
            headers={"X-Forwarded-Prefix": "/api/hassio_ingress/test"},
        )
        with urllib.request.urlopen(request) as response:
            assert response.status == 200
    finally:
        ui.stop()
