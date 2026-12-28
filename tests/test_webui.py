import json
import urllib.request

from wyoming_cohere_transcribe.audio import WavAudioStore
from wyoming_cohere_transcribe.history import DetectionHistory
from wyoming_cohere_transcribe.webui import WebUI


def test_web_ui_serves_dashboard_state_and_audio(tmp_path):
    store = WavAudioStore(tmp_path)
    history = DetectionHistory(20)
    ui = WebUI(history, store, host="127.0.0.1", port=0)
    ui.start()
    try:
        with urllib.request.urlopen(ui.url) as response:
            assert response.status == 200
            assert b"Cohere Transcribe" in response.read()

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
        assert state["detections"][0]["audio_url"] == "/api/audio/abc123.wav"

        with urllib.request.urlopen(f"{ui.url}/api/audio/abc123.wav") as response:
            assert response.headers.get_content_type() == "audio/wav"
            assert response.read().startswith(b"RIFF")
    finally:
        ui.stop()
