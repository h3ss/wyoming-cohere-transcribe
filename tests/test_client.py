import wave

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop

import wyoming_cohere_transcribe.client as client_module


class FakeClient:
    def __init__(self) -> None:
        self.events = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def write_event(self, event) -> None:
        self.events.append(event)

    async def read_event(self):
        return Transcript(text="hello world").event()


async def test_transcribe_wav_streams_audio_and_returns_transcript(tmp_path, monkeypatch):
    wav_path = tmp_path / "speech.wav"
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setframerate(16000)
        wav_file.setsampwidth(2)
        wav_file.setnchannels(1)
        wav_file.writeframes(b"\x00\x00" * 160)

    client = FakeClient()
    monkeypatch.setattr(
        client_module, "AsyncTcpClient", lambda *args, **kwargs: client
    )

    text = await client_module.transcribe_wav(
        "127.0.0.1", 10300, wav_path, language="auto"
    )

    assert text == "hello world"
    assert any(Transcribe.is_type(event.type) for event in client.events)
    assert any(AudioStart.is_type(event.type) for event in client.events)
    assert any(AudioChunk.is_type(event.type) for event in client.events)
    assert any(AudioStop.is_type(event.type) for event in client.events)
