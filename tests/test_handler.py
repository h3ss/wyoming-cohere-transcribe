from typing import List, Optional, Tuple

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.info import Describe, Info

from wyoming_cohere_transcribe.handler import CohereEventHandler


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls: List[Tuple[bytes, Optional[str]]] = []
        self.modes: List[str] = []

    def transcribe(
        self, audio_bytes: bytes, language: Optional[str], transcript_mode: str = "verbatim"
    ) -> str:
        self.calls.append((audio_bytes, language))
        self.modes.append(transcript_mode)
        return "fake transcript"


class CapturingHandler(CohereEventHandler):
    def __init__(self, *args, **kwargs) -> None:
        self.written = []
        super().__init__(*args, None, None, **kwargs)

    async def write_event(self, event) -> None:
        self.written.append(event)

    @property
    def transcript(self) -> str:
        for event in self.written:
            if Transcript.is_type(event.type):
                return Transcript.from_event(event).text
        raise AssertionError("no transcript was written")


async def test_configured_language_is_used_when_client_omits_transcribe():
    transcriber = FakeTranscriber()
    handler = CapturingHandler(transcriber, default_language="en")
    audio = b"\x00\x00" * 160

    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    await handler.handle_event(
        AudioChunk(audio=audio, rate=16000, width=2, channels=1).event()
    )
    await handler.handle_event(AudioStop().event())

    assert transcriber.calls == [(audio, "en")]
    assert handler.transcript == "fake transcript"


async def test_client_can_request_automatic_language_detection():
    transcriber = FakeTranscriber()
    handler = CapturingHandler(transcriber, default_language="en")
    audio = b"\x00\x00" * 160

    await handler.handle_event(Transcribe(language="auto").event())
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    await handler.handle_event(
        AudioChunk(audio=audio, rate=16000, width=2, channels=1).event()
    )
    await handler.handle_event(AudioStop().event())

    assert transcriber.calls == [(audio, None)]


async def test_describe_returns_service_info():
    handler = CapturingHandler(FakeTranscriber(), info=Info())

    await handler.handle_event(Describe().event())

    assert any(Info.is_type(event.type) for event in handler.written)


async def test_handler_defaults_to_clean_transcripts():
    transcriber = FakeTranscriber()
    handler = CapturingHandler(transcriber)
    audio = b"\x00\x00" * 160

    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    await handler.handle_event(
        AudioChunk(audio=audio, rate=16000, width=2, channels=1).event()
    )
    await handler.handle_event(AudioStop().event())

    assert transcriber.modes == ["clean"]


async def test_clean_transcripts_can_be_disabled():
    transcriber = FakeTranscriber()
    handler = CapturingHandler(transcriber, transcript_mode="verbatim")
    audio = b"\x00\x00" * 160

    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    await handler.handle_event(
        AudioChunk(audio=audio, rate=16000, width=2, channels=1).event()
    )
    await handler.handle_event(AudioStop().event())

    assert transcriber.modes == ["verbatim"]


async def test_completed_detection_is_recorded_after_transcript():
    from wyoming_cohere_transcribe.history import DetectionHistory

    transcriber = FakeTranscriber()
    history = DetectionHistory(20)

    class CheckingStore:
        def save(self, audio_bytes, record_id):
            assert handler.written
            return "recorded.wav"

    handler = CapturingHandler(
        transcriber,
        history=history,
        audio_store=CheckingStore(),
        model_id="test-model",
    )
    audio = b"\x00\x00" * 160
    await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    await handler.handle_event(
        AudioChunk(audio=audio, rate=16000, width=2, channels=1).event()
    )
    await handler.handle_event(AudioStop().event())

    record = history.snapshot()["detections"][0]
    assert handler.transcript == "fake transcript"
    assert record["transcript"] == "fake transcript"
    assert record["audio_url"] == "/api/audio/recorded.wav"
    assert record["model_id"] == "test-model"
    assert record["language"] == "auto"
    assert record["audio_seconds"] == 0.01
