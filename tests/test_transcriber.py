from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

import wyoming_cohere_transcribe.transcriber as transcriber_module
from wyoming_cohere_transcribe.transcriber import CohereTranscriber


class FakeInputs(dict):
    def to(self, device, dtype=None):
        self.device = device
        self.dtype = dtype
        return self


class FakeProcessor:
    def __init__(self) -> None:
        self.requests = []

    def apply_transcription_request(self, audio, language: Optional[str], transcript_mode: str):
        self.requests.append((audio.copy(), language, transcript_mode))
        return FakeInputs(audio_chunk_index=torch.tensor([0]))

    def decode(self, outputs, skip_special_tokens: bool, audio_chunk_index):
        assert outputs == "generated"
        assert skip_special_tokens is True
        assert audio_chunk_index is not None
        return ["fake transcript"]


class FakeModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, **inputs):
        return "generated"


def test_transcribe_passes_pcm_and_language_to_cohere_model(monkeypatch):
    processor = FakeProcessor()
    model = FakeModel()
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    monkeypatch.setattr(
        AutoModelForSpeechSeq2Seq, "from_pretrained", lambda *args, **kwargs: model
    )
    transcriber = CohereTranscriber(device="cpu")
    assert transcriber.device == "cpu"
    pcm = np.array([0, 32767, -32768], dtype="<i2").tobytes()

    text = transcriber.transcribe(pcm, language=None)

    assert text == "fake transcript"
    audio, language, transcript_mode = processor.requests[0]
    assert language is None
    assert transcript_mode == "clean"
    assert audio.dtype == np.float32
    np.testing.assert_allclose(audio, [0.0, 32767 / 32768, -1.0])


def test_transcriber_uses_complete_cached_snapshot(monkeypatch):
    processor = FakeProcessor()
    model = FakeModel()
    calls = {}

    def fake_processor_from_pretrained(*args, **kwargs):
        calls["processor_args"] = args
        calls["processor_kwargs"] = kwargs
        return processor

    def fake_model_from_pretrained(*args, **kwargs):
        calls["model_args"] = args
        calls["model_kwargs"] = kwargs
        return model

    monkeypatch.setattr(transcriber_module, "cached_model_path", lambda *args: "/cache/model")
    monkeypatch.setattr(
        AutoProcessor, "from_pretrained", fake_processor_from_pretrained
    )
    monkeypatch.setattr(
        AutoModelForSpeechSeq2Seq, "from_pretrained", fake_model_from_pretrained
    )

    CohereTranscriber(device="cpu")

    assert calls["processor_args"][0] == "/cache/model"
    assert calls["model_args"][0] == "/cache/model"
    assert calls["processor_kwargs"]["local_files_only"] is True
    assert calls["model_kwargs"]["local_files_only"] is True
