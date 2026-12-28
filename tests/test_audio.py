import wave

import pytest

from wyoming_cohere_transcribe.audio import WavAudioStore


def test_wav_store_round_trip_and_delete(tmp_path):
    store = WavAudioStore(tmp_path)
    pcm = b"\x01\x00" * 160

    filename = store.save(pcm, "abc123")

    assert filename == "abc123.wav"
    with wave.open(str(tmp_path / filename), "rb") as audio:
        assert audio.getframerate() == 16000
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.readframes(160) == pcm
    assert store.read(filename) == (tmp_path / filename).read_bytes()
    store.delete(filename)
    assert not (tmp_path / filename).exists()


def test_wav_store_rejects_path_traversal(tmp_path):
    store = WavAudioStore(tmp_path)

    with pytest.raises(ValueError):
        store.read("../outside.wav")
