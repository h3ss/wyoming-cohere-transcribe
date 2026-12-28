import pytest

from wyoming_cohere_transcribe.history import DetectionHistory


def test_history_limits_stats_and_returns_newest_first():
    history = DetectionHistory(2)
    history.add(transcript="old", audio_seconds=1, inference_seconds=1)
    history.add(transcript="new", audio_seconds=2, inference_seconds=1)

    snapshot = history.snapshot()

    assert snapshot["limit"] == 2
    assert snapshot["stats"]["count"] == 2
    assert snapshot["stats"]["median_rtf"] == pytest.approx(0.75)
    assert [record["transcript"] for record in snapshot["detections"]] == ["new", "old"]


def test_history_evicts_oldest_record_and_calls_callback():
    evicted = []
    history = DetectionHistory(1, on_evict=evicted.append)
    history.add(transcript="first", audio_seconds=1, inference_seconds=1)
    history.add(transcript="second", audio_seconds=1, inference_seconds=1)

    assert [record["transcript"] for record in history.snapshot()["detections"]] == ["second"]
    assert [record.transcript for record in evicted] == ["first"]


def test_history_rejects_non_positive_limit():
    with pytest.raises(ValueError):
        DetectionHistory(0)
