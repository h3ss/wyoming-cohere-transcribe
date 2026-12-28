"""Bounded, thread-safe detection history and real-time statistics."""

from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass
from statistics import mean, median
from threading import RLock
from typing import Callable, Optional


@dataclass(frozen=True)
class DetectionRecord:
    """One completed detection, with its post-transcription audio filename."""

    id: str
    timestamp: float
    transcript: str
    audio_seconds: float
    inference_seconds: float
    audio_filename: Optional[str] = None
    language: str = "auto"
    model_id: str = ""

    @property
    def rtf(self) -> Optional[float]:
        """Real-time factor: inference seconds divided by audio seconds."""
        if self.audio_seconds <= 0:
            return None
        return self.inference_seconds / self.audio_seconds

    @property
    def throughput(self) -> Optional[float]:
        """Audio seconds processed per inference second."""
        if self.inference_seconds <= 0:
            return None
        return self.audio_seconds / self.inference_seconds

    def as_dict(self) -> dict:
        """Return a JSON-serializable representation for the web UI."""
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "transcript": self.transcript,
            "audio_seconds": self.audio_seconds,
            "inference_seconds": self.inference_seconds,
            "rtf": self.rtf,
            "throughput": self.throughput,
            "audio_url": f"/api/audio/{self.audio_filename}" if self.audio_filename else None,
            "language": self.language,
            "model_id": self.model_id,
        }


class DetectionHistory:
    """Keep the most recent detections and calculate statistics over that window."""

    def __init__(
        self,
        limit: int = 20,
        on_evict: Optional[Callable[[DetectionRecord], None]] = None,
    ) -> None:
        if limit <= 0:
            raise ValueError("history limit must be greater than zero")
        self._limit = limit
        self._records = deque(maxlen=limit)
        self._on_evict = on_evict
        self._lock = RLock()

    @property
    def limit(self) -> int:
        return self._limit

    def add(
        self,
        *,
        transcript: str,
        audio_seconds: float,
        inference_seconds: float,
        audio_filename: Optional[str] = None,
        language: str = "auto",
        model_id: str = "",
        record_id: Optional[str] = None,
    ) -> DetectionRecord:
        """Add a completed detection and evict the oldest record when full."""
        record = DetectionRecord(
            id=record_id or uuid.uuid4().hex,
            timestamp=time.time(),
            transcript=transcript,
            audio_seconds=audio_seconds,
            inference_seconds=inference_seconds,
            audio_filename=audio_filename,
            language=language,
            model_id=model_id,
        )
        evicted = None
        with self._lock:
            if len(self._records) == self._limit:
                evicted = self._records[0]
            self._records.append(record)
        if evicted is not None and self._on_evict is not None:
            self._on_evict(evicted)
        return record

    def snapshot(self) -> dict:
        """Return stats and newest-first records for the dashboard."""
        with self._lock:
            records = list(self._records)
        return {
            "limit": self._limit,
            "stats": self._stats(records),
            "detections": [record.as_dict() for record in reversed(records)],
        }

    @staticmethod
    def _stats(records: list[DetectionRecord]) -> dict:
        if not records:
            return {
                "count": 0,
                "mean_rtf": None,
                "median_rtf": None,
                "mean_throughput": None,
                "fastest_rtf": None,
                "slowest_rtf": None,
                "total_audio_seconds": 0.0,
                "total_inference_seconds": 0.0,
            }
        rtfs = [record.rtf for record in records if record.rtf is not None]
        throughputs = [
            record.throughput for record in records if record.throughput is not None
        ]
        return {
            "count": len(records),
            "mean_rtf": mean(rtfs) if rtfs else None,
            "median_rtf": median(rtfs) if rtfs else None,
            "mean_throughput": mean(throughputs) if throughputs else None,
            "fastest_rtf": min(rtfs) if rtfs else None,
            "slowest_rtf": max(rtfs) if rtfs else None,
            "total_audio_seconds": sum(record.audio_seconds for record in records),
            "total_inference_seconds": sum(
                record.inference_seconds for record in records
            ),
        }
