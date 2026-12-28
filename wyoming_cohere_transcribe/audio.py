"""Post-detection WAV storage for the optional web dashboard."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Optional


class WavAudioStore:
    """Store converted Wyoming PCM as open WAV files after transcription."""

    rate = 16000
    width = 2
    channels = 1

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, filename: str) -> Path:
        if not filename or Path(filename).name != filename:
            raise ValueError("audio filename must be a simple filename")
        return self.directory / filename

    def save(self, audio_bytes: bytes, record_id: str) -> str:
        """Write a WAV atomically and return its filename."""
        if Path(record_id).name != record_id:
            raise ValueError("record ID must be a simple filename component")
        filename = f"{record_id}.wav"
        path = self._path(filename)
        temporary = path.with_name(f"{path.name}.tmp")
        try:
            with wave.open(str(temporary), "wb") as output:
                output.setnchannels(self.channels)
                output.setsampwidth(self.width)
                output.setframerate(self.rate)
                output.writeframes(audio_bytes)
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return filename

    def read(self, filename: str) -> bytes:
        return self._path(filename).read_bytes()

    def delete(self, filename: Optional[str]) -> None:
        if not filename:
            return
        try:
            self._path(filename).unlink()
        except (FileNotFoundError, ValueError):
            pass
