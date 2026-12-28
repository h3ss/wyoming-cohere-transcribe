"""Small Wyoming client for end-to-end WAV transcription tests."""

import wave
from pathlib import Path
from typing import Optional, Union

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import wav_to_chunks
from wyoming.client import AsyncTcpClient
from wyoming.error import Error


async def transcribe_wav(
    host: str,
    port: int,
    wav_path: Union[str, Path],
    language: Optional[str] = "auto",
    connect_timeout: float = 10.0,
    read_timeout: float = 300.0,
) -> str:
    """Send one WAV file over Wyoming and return its transcript."""
    with wave.open(str(wav_path), "rb") as wav_file:
        async with AsyncTcpClient(
            host,
            port,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
        ) as client:
            if language is not None:
                await client.write_event(Transcribe(language=language).event())

            for event in wav_to_chunks(
                wav_file, samples_per_chunk=1024, start_event=True, stop_event=True
            ):
                await client.write_event(event.event())

            while True:
                event = await client.read_event()
                if event is None:
                    raise RuntimeError("Wyoming server closed the connection")
                if Error.is_type(event.type):
                    error = Error.from_event(event)
                    raise RuntimeError(f"Wyoming error: {error.text}")
                if Transcript.is_type(event.type):
                    return Transcript.from_event(event).text

    raise RuntimeError("Wyoming server returned no transcript")
