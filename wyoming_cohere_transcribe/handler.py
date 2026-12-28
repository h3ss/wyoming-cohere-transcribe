"""Wyoming event handling for offline Cohere transcription."""

import asyncio
import logging
from typing import Optional

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler

from .languages import AUTO_LANGUAGE, normalize_language

_LOGGER = logging.getLogger(__name__)


class CohereEventHandler(AsyncEventHandler):
    """Buffer each Wyoming audio stream and transcribe it after ``AudioStop``."""

    def __init__(
        self,
        transcriber,
        *args,
        default_language: Optional[str] = AUTO_LANGUAGE,
        info: Optional[Info] = None,
        transcript_mode: str = "clean",
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._transcriber = transcriber
        self._default_language = default_language
        self._transcript_mode = transcript_mode
        self._info_event = (info or Info()).event()
        self._audio_converter = AudioChunkConverter(rate=16000, width=2, channels=1)
        self._requested_language: Optional[str] = None
        self._has_language_request = False
        self._reset_request()

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self._info_event)
            return True

        if Transcribe.is_type(event.type):
            transcribe = Transcribe.from_event(event)
            self._requested_language = transcribe.language
            self._has_language_request = True
            _LOGGER.debug("Requested language: %s", transcribe.language)
            return True

        if AudioStart.is_type(event.type):
            self._reset_request()
            return True

        if AudioChunk.is_type(event.type):
            chunk = self._audio_converter.convert(AudioChunk.from_event(event))
            self._audio.extend(chunk.audio)
            self._got_audio = True
            return True

        if AudioStop.is_type(event.type):
            await self._finish_utterance()
            self._reset_request()
            self._requested_language = None
            self._has_language_request = False
            return False

        return True

    async def _finish_utterance(self) -> None:
        if not self._got_audio:
            await self.write_event(Transcript(text="").event())
            return

        requested_language = (
            self._requested_language
            if self._has_language_request
            else self._default_language
        )
        language = normalize_language(requested_language)
        text = await asyncio.to_thread(
            self._transcriber.transcribe,
            bytes(self._audio),
            language,
            self._transcript_mode,
        )
        _LOGGER.info("Transcript: %s", text)
        await self.write_event(Transcript(text=text).event())

    def _reset_request(self) -> None:
        self._audio = bytearray()
        self._got_audio = False
