"""Cohere Transcribe 2 Nano inference through Hugging Face Transformers."""

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

DEFAULT_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"


class CohereTranscriber:
    """Load Cohere Transcribe 2 Nano once and transcribe 16 kHz mono PCM."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        cache_dir: Optional[Union[str, Path]] = None,
        local_files_only: bool = False,
        device: str = "cpu",
    ) -> None:
        self._device = torch.device(device)
        if self._device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is not available")
            torch_dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        else:
            torch_dtype = torch.float32

        self.processor = AutoProcessor.from_pretrained(
            model_id, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            dtype=torch_dtype,
        )
        self.model.to(self._device)
        self.model.eval()

    def transcribe(
        self,
        audio_bytes: bytes,
        language: Optional[str],
        transcript_mode: str = "verbatim",
    ) -> str:
        """Transcribe little-endian, 16-bit, 16 kHz mono PCM audio."""
        audio = np.frombuffer(audio_bytes, dtype="<i2").astype(np.float32) / 32768.0
        inputs = self.processor.apply_transcription_request(
            audio, language=language, transcript_mode=transcript_mode
        )
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)

        with torch.inference_mode():
            outputs = self.model.generate(**inputs)

        return self.processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )[0]
