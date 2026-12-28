"""Cohere Transcribe 2 inference through Hugging Face Transformers."""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from .cache import cached_model_path
from .device import AUTO_DEVICE, resolve_device_backend

_LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
FULL_MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
MODEL_IDS = {"nano": DEFAULT_MODEL_ID, "full": FULL_MODEL_ID}


def resolve_model_id(model: str) -> str:
    """Resolve a model-size alias while preserving custom model IDs and paths."""
    return MODEL_IDS.get(model, model)


class CohereTranscriber:
    """Load a Cohere Transcribe 2 model once and transcribe 16 kHz mono PCM."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        cache_dir: Optional[Union[str, Path]] = None,
        local_files_only: Optional[bool] = None,
        device: str = AUTO_DEVICE,
    ) -> None:
        self.device, resolved_device = resolve_device_backend(device)
        self._device = torch.device(resolved_device)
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

        if local_files_only is None:
            cached_path = cached_model_path(model_id, cache_dir)
            if cached_path is not None:
                model_id = cached_path
                local_files_only = True
                _LOGGER.info("Using cached model at %s", model_id)
            else:
                local_files_only = False
                _LOGGER.info("Downloading model %s", model_id)
        elif local_files_only:
            cached_path = cached_model_path(model_id, cache_dir)
            if cached_path is not None:
                model_id = cached_path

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
        transcript_mode: str = "clean",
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
