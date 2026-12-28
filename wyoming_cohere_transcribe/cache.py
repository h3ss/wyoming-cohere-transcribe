"""Hugging Face model cache helpers."""

from pathlib import Path
from typing import Optional, Union

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

# These are the files needed by AutoProcessor and Cohere Transcribe 2 Nano.
# Keeping the list explicit avoids downloading the model's test audio and assets.
CACHE_PATTERNS = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "processor_config.json",
    "preprocessor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def cached_model_path(
    model_id: str, cache_dir: Optional[Union[str, Path]] = None
) -> Optional[str]:
    """Return a complete local snapshot, or None when a download is needed.

    ``snapshot_download(local_files_only=True)`` performs no network requests.
    It also verifies that all files needed by the processor and model are present,
    rather than treating a partially populated cache as complete.
    """
    if Path(model_id).is_dir():
        return model_id

    try:
        return snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            local_files_only=True,
            allow_patterns=list(CACHE_PATTERNS),
        )
    except (LocalEntryNotFoundError, OSError):
        return None
