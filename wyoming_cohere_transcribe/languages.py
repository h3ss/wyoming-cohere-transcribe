"""Language selection for Cohere Transcribe 2 Nano."""

from typing import Optional

AUTO_LANGUAGE = "auto"
SUPPORTED_LANGUAGES = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)


def normalize_language(requested: Optional[str]) -> Optional[str]:
    """Return a model language code, or None when automatic detection is requested.

    Home Assistant often sends region-qualified tags such as ``en-US``. The
    model only accepts its base ISO-639-1 codes. Unknown languages also fall
    back to automatic detection rather than failing the whole request.
    """
    if requested is None:
        return None

    normalized = requested.strip().lower().replace("_", "-")
    if not normalized or normalized == AUTO_LANGUAGE:
        return None

    base = normalized.split("-", 1)[0]
    return base if base in SUPPORTED_LANGUAGES else None
