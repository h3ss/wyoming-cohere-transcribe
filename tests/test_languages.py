import pytest

from wyoming_cohere_transcribe.languages import normalize_language


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        ("auto", None),
        ("", None),
        (None, None),
        ("en", "en"),
        ("en-US", "en"),
        ("zh_CN", "zh"),
        ("pt-BR", "pt"),
        ("fr", "fr"),
    ],
)
def test_normalize_language(requested, expected):
    assert normalize_language(requested) == expected


def test_unsupported_language_falls_back_to_auto_detection():
    assert normalize_language("ru") is None
