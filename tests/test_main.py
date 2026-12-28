import wyoming_cohere_transcribe.__main__ as main_module
from wyoming_cohere_transcribe.__main__ import build_info, get_parser
from wyoming_cohere_transcribe.languages import SUPPORTED_LANGUAGES
from wyoming_cohere_transcribe.transcriber import DEFAULT_MODEL_ID


def test_parser_defaults_to_local_auto_language_tcp_service():
    args = get_parser().parse_args([])

    assert args.uri == "tcp://0.0.0.0:10300"
    assert args.language == "auto"
    assert args.device == "auto"
    assert args.local_files_only is None
    assert args.clean_transcript is True


def test_parser_can_disable_clean_transcripts():
    args = get_parser().parse_args(["--no-clean-transcript"])

    assert args.clean_transcript is False


def test_service_info_advertises_cohere_model_and_languages():
    info = build_info()

    assert len(info.asr) == 1
    program = info.asr[0]
    assert program.name == "cohere-transcribe"
    assert len(program.models) == 1
    model = program.models[0]
    assert model.name == DEFAULT_MODEL_ID
    assert set(model.languages) == SUPPORTED_LANGUAGES
    assert model.attribution.name == "Cohere"


async def test_main_loads_model_and_starts_wyoming_server(monkeypatch):
    created = {}
    started = {}

    def fake_transcriber(**kwargs):
        created.update(kwargs)
        return object()

    class FakeServer:
        async def run(self, handler):
            started["handler"] = handler

    class FakeServerFactory:
        @staticmethod
        def from_uri(uri):
            started["uri"] = uri
            return FakeServer()

    monkeypatch.setattr(main_module, "CohereTranscriber", fake_transcriber)
    monkeypatch.setattr(main_module, "AsyncServer", FakeServerFactory)

    await main_module.main([])

    assert created["model_id"] == DEFAULT_MODEL_ID
    assert created["device"] == "auto"
    assert created["local_files_only"] is None
    assert started["uri"] == "tcp://0.0.0.0:10300"
    assert started["handler"].keywords["default_language"] == "auto"
    assert started["handler"].keywords["transcript_mode"] == "clean"
