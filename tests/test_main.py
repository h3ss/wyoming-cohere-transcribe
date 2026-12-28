import wyoming_cohere_transcribe.__main__ as main_module
from wyoming_cohere_transcribe.__main__ import build_info, get_parser
from wyoming_cohere_transcribe.languages import SUPPORTED_LANGUAGES
from wyoming_cohere_transcribe.transcriber import DEFAULT_MODEL_ID


FULL_MODEL_ID = "CohereLabs/cohere-transcribe-2.0"


def test_full_model_alias_resolves_to_full_model():
    assert main_module.resolve_model_id("full") == FULL_MODEL_ID


def test_model_alias_preserves_custom_model_id():
    assert main_module.resolve_model_id("example/custom-model") == "example/custom-model"


def test_parser_defaults_to_local_auto_language_tcp_service():
    args = get_parser().parse_args([])

    assert args.uri == "tcp://0.0.0.0:10300"
    assert args.model == "nano"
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


def test_service_info_advertises_full_model_when_selected():
    info = build_info(FULL_MODEL_ID)

    model = info.asr[0].models[0]
    assert model.name == FULL_MODEL_ID
    assert model.version == "2.0"
    assert "2B parameters" in model.description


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


async def test_main_loads_full_model_when_requested(monkeypatch):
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
            return FakeServer()

    monkeypatch.setattr(main_module, "CohereTranscriber", fake_transcriber)
    monkeypatch.setattr(main_module, "AsyncServer", FakeServerFactory)

    await main_module.main(["--model", "full"])

    assert created["model_id"] == FULL_MODEL_ID
    info = started["handler"].keywords["info"]
    assert info.asr[0].models[0].name == FULL_MODEL_ID
