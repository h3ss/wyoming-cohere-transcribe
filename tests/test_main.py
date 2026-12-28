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


def test_web_ui_defaults_are_disabled_with_twenty_item_history():
    args = get_parser().parse_args([])

    assert args.web_ui is False
    assert args.web_ui_port == 8080
    assert args.history_limit == 20
    assert args.ha_auth is False


def test_web_ui_environment_and_cli_overrides(monkeypatch):
    monkeypatch.setenv("WYOMING_WEB_UI", "true")
    monkeypatch.setenv("WYOMING_WEB_UI_PORT", "9001")
    monkeypatch.setenv("WYOMING_HISTORY_LIMIT", "7")
    monkeypatch.setenv("WYOMING_AUDIO_DIR", "/env/audio")
    monkeypatch.setenv("WYOMING_HA_AUTH", "true")
    monkeypatch.setenv("WYOMING_DB_PATH", "/env/history.db")

    enabled = get_parser().parse_args([])
    overridden = get_parser().parse_args(
        [
            "--no-web-ui",
            "--web-ui-port",
            "9002",
            "--history-limit",
            "3",
            "--audio-dir",
            "/cli/audio",
            "--no-ha-auth",
            "--db-path",
            "/cli/history.db",
        ]
    )

    assert enabled.web_ui is True
    assert enabled.web_ui_port == 9001
    assert enabled.history_limit == 7
    assert enabled.audio_dir == "/env/audio"
    assert enabled.ha_auth is True
    assert enabled.db_path == "/env/history.db"
    assert overridden.web_ui is False
    assert overridden.web_ui_port == 9002
    assert overridden.history_limit == 3
    assert overridden.audio_dir == "/cli/audio"
    assert overridden.ha_auth is False
    assert overridden.db_path == "/cli/history.db"


async def test_main_enables_web_ui_when_requested(monkeypatch, tmp_path):
    started = {}

    def fake_transcriber(**kwargs):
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

    await main_module.main(
        [
            "--web-ui",
            "--web-ui-host",
            "127.0.0.1",
            "--web-ui-port",
            "0",
            "--audio-dir",
            str(tmp_path),
            "--db-path",
            str(tmp_path / "history.db"),
        ]
    )

    handler = started["handler"]
    assert handler.keywords["history"].limit == 20
    assert handler.keywords["history"].db_path == tmp_path / "history.db"
    assert handler.keywords["audio_store"] is not None
    assert handler.keywords["model_id"] == DEFAULT_MODEL_ID


async def test_main_passes_inference_device_to_web_ui(monkeypatch, tmp_path):
    web_ui_kwargs = {}

    class FakeTranscriber:
        device = "rocm"

    class FakeWebUI:
        def __init__(self, *args, **kwargs):
            web_ui_kwargs.update(kwargs)

        def start(self):
            pass

        def stop(self):
            pass

    class FakeServer:
        async def run(self, handler):
            pass

    class FakeServerFactory:
        @staticmethod
        def from_uri(uri):
            return FakeServer()

    monkeypatch.setattr(main_module, "CohereTranscriber", lambda **kwargs: FakeTranscriber())
    monkeypatch.setattr(main_module, "WebUI", FakeWebUI)
    monkeypatch.setattr(main_module, "AsyncServer", FakeServerFactory)

    await main_module.main(
        [
            "--web-ui",
            "--web-ui-port",
            "0",
            "--audio-dir",
            str(tmp_path),
            "--db-path",
            str(tmp_path / "history.db"),
        ]
    )

    assert web_ui_kwargs["device"] == "rocm"
