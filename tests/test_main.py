import asyncio
import socket

import pytest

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
    assert args.zeroconf is True
    assert args.zeroconf_name == "cohere-transcribe"
    assert args.auto_port is False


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


def test_zeroconf_and_auto_port_environment_and_cli_overrides(monkeypatch):
    monkeypatch.setenv("WYOMING_ZEROCONF", "false")
    monkeypatch.setenv("WYOMING_ZEROCONF_NAME", "env-name")
    monkeypatch.setenv("WYOMING_AUTO_PORT", "true")

    env_args = get_parser().parse_args([])
    cli_args = get_parser().parse_args(
        ["--zeroconf", "--zeroconf-name", "cli-name", "--no-auto-port"]
    )

    assert env_args.zeroconf is False
    assert env_args.zeroconf_name == "env-name"
    assert env_args.auto_port is True
    assert cli_args.zeroconf is True
    assert cli_args.zeroconf_name == "cli-name"
    assert cli_args.auto_port is False


async def test_main_auto_port_uses_available_tcp_port(monkeypatch):
    started = {}

    class FakeServer:
        host = "0.0.0.0"
        port = 10300

        async def start(self, handler):
            pass

    class FakeServerFactory:
        @staticmethod
        def from_uri(uri):
            server = FakeServer()
            started["server"] = server
            return server

    async def fake_start(server, handler, auto_port):
        started["auto_port"] = auto_port
        server.port = 10301
        return object()

    async def fake_serve(server, listener):
        pass

    monkeypatch.setattr(main_module, "CohereTranscriber", lambda **kwargs: object())
    monkeypatch.setattr(main_module, "AsyncServer", FakeServerFactory)
    monkeypatch.setattr(main_module, "start_tcp_server", fake_start)
    monkeypatch.setattr(main_module, "serve_tcp_server", fake_serve)

    await main_module.main(["--auto-port", "--no-zeroconf"])

    assert started["auto_port"] is True
    assert started["server"].port == 10301


async def test_register_zeroconf_advertises_tcp_server(monkeypatch):
    registered = {}

    class FakeServer:
        host = "0.0.0.0"
        port = 10300

    class FakeServiceInfo:
        def __init__(self, service_type, name, addresses, port):
            registered["name"] = name
            registered["port"] = port

    class FakeZeroconf:
        def __init__(self, ip_version=None):
            pass

        async def async_register_service(self, service_info):
            registered["registered"] = True

        async def async_close(self):
            pass

    monkeypatch.setattr("zeroconf.asyncio.AsyncServiceInfo", FakeServiceInfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncZeroconf", FakeZeroconf)
    args = get_parser().parse_args([])

    result = await main_module.register_zeroconf(args, FakeServer())

    assert result is not None
    assert registered["name"] == "cohere-transcribe._wyoming._tcp.local."
    assert registered["port"] == 10300
    assert registered["registered"] is True


async def test_register_zeroconf_can_be_disabled(monkeypatch):
    class FakeServer:
        host = "0.0.0.0"
        port = 10300

    args = get_parser().parse_args(["--no-zeroconf"])

    assert await main_module.register_zeroconf(args, FakeServer()) is None


async def test_register_zeroconf_supports_ipv6_addresses(monkeypatch):
    registered = {}

    class FakeServiceInfo:
        def __init__(self, service_type, name, addresses, port):
            registered["addresses"] = addresses
            registered["port"] = port

    class FakeAsyncZeroconf:
        def __init__(self, ip_version=None):
            pass

        async def async_register_service(self, service_info):
            registered["registered"] = True

        async def async_close(self):
            pass

    monkeypatch.setattr("zeroconf.asyncio.AsyncServiceInfo", FakeServiceInfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncZeroconf", FakeAsyncZeroconf)
    args = get_parser().parse_args([])

    class FakeServer:
        host = "::1"
        port = 10300

    result = await main_module.register_zeroconf(args, FakeServer())

    assert result is not None
    assert registered["registered"] is True
    assert registered["addresses"] == [socket.inet_pton(socket.AF_INET6, "::1")]
    assert registered["port"] == 10300


async def test_register_zeroconf_uses_ipv6_for_wildcard_ipv6_listener(monkeypatch):
    registered = {}

    class FakeListenerSocket:
        family = socket.AF_INET6

        def getsockname(self):
            return ("::", 10300, 0, 0)

    class FakeListener:
        sockets = [FakeListenerSocket()]

    class FakeProbeSocket:
        def __init__(self, family, socket_type):
            self.family = family

        def setblocking(self, blocking):
            pass

        def connect(self, address):
            pass

        def getsockname(self):
            if self.family == socket.AF_INET6:
                return ("2001:db8::10", 12345, 0, 0)
            return ("192.0.2.10", 12345)

        def close(self):
            pass

    class FakeServiceInfo:
        def __init__(self, service_type, name, addresses, port):
            registered["addresses"] = addresses
            registered["port"] = port

    class FakeAsyncZeroconf:
        def __init__(self, ip_version=None):
            registered["ip_version"] = ip_version

        async def async_register_service(self, service_info):
            registered["registered"] = True

        async def async_close(self):
            pass

    monkeypatch.setattr(main_module.socket, "socket", lambda family, kind: FakeProbeSocket(family, kind))
    monkeypatch.setattr("zeroconf.asyncio.AsyncServiceInfo", FakeServiceInfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncZeroconf", FakeAsyncZeroconf)
    args = get_parser().parse_args([])

    class FakeServer:
        host = "::"
        port = 10300

    result = await main_module.register_zeroconf(args, FakeServer(), FakeListener())

    from zeroconf import IPVersion

    assert result is not None
    assert registered["registered"] is True
    assert registered["addresses"] == [socket.inet_pton(socket.AF_INET6, "2001:db8::10")]
    assert registered["port"] == 10300
    assert registered["ip_version"] == IPVersion.V6Only


async def test_register_zeroconf_resolves_hostname_bind_addresses(monkeypatch):
    registered = {}

    class FakeServiceInfo:
        def __init__(self, service_type, name, addresses, port):
            registered["addresses"] = addresses
            registered["port"] = port

    class FakeAsyncZeroconf:
        def __init__(self, ip_version=None):
            registered["ip_version"] = ip_version

        async def async_register_service(self, service_info):
            registered["registered"] = True

        async def async_close(self):
            pass

    def fake_getaddrinfo(host, port, type):
        assert host == "localhost"
        assert port == 10300
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("127.0.0.1", 10300),
            )
        ]

    monkeypatch.setattr(main_module.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncServiceInfo", FakeServiceInfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncZeroconf", FakeAsyncZeroconf)
    args = get_parser().parse_args([])

    class FakeServer:
        host = "localhost"
        port = 10300

    result = await main_module.register_zeroconf(args, FakeServer())

    from zeroconf import IPVersion

    assert result is not None
    assert registered["registered"] is True
    assert registered["addresses"] == [socket.inet_pton(socket.AF_INET, "127.0.0.1")]
    assert registered["port"] == 10300
    assert registered["ip_version"] == IPVersion.V4Only


async def test_register_zeroconf_supports_mixed_listener_families(monkeypatch):
    registered = {}

    class FakeIPv4Socket:
        family = socket.AF_INET

        def getsockname(self):
            return ("192.0.2.20", 10301)

    class FakeIPv6Socket:
        family = socket.AF_INET6

        def getsockname(self):
            return ("2001:db8::20", 10301, 0, 0)

    class FakeListener:
        sockets = [FakeIPv4Socket(), FakeIPv6Socket()]

    class FakeServiceInfo:
        def __init__(self, service_type, name, addresses, port):
            registered["addresses"] = addresses
            registered["port"] = port

    class FakeAsyncZeroconf:
        def __init__(self, ip_version=None):
            registered["ip_version"] = ip_version

        async def async_register_service(self, service_info):
            registered["registered"] = True

        async def async_close(self):
            pass

    monkeypatch.setattr("zeroconf.asyncio.AsyncServiceInfo", FakeServiceInfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncZeroconf", FakeAsyncZeroconf)
    args = get_parser().parse_args([])

    class FakeServer:
        host = "localhost"
        port = 10300
        _server = FakeListener()

    result = await main_module.register_zeroconf(args, FakeServer())

    from zeroconf import IPVersion

    assert result is not None
    assert registered["registered"] is True
    assert registered["addresses"] == [
        socket.inet_pton(socket.AF_INET, "192.0.2.20"),
        socket.inet_pton(socket.AF_INET6, "2001:db8::20"),
    ]
    assert registered["port"] == 10301
    assert registered["ip_version"] == IPVersion.All


async def test_main_closes_zeroconf_advertisement(monkeypatch):
    class FakeServer:
        host = "127.0.0.1"
        port = 10300

        async def start(self, handler):
            pass

        async def run(self, handler):
            pass

    class FakeServerFactory:
        @staticmethod
        def from_uri(uri):
            return FakeServer()

    class FakeAdvertisement:
        closed = False

        async def async_close(self):
            self.closed = True

    advertisement = FakeAdvertisement()

    async def fake_register(args, server, listener=None):
        return advertisement

    async def fake_start(server, handler, auto_port):
        return object()

    async def fake_serve(server, listener):
        raise RuntimeError("server stopped")

    monkeypatch.setattr(main_module, "CohereTranscriber", lambda **kwargs: object())
    monkeypatch.setattr(main_module, "AsyncServer", FakeServerFactory)
    monkeypatch.setattr(main_module, "register_zeroconf", fake_register)
    monkeypatch.setattr(main_module, "start_tcp_server", fake_start, raising=False)
    monkeypatch.setattr(main_module, "serve_tcp_server", fake_serve, raising=False)

    with pytest.raises(RuntimeError, match="server stopped"):
        await main_module.main(["--uri", "tcp://127.0.0.1:10300"])

    assert advertisement.closed is True


def test_zeroconf_host_falls_back_when_ipv6_probe_fails(monkeypatch):
    def fail_socket(*args):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(main_module.socket, "socket", fail_socket)
    monkeypatch.setattr(
        main_module, "_interface_host", lambda family: "2001:db8::30"
    )

    assert main_module._zeroconf_host("::", socket.AF_INET6) == "2001:db8::30"


async def test_register_zeroconf_separates_different_bound_ports(monkeypatch):
    registered = {"services": []}

    class FakeIPv4Socket:
        family = socket.AF_INET

        def getsockname(self):
            return ("192.0.2.20", 10301)

    class FakeIPv6Socket:
        family = socket.AF_INET6

        def getsockname(self):
            return ("2001:db8::20", 10302, 0, 0)

    class FakeListener:
        sockets = [FakeIPv4Socket(), FakeIPv6Socket()]

    class FakeServiceInfo:
        def __init__(self, service_type, name, addresses, port):
            registered["services"].append((name, addresses, port))

    class FakeAsyncZeroconf:
        def __init__(self, ip_version=None):
            registered["ip_version"] = ip_version

        async def async_register_service(self, service_info):
            pass

        async def async_close(self):
            pass

    monkeypatch.setattr("zeroconf.asyncio.AsyncServiceInfo", FakeServiceInfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncZeroconf", FakeAsyncZeroconf)
    args = get_parser().parse_args([])

    class FakeServer:
        host = "localhost"
        port = 10300
        _server = FakeListener()

    result = await main_module.register_zeroconf(args, FakeServer())

    assert result is not None
    assert [service[2] for service in registered["services"]] == [10301, 10302]
    assert [service[0] for service in registered["services"]] == [
        "cohere-transcribe._wyoming._tcp.local.",
        "cohere-transcribe-2._wyoming._tcp.local.",
    ]


async def test_register_zeroconf_closes_advertisement_on_cancellation(monkeypatch):
    closed = []

    class FakeServiceInfo:
        def __init__(self, *args, **kwargs):
            pass

    class FakeAsyncZeroconf:
        def __init__(self, ip_version=None):
            pass

        async def async_register_service(self, service_info):
            raise asyncio.CancelledError

        async def async_close(self):
            closed.append(True)

    monkeypatch.setattr("zeroconf.asyncio.AsyncServiceInfo", FakeServiceInfo)
    monkeypatch.setattr("zeroconf.asyncio.AsyncZeroconf", FakeAsyncZeroconf)
    args = get_parser().parse_args([])

    class FakeServer:
        host = "127.0.0.1"
        port = 10300

    with pytest.raises(asyncio.CancelledError):
        await main_module.register_zeroconf(args, FakeServer())

    assert closed == [True]
