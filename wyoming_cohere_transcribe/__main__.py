"""Command-line entry point for the Wyoming service."""

import argparse
import asyncio
import logging
import os
import socket
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer

from . import __version__
from .audio import WavAudioStore
from .handler import CohereEventHandler
from .device import AUTO_DEVICE
from .languages import AUTO_LANGUAGE, SUPPORTED_LANGUAGES
from .ports import serve_tcp_server, start_tcp_server
from .sqlite_history import SQLiteHistory
from .webui import WebUI
from .transcriber import (
    DEFAULT_MODEL_ID,
    FULL_MODEL_ID,
    MODEL_IDS,
    CohereTranscriber,
    resolve_model_id,
)

_LOGGER = logging.getLogger(__name__)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None else default


def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return number


def get_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Wyoming speech-to-text with Cohere Transcribe 2",
    )
    parser.add_argument(
        "--uri",
        default="tcp://0.0.0.0:10300",
        help="Wyoming URI (default: %(default)s)",
    )
    parser.add_argument(
        "--zeroconf",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("WYOMING_ZEROCONF", True),
        help="Advertise the Wyoming service through mDNS/Zeroconf (env: WYOMING_ZEROCONF; default: enabled)",
    )
    parser.add_argument(
        "--zeroconf-name",
        default=_env_str("WYOMING_ZEROCONF_NAME", "cohere-transcribe"),
        help="Zeroconf service name (env: WYOMING_ZEROCONF_NAME)",
    )
    parser.add_argument(
        "--auto-port",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("WYOMING_AUTO_PORT", False),
        help="Use a free TCP port when the requested Wyoming port is occupied (env: WYOMING_AUTO_PORT; default: disabled)",
    )
    parser.add_argument(
        "--language",
        default=AUTO_LANGUAGE,
        help="Default language code or 'auto' (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default="nano",
        help="Model size (nano or full), Hugging Face model ID, or local path (default: %(default)s)",
    )
    parser.add_argument(
        "--device",
        default=AUTO_DEVICE,
        help="Device: auto, cpu, cuda, cuda:N, rocm, vulkan, or mps (default: %(default)s)",
    )
    parser.add_argument("--cache-dir", help="Hugging Face model cache directory")
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require a complete local model cache; defaults to automatic cache detection",
    )
    parser.add_argument(
        "--no-clean-transcript",
        dest="clean_transcript",
        action="store_false",
        default=True,
        help="Disable clean transcripts and keep filler words and repetitions",
    )
    parser.add_argument(
        "--web-ui",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("WYOMING_WEB_UI", False),
        help="Enable the local web dashboard (env: WYOMING_WEB_UI; default: disabled)",
    )
    parser.add_argument(
        "--web-ui-host",
        default=_env_str("WYOMING_WEB_UI_HOST", "0.0.0.0"),
        help="Web dashboard bind address (env: WYOMING_WEB_UI_HOST)",
    )
    parser.add_argument(
        "--web-ui-port",
        type=int,
        default=_env_int("WYOMING_WEB_UI_PORT", 8080),
        help="Web dashboard port (env: WYOMING_WEB_UI_PORT; default: 8080)",
    )
    parser.add_argument(
        "--history-limit",
        type=_positive_int,
        default=_env_int("WYOMING_HISTORY_LIMIT", 20),
        help="Number of detections retained for stats and the log (env: WYOMING_HISTORY_LIMIT; default: 20)",
    )
    parser.add_argument(
        "--audio-dir",
        default=_env_str(
            "WYOMING_AUDIO_DIR",
            str(Path.home() / ".cache" / "wyoming-cohere-transcribe" / "audio"),
        ),
        help="Directory for post-detection WAV files (env: WYOMING_AUDIO_DIR)",
    )
    parser.add_argument(
        "--db-path",
        default=_env_str(
            "WYOMING_DB_PATH",
            str(Path.home() / ".cache" / "wyoming-cohere-transcribe" / "history.db"),
        ),
        help="SQLite history database path (env: WYOMING_DB_PATH)",
    )
    parser.add_argument(
        "--ha-auth",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("WYOMING_HA_AUTH", False),
        help="Require HA Supervisor authentication (env: WYOMING_HA_AUTH; default: disabled)",
    )
    parser.add_argument(
        "--ha-supervisor-ip",
        default=_env_str("WYOMING_HA_SUPERVISOR_IP", "172.30.32.2"),
        help="Allowed HA Supervisor IP for HA authentication (env: WYOMING_HA_SUPERVISOR_IP)",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser


MODEL_DETAILS = {
    DEFAULT_MODEL_ID: ("Cohere Transcribe 2 Nano (450M parameters)", "2.0-nano"),
    FULL_MODEL_ID: ("Cohere Transcribe 2 (2B parameters)", "2.0"),
}


def build_info(model_id: str = DEFAULT_MODEL_ID) -> Info:
    """Describe the selected ASR model to Wyoming clients."""
    description, version = MODEL_DETAILS.get(
        model_id, ("Custom Cohere Transcribe model", "custom")
    )
    model_url = (
        f"https://huggingface.co/{model_id}"
        if model_id in MODEL_IDS.values()
        else "https://github.com/h3ss/wyoming-cohere-transcribe"
    )
    attribution = Attribution(name="Cohere", url=model_url)
    return Info(
        asr=[
            AsrProgram(
                name="cohere-transcribe",
                description=description,
                attribution=attribution,
                installed=True,
                version=__version__,
                requires_external_vad=True,
                models=[
                    AsrModel(
                        name=model_id,
                        description=description,
                        attribution=attribution,
                        installed=True,
                        languages=sorted(SUPPORTED_LANGUAGES),
                        version=version,
                    )
                ],
            )
        ]
    )


def _interface_host(family):
    """Return a local numeric address when multicast probing is unavailable."""
    import ipaddress

    import ifaddr

    candidates = []
    for adapter in ifaddr.get_adapters():
        for addr in adapter.ips:
            if family == socket.AF_INET6 and not addr.is_IPv6:
                continue
            if family == socket.AF_INET and not addr.is_IPv4:
                continue
            raw = addr.ip[0] if isinstance(addr.ip, tuple) else addr.ip
            host = str(raw).split("%", 1)[0]
            try:
                ip = ipaddress.ip_address(host)
            except ValueError:
                continue
            if not ip.is_unspecified:
                candidates.append((ip.is_loopback, host))

    if candidates:
        candidates.sort(key=lambda candidate: candidate[0])
        return candidates[0][1]
    return "::1" if family == socket.AF_INET6 else "127.0.0.1"


def _zeroconf_host(host, family=None):
    """Return an address to advertise, detecting one for a wildcard listener."""
    if host:
        host = host.split("%", 1)[0]
    if family is None:
        family = socket.AF_INET6 if host and ":" in host else socket.AF_INET
    if host and host not in {"", "0.0.0.0", "::"}:
        return host

    multicast = "ff02::fb" if family == socket.AF_INET6 else "224.0.0.251"
    try:
        test_sock = socket.socket(family, socket.SOCK_DGRAM)
        try:
            test_sock.setblocking(False)
            test_sock.connect((multicast, 5353 if family == socket.AF_INET6 else 1))
            return test_sock.getsockname()[0]
        finally:
            test_sock.close()
    except OSError:
        return _interface_host(family)


def _zeroconf_endpoints(server, listener=None):
    """Return addresses and families grouped by actual bound port."""
    if listener is None:
        listener = getattr(server, "_server", None)
    sockets = getattr(listener, "sockets", None)
    if sockets:
        entries = []
        for bound_socket in sockets:
            sockaddr = bound_socket.getsockname()
            host = sockaddr[0]
            family = getattr(bound_socket, "family", None) or (
                socket.AF_INET6 if ":" in host else socket.AF_INET
            )
            entries.append((family, sockaddr))
    else:
        host = server.host or "0.0.0.0"
        entries = [
            (family, sockaddr)
            for family, _, _, _, sockaddr in socket.getaddrinfo(
                host, server.port, type=socket.SOCK_STREAM
            )
        ]

    grouped = {}
    for family, sockaddr in entries:
        host = _zeroconf_host(sockaddr[0], family)
        address = socket.inet_pton(family, host)
        port = sockaddr[1]
        endpoint = grouped.setdefault(port, {"addresses": [], "families": set()})
        if address not in endpoint["addresses"]:
            endpoint["addresses"].append(address)
        endpoint["families"].add(family)

    return [
        (port, endpoint["addresses"], endpoint["families"])
        for port, endpoint in grouped.items()
    ]


async def register_zeroconf(args, server, listener=None):
    """Advertise a TCP Wyoming server when discovery is enabled."""
    if not args.zeroconf:
        return None
    if not hasattr(server, "host") or not hasattr(server, "port"):
        _LOGGER.debug("Zeroconf discovery requires a TCP Wyoming server")
        return None

    zeroconf = None
    try:
        from zeroconf import IPVersion
        from zeroconf.asyncio import AsyncServiceInfo, AsyncZeroconf

        endpoints = _zeroconf_endpoints(server, listener)
        if not endpoints:
            raise ValueError("no bound addresses available for Zeroconf")
        families = set().union(*(endpoint[2] for endpoint in endpoints))
        if families == {socket.AF_INET6}:
            ip_version = IPVersion.V6Only
        elif families == {socket.AF_INET}:
            ip_version = IPVersion.V4Only
        else:
            ip_version = IPVersion.All
        zeroconf = AsyncZeroconf(ip_version=ip_version)
        for index, (port, addresses, _) in enumerate(endpoints):
            name = args.zeroconf_name if index == 0 else f"{args.zeroconf_name}-{index + 1}"
            service_info = AsyncServiceInfo(
                "_wyoming._tcp.local.",
                f"{name}._wyoming._tcp.local.",
                addresses=addresses,
                port=port,
            )
            await zeroconf.async_register_service(service_info)
    except asyncio.CancelledError:
        if zeroconf is not None:
            try:
                await zeroconf.async_close()
            except Exception as close_exc:
                _LOGGER.warning("Zeroconf discovery cleanup failed: %s", close_exc)
        raise
    except Exception as exc:
        if zeroconf is not None:
            try:
                await zeroconf.async_close()
            except Exception as close_exc:
                _LOGGER.warning("Zeroconf discovery cleanup failed: %s", close_exc)
        _LOGGER.warning("Zeroconf discovery could not start: %s", exc)
        return None

    _LOGGER.info(
        "Zeroconf discovery advertised as %s on port(s) %s",
        args.zeroconf_name,
        ", ".join(str(endpoint[0]) for endpoint in endpoints),
    )
    return zeroconf


async def main(argv=None) -> None:
    """Load the model and serve Wyoming requests."""
    args = get_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    model_id = resolve_model_id(args.model)
    _LOGGER.info("Loading %s on %s", model_id, args.device)
    transcriber = CohereTranscriber(
        model_id=model_id,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        device=args.device,
    )
    audio_store = WavAudioStore(args.audio_dir) if args.web_ui else None
    history = (
        SQLiteHistory(
            args.db_path,
            args.history_limit,
            on_evict=lambda record: audio_store.delete(record.audio_filename),
        )
        if args.web_ui
        else None
    )
    web_ui = (
        WebUI(
            history,
            audio_store,
            host=args.web_ui_host,
            port=args.web_ui_port,
            ha_auth=args.ha_auth,
            supervisor_ip=args.ha_supervisor_ip,
            device=getattr(transcriber, "device", args.device),
        )
        if args.web_ui
        else None
    )
    if web_ui is not None:
        web_ui.start()

    handler = partial(
        CohereEventHandler,
        transcriber,
        default_language=args.language,
        info=build_info(model_id),
        transcript_mode="clean" if args.clean_transcript else "verbatim",
        history=history,
        audio_store=audio_store,
        model_id=model_id,
    )
    server = AsyncServer.from_uri(args.uri)
    zeroconf = None
    try:
        if urlsplit(args.uri).scheme == "tcp" and hasattr(server, "start"):
            listener = await start_tcp_server(server, handler, args.auto_port)
            parsed = urlsplit(args.uri)
            if server.port != parsed.port:
                _LOGGER.warning(
                    "Wyoming port %s is unavailable; using port %s",
                    parsed.port,
                    server.port,
                )
            host = server.host or "0.0.0.0"
            netloc_host = f"[{host}]" if ":" in host else host
            uri = urlunsplit(
                parsed._replace(netloc=f"{netloc_host}:{server.port}")
            )
            zeroconf = await register_zeroconf(args, server, listener)
            _LOGGER.info("Ready on %s", uri)
            await serve_tcp_server(server, listener)
        else:
            zeroconf = await register_zeroconf(args, server)
            _LOGGER.info("Ready on %s", args.uri)
            await server.run(handler)
    finally:
        try:
            if zeroconf is not None:
                await zeroconf.async_close()
        finally:
            if web_ui is not None:
                web_ui.stop()


def run() -> None:
    """Console-script entry point."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
