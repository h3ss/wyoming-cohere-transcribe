"""Command-line entry point for the Wyoming service."""

import argparse
import asyncio
import logging
import os
from functools import partial
from pathlib import Path

from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer

from . import __version__
from .audio import WavAudioStore
from .handler import CohereEventHandler
from .device import AUTO_DEVICE
from .languages import AUTO_LANGUAGE, SUPPORTED_LANGUAGES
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

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Ready on %s", args.uri)
    try:
        await server.run(
            partial(
                CohereEventHandler,
                transcriber,
                default_language=args.language,
                info=build_info(model_id),
                transcript_mode="clean" if args.clean_transcript else "verbatim",
                history=history,
                audio_store=audio_store,
                model_id=model_id,
            )
        )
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
