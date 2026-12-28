"""Command-line entry point for the Wyoming service."""

import argparse
import asyncio
import logging
from functools import partial

from wyoming.info import AsrModel, AsrProgram, Attribution, Info
from wyoming.server import AsyncServer

from . import __version__
from .handler import CohereEventHandler
from .device import AUTO_DEVICE
from .languages import AUTO_LANGUAGE, SUPPORTED_LANGUAGES
from .transcriber import DEFAULT_MODEL_ID, CohereTranscriber

_LOGGER = logging.getLogger(__name__)


def get_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Wyoming speech-to-text with Cohere Transcribe 2 Nano"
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
        default=DEFAULT_MODEL_ID,
        help="Hugging Face model ID or local model path (default: %(default)s)",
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
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser


def build_info() -> Info:
    """Describe the installed ASR service to Wyoming clients."""
    return Info(
        asr=[
            AsrProgram(
                name="cohere-transcribe",
                description="Cohere Transcribe 2 Nano speech recognition",
                attribution=Attribution(
                    name="Cohere",
                    url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano",
                ),
                installed=True,
                version=__version__,
                requires_external_vad=True,
                models=[
                    AsrModel(
                        name=DEFAULT_MODEL_ID,
                        description="Cohere Transcribe 2 Nano (450M parameters)",
                        attribution=Attribution(
                            name="Cohere",
                            url="https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano",
                        ),
                        installed=True,
                        languages=sorted(SUPPORTED_LANGUAGES),
                        version="2.0-nano",
                    )
                ],
            )
        ]
    )


async def main(argv=None) -> None:
    """Load the model and serve Wyoming requests."""
    args = get_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    _LOGGER.info("Loading %s on %s", args.model, args.device)
    transcriber = CohereTranscriber(
        model_id=args.model,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        device=args.device,
    )
    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Ready on %s", args.uri)
    await server.run(
        partial(
            CohereEventHandler,
            transcriber,
            default_language=args.language,
            info=build_info(),
            transcript_mode="clean" if args.clean_transcript else "verbatim",
        )
    )


def run() -> None:
    """Console-script entry point."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    run()
