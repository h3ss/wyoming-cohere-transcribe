#!/usr/bin/env python3
"""Transcribe a WAV file through a running Wyoming service."""

import argparse
import asyncio

from wyoming_cohere_transcribe.client import transcribe_wav

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("host")
parser.add_argument("port", type=int)
parser.add_argument("wav")
parser.add_argument(
    "--language",
    default="auto",
    help="Wyoming Transcribe language, or 'auto' (default: %(default)s)",
)
parser.add_argument(
    "--expect",
    help="Fail unless the transcript contains this case-insensitive text",
)
args = parser.parse_args()

text = asyncio.run(
    transcribe_wav(args.host, args.port, args.wav, language=args.language)
)
print(text)

if args.expect and args.expect.casefold() not in text.casefold():
    raise SystemExit(f"Expected transcript to contain: {args.expect!r}")
