# Wyoming Cohere Transcribe

A local [Wyoming](https://github.com/OHF-Voice/wyoming) speech-to-text service using [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). The model runs locally through Hugging Face Transformers; transcription does not use a hosted API.

## Features

- Wyoming TCP or stdio transport
- 16 kHz, 16-bit mono conversion for incoming Wyoming audio
- Automatic language detection by default
- A configurable default language and per-request language overrides
- CPU and NVIDIA CUDA devices
- Optional local-only model loading after the initial cache download
- A small Wyoming client for end-to-end WAV tests

Cohere Transcribe 2 Nano supports Arabic, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish, Vietnamese, and Chinese (Mandarin). Region-qualified client languages such as `en-US` and `zh_CN` are normalized to the model's base language codes. Unsupported languages fall back to automatic detection.

## Install

Python 3.11 or newer is required.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
```

The first model load downloads the open weights from Hugging Face. To prevent any subsequent download, start with `--local-files-only` after the cache is populated.

## Run

Automatic language detection on TCP port 10300:

```sh
.venv/bin/wyoming-cohere-transcribe \
  --uri tcp://0.0.0.0:10300 \
  --language auto
```

Use a fixed language:

```sh
.venv/bin/wyoming-cohere-transcribe \
  --uri tcp://0.0.0.0:10300 \
  --language en
```

Use an NVIDIA GPU:

```sh
.venv/bin/wyoming-cohere-transcribe \
  --uri tcp://0.0.0.0:10300 \
  --device cuda \
  --language auto
```

A Wyoming client's `Transcribe` event overrides the configured default for that request, including `auto`.

## Test

Run the unit tests:

```sh
.venv/bin/python -m pytest
```

With the service running, use the included client to send a WAV file over Wyoming:

```sh
.venv/bin/python scripts/test_client.py \
  127.0.0.1 10300 /path/to/speech.wav --language auto
```

Optional `--expect TEXT` checks that the returned transcript contains `TEXT`, case-insensitively.

The project was end-to-end tested with these public FLEURS clips:

- [English](https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/fleurs_en_us_test_0346.wav), expecting text containing “Their thermal behavior”.
- [Spanish](https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/fleur_es_sample.wav), expecting text containing “Esto parece tener sentido”.

## Model and code licenses

The code is MIT licensed. Cohere Transcribe 2 Nano is Apache 2.0 licensed.
