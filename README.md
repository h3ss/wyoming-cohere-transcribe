# Wyoming Cohere Transcribe

A local [Wyoming](https://github.com/OHF-Voice/wyoming) speech-to-text service using [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) or the full [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) model. The models run locally through Hugging Face Transformers; transcription does not use a hosted API.

## Features

- Wyoming TCP or stdio transport
- mDNS/Zeroconf discovery for Home Assistant, enabled by default
- 16 kHz, 16-bit mono conversion for incoming Wyoming audio
- Automatic language detection by default, with per-request overrides
- Nano (450M) and full 2B model selection with `--model nano` or `--model full`
- Automatic device selection: CUDA/ROCm, Vulkan, MPS, then CPU
- Clean transcripts by default, with an optional verbatim mode
- Automatic reuse of a complete Hugging Face cache without redownloading
- Optional Vulkan backend through `torchvulkan`
- Optional live web dashboard with SQLite-backed detection history, speed stats, and stored WAV audio
- HA ingress with Open Web UI/sidebar integration and Supervisor-only authentication
- Docker and Home Assistant OS app definitions
- A small Wyoming client for end-to-end WAV tests

Both Cohere Transcribe 2 models support Arabic, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish, Vietnamese, and Chinese (Mandarin). Region-qualified client languages such as `en-US` and `zh_CN` are normalized to the model's base language codes. Unsupported languages fall back to automatic detection.

## Install from PyPI

Python 3.11 or newer is required.

```sh
python -m venv .venv
.venv/bin/pip install wyoming-cohere-transcribe
```

Start the nano model (the default) with automatic device and language detection:

```sh
.venv/bin/wyoming-cohere-transcribe
```

Start the full 2B model:

```sh
.venv/bin/wyoming-cohere-transcribe --model full
```

## Install from source

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
```

For Vulkan support, install the optional extra (requires PyTorch 2.16):

```sh
uv pip install --python .venv/bin/python -e '.[vulkan]'
```

ROCm support uses a ROCm build of PyTorch. On systems with a ROCm PyTorch installation, automatic detection selects `rocm`; the transcriber maps it to PyTorch's CUDA device API.

## Run

Automatic device and language detection on TCP port 10300:

```sh
.venv/bin/wyoming-cohere-transcribe \
  --uri tcp://0.0.0.0:10300
```

Select the full 2B model, or pass a custom Hugging Face model ID/local path:

```sh
.venv/bin/wyoming-cohere-transcribe --model full
.venv/bin/wyoming-cohere-transcribe --model CohereLabs/cohere-transcribe-2.0
```

Use a fixed language and disable clean transcripts:

```sh
.venv/bin/wyoming-cohere-transcribe \
  --uri tcp://0.0.0.0:10300 \
  --language en \
  --no-clean-transcript
```

Select a specific backend explicitly:

```sh
.venv/bin/wyoming-cohere-transcribe --device cuda
.venv/bin/wyoming-cohere-transcribe --device rocm
.venv/bin/wyoming-cohere-transcribe --device vulkan
```

A Wyoming client's `Transcribe` event overrides the configured default language for that request, including `auto`.

### Discovery and port selection

Zeroconf discovery is enabled by default. Home Assistant can discover the service through its `_wyoming._tcp.local.` mDNS advertisement instead of requiring a manually entered host and port.

| Setting | CLI argument | Environment variable | Default |
| --- | --- | --- | --- |
| Discovery | `--zeroconf` / `--no-zeroconf` | `WYOMING_ZEROCONF` | enabled |
| Service name | `--zeroconf-name` | `WYOMING_ZEROCONF_NAME` | `cohere-transcribe` |
| Automatic port fallback | `--auto-port` / `--no-auto-port` | `WYOMING_AUTO_PORT` | disabled |

Use `--no-zeroconf` or `WYOMING_ZEROCONF=false` to disable discovery. With `--auto-port`, the service checks whether the requested TCP port is available and selects an ephemeral port if another application is using it. The selected port is logged and included in the Zeroconf advertisement. The HAOS app enables `--auto-port` automatically.

### Model cache

On the first start, the service downloads the model into the standard Hugging Face cache (`~/.cache/huggingface` by default). On subsequent starts it checks for a complete local snapshot and loads it with `local_files_only=True`, so no network request or redownload is needed.

Use `--cache-dir` to choose another cache location. `--local-files-only` forces a cache-only load; `--no-local-files-only` forces a normal download-enabled load. Docker and HAOS configurations mount persistent cache volumes.

### Run with and without dashboard

Without the dashboard (the default), use `--no-web-ui`:

```sh
.venv/bin/wyoming-cohere-transcribe --no-web-ui
```

This starts only the Wyoming listener. Detection history and audio collection are disabled in this mode.

With the dashboard, enable it and choose a port and database path:

```sh
.venv/bin/wyoming-cohere-transcribe \
  --web-ui \
  --web-ui-port 8081 \
  --db-path ~/.cache/wyoming-cohere-transcribe/history.db
```

Open `http://<host>:8081`. The dashboard polls `api/state` once per second and updates the stats and detection log live. All browser URLs are relative, so the same page works at a direct URL and beneath HA ingress. The header uses icon buttons: one toggles automatic OS theme mode, and the other switches manually between light and dark when automatic mode is off. Dark mode uses a neutral near-black and dark-grey palette. A device badge shows the resolved inference backend, such as CPU, CUDA, ROCm, Vulkan, or MPS.

RTF (real-time factor) is inference time divided by audio duration, so lower is faster. The stats and log cover the most recent N detections, newest first. Each entry includes its transcript and a post-transcription WAV player. Audio is written as 16 kHz mono WAV only after the transcript has been delivered to Wyoming; it is not converted on the input path. When an entry leaves the history window, its database row and WAV file are removed.

#### Dashboard configuration

The dashboard settings can be set with CLI arguments or environment variables:

| Setting | CLI argument | Environment variable | Default |
| --- | --- | --- | --- |
| Enabled | `--web-ui` / `--no-web-ui` | `WYOMING_WEB_UI` | disabled |
| Bind address | `--web-ui-host` | `WYOMING_WEB_UI_HOST` | `0.0.0.0` |
| Port | `--web-ui-port` | `WYOMING_WEB_UI_PORT` | `8080` |
| History window | `--history-limit` | `WYOMING_HISTORY_LIMIT` | `20` |
| WAV directory | `--audio-dir` | `WYOMING_AUDIO_DIR` | `~/.cache/wyoming-cohere-transcribe/audio` |
| SQLite database | `--db-path` | `WYOMING_DB_PATH` | `~/.cache/wyoming-cohere-transcribe/history.db` |
| HA authentication | `--ha-auth` / `--no-ha-auth` | `WYOMING_HA_AUTH` | disabled |
| HA Supervisor IP | `--ha-supervisor-ip` | `WYOMING_HA_SUPERVISOR_IP` | `172.30.32.2` |

CLI arguments take precedence over environment variables. The dashboard uses only Python's standard library and has no hosted dependencies. Its relative JSON endpoint is `api/state`; stored audio is available at `api/audio/<filename>.wav`.

#### HA authentication

Standalone installations use no authentication by default. For an HA app, enable HA authentication with `--ha-auth` or `WYOMING_HA_AUTH=true`. The web server then accepts requests only from the Home Assistant Supervisor at `172.30.32.2` by default; HA ingress handles the user session, so the app does not need a separate login. Use `--no-ha-auth` when running independently of HAOS, or set `--ha-supervisor-ip` if the Supervisor uses a different address.

The HA app uses a Supervisor-assigned ingress port (`ingress_port: 0`), so its **Open Web UI** button and sidebar entry work with host networking. Standalone Docker and CLI deployments can choose a fixed dashboard port.

#### SQLite history and recovery

The SQLite database contains `detections` and `stats` tables. It preserves the configured history window and aggregate statistics across restarts. WAL mode allows dashboard readers while writes are in progress. Database writes happen after transcript delivery in a worker thread, keeping the Wyoming response path independent of SQLite I/O.

A missing database is created automatically. If the database is deleted while running, it is recreated on the next operation. A corrupted database is renamed with a `.corrupted-<timestamp>` suffix and replaced with a fresh database; the service continues with an empty history. If SQLite cannot be initialized, the service falls back to in-memory history and logs a warning.

SQLite is a good fit for one local service instance because it needs no database server and uses Python's standard library. The tradeoffs are serialized writes, disk I/O, and the need for SQLite-aware backups. Audio remains in WAV files rather than large database blobs. Multiple service replicas would need a shared database server instead.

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

## Model benchmark

An anonymized benchmark used an 11.04-second English clip in clean mode, one warmup run, and three timed runs on a single 24 GB NVIDIA GPU. Model download/load time is excluded. Both models produced the same transcript on this clip.

| Model | Parameters | Median latency | Throughput | Peak GPU memory |
| --- | ---: | ---: | ---: | ---: |
| Nano | 450M | 0.302 s | 36.6× real-time | 963 MiB |
| Full | 2B | 0.546 s | 20.2× real-time | 4,173 MiB |

The full model took about 1.8× as long per clip and used about 4.3× as much GPU memory. Results will vary with hardware, audio length, language, and transcript mode.

## Docker

Build the image:

```sh
docker build -t wyoming-cohere-transcribe .
```

Run without the dashboard on CPU with a persistent model cache:

```sh
docker run --rm -p 10300:10300 \
  -v wyoming-cohere-cache:/root/.cache/huggingface \
  wyoming-cohere-transcribe --no-web-ui
```

Run with CUDA acceleration (requires the NVIDIA Container Toolkit on the host):

```sh
docker run --rm --gpus all -p 10300:10300 \
  -v wyoming-cohere-cache:/root/.cache/huggingface \
  wyoming-cohere-transcribe --device auto --no-web-ui
```

The image default is `--device auto`; CUDA is selected first when available. To force a specific device, append `--device cpu`, `--device cuda`, `--device rocm`, or `--device vulkan`.

To include the web dashboard, publish its port, enable it explicitly, and mount the persistent `/data` directory (which contains both audio and SQLite history):

```sh
docker run --rm -p 10300:10300 -p 8081:8081 \
  -v wyoming-cohere-cache:/root/.cache/huggingface \
  -v wyoming-cohere-data:/data \
  wyoming-cohere-transcribe --web-ui --web-ui-port 8081 --db-path /data/history.db
```

## Home Assistant OS app

The `haos/` folder contains an app definition and `repository.yaml` makes this repository usable as a Home Assistant app repository.

1. Push the repository to GitHub.
2. In Home Assistant, open **Settings → Apps → Install app → Repositories**.
3. Add `https://github.com/h3ss/wyoming-cohere-transcribe`.
4. Install **Wyoming Cohere Transcribe** and start it.

The app requests host networking for mDNS discovery and uses a Supervisor-assigned ingress port (`ingress_port: 0`), providing an **Open Web UI** button and the **Show in sidebar** option. HA authentication is enabled automatically; only the Home Assistant Supervisor can access the dashboard. The app starts with Wyoming port `10300` and automatically selects a free port if another app is already using it; the selected port is logged and advertised through Zeroconf. It provides model/language/device/clean-transcript/history options, and stores its model cache, SQLite history, and WAV audio in persistent `/data`. Its `full_access: true` setting enables GPU passthrough on HAOS installations with protection mode off; without GPU access it falls back to CPU. The HAOS image clones the current GitHub source during its build, so push changes before installing or updating.

See `haos/README.md` and `haos/DOCS.md` for more details. The HAOS app has not been tested on a live HAOS installation.

## Building distributions

The project includes PyPI package metadata, project URLs, classifiers, and a console entry point. Build distributions locally with:

```sh
uv build
uv tool run twine upload dist/*
```

You will need a PyPI account and an API token or other Twine credentials.

## CI and GitHub releases

The **CI** workflow runs on pushes to `main` and pull requests. It installs the package, runs the tests, builds both distributions, and checks them with Twine.

The **Release** workflow runs when a GitHub release is published. It runs the tests, builds and checks the distributions, and uploads them to PyPI using the repository's `PYPI_API_KEY` secret. It can also be started manually with **Actions → Release → Run workflow**; existing PyPI files are skipped.

Before creating a release, bump the version in both `pyproject.toml` and `wyoming_cohere_transcribe/__init__.py`, commit and push those changes, then create the GitHub release:

```sh
gh release create v0.3.0 --generate-notes
```

## Model and code licenses

The code is MIT licensed. Both Cohere Transcribe 2 models are Apache 2.0 licensed. The optional `torchvulkan` backend is MIT licensed.
