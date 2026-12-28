# Wyoming Cohere Transcribe app documentation

The app runs a local Wyoming speech-to-text service using Cohere Transcribe 2 Nano. It does not require a hosted transcription API after the initial model download.

## Options

- **model**: `nano` (450M, default) or `full` (2B).
- **language**: default language code or `auto`.
- **device**: `auto`, `cpu`, `cuda`, `rocm`, `vulkan`, or `mps`.
- **clean_transcript**: remove filler words and repetitions; disable to keep verbatim output.
- **history_limit**: number of detections retained for stats and the log (default `20`).

## Web dashboard and HA ingress

The app always enables the dashboard and uses HA ingress on fixed port `8080`. After installation, the app page provides an **Open Web UI** button and the **Show in sidebar** option. HA authentication is enabled automatically; the dashboard accepts requests only from the Home Assistant Supervisor. Standalone installations can use `--no-ha-auth` for authentication-free access and can choose a different port with `--web-ui-port`.

## Persistent history

The SQLite database is stored at `/data/history.db` and contains the detection and stats tables. WAV audio is stored at `/data/audio`. Both survive app restarts. Missing databases are created automatically; deleted databases are recreated on the next operation; corrupted databases are backed up with a `.corrupted-<timestamp>` suffix and replaced with a fresh database.

## Cache persistence

The app maps its private data directory to `/data` and sets `HF_HOME=/data/huggingface`. The Hugging Face cache therefore survives container restarts and app updates.

## GPU access

The app requests full device access for CUDA/ROCm/Vulkan passthrough. HAOS must have protection mode off for full device access. If no supported GPU is visible, the service uses CPU.
