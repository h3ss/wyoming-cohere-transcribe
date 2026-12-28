# Wyoming Cohere Transcribe

## What it does

Wyoming Cohere Transcribe provides local speech-to-text for Home Assistant using Cohere Transcribe 2. Audio is transcribed through Wyoming without a hosted transcription API after the initial model download.

The app includes a live dashboard with detection speed statistics, recent transcripts, audio playback, and the active inference device.

## Install and start

1. In Home Assistant, open **Settings → Apps → Install app → Repositories**.
2. Add `https://github.com/h3ss/wyoming-cohere-transcribe`.
3. Install **Wyoming Cohere Transcribe** and start it.

The first start downloads the selected model. Model files, detection history, and audio are kept in the app's persistent data directory.

## Use the app

- Open **Open Web UI** on the app page, or select **Cohere Transcribe** in the sidebar.
- Discover the Wyoming service automatically through mDNS/Zeroconf, or point a Wyoming client to `tcp://<HA-IP>:10300` when that port is available.
- Use the dashboard to review detection speed, recent transcripts, stored audio, and the inference device.

Restart the app after changing its configuration options.

## Configuration

| Option | Description | Example |
| --- | --- | --- |
| `model` | Model size: `nano` (default) or `full` | `nano` |
| `language` | Default language code or `auto` for detection | `auto` |
| `device` | Inference backend: `auto`, `cpu`, `cuda`, `rocm`, `vulkan`, or `mps` | `auto` |
| `clean_transcript` | Remove filler words and repetitions; disable for verbatim output | `true` |
| `history_limit` | Number of detections retained for stats and the log | `20` |

## Discovery and port collisions

The app requests host networking so its mDNS/Zeroconf advertisement is visible to Home Assistant. Discovery is enabled by default and can be disabled with `WYOMING_ZEROCONF=false` or the `--no-zeroconf` CLI argument. The service name can be changed with `WYOMING_ZEROCONF_NAME` or `--zeroconf-name`.

The app uses host networking and a Supervisor-assigned ingress port (`ingress_port: 0`). The startup script reads that port with `bashio::app.ingress_port`, so **Open Web UI** and **Show in sidebar** continue to work without a fixed dashboard port.

The Wyoming listener prefers port `10300`. If another app is already using it, `--auto-port` selects a free port instead of stopping the app. The selected port is written to the app logs and included in the Zeroconf advertisement.

## Dashboard and authentication

The dashboard is always enabled and uses Home Assistant ingress. **Open Web UI** and **Show in sidebar** are available after installation. HA authentication is enabled automatically; no separate dashboard login is required.

## Storage and recovery

The app stores its SQLite history database at `/data/history.db`, WAV audio at `/data/audio`, and the model cache at `/data/huggingface`. These files persist across app restarts and updates.

A missing database is created automatically. A deleted database is recreated on the next operation, and a corrupted database is backed up before a fresh database is created.

## GPU access

The app requests full device access for CUDA, ROCm, and Vulkan passthrough. Home Assistant OS protection mode must be off for GPU access. If no supported GPU is visible, the service automatically uses CPU.

## Support and license

Report issues at https://github.com/h3ss/wyoming-cohere-transcribe/issues.

The app is licensed under the MIT License.
