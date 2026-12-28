# Wyoming Cohere Transcribe for Home Assistant OS

This folder defines a Home Assistant app. The repository also contains `repository.yaml`, so Home Assistant can discover it when you add the repository URL.

## Install

1. Push the repository to GitHub.
2. In Home Assistant, open **Settings → Apps → Install app → Repositories**.
3. Add `https://github.com/h3ss/wyoming-cohere-transcribe`.
4. Install **Wyoming Cohere Transcribe** and start it.

The app uses HA ingress on port `8080`, so the app page includes an **Open Web UI** button and the **Show in sidebar** option. HA authentication is enabled automatically; only the Home Assistant Supervisor can access the dashboard. Its options include model size (`nano` or `full`), language, device, clean transcripts, and history size. The model cache, SQLite history database, and post-detection WAV files are stored in the app's persistent `/data` directory.

`full_access: true` is used so CUDA devices can be passed through on HAOS installations with protection mode off. Without GPU access, automatic detection falls back to CPU.

The HAOS image clones the current GitHub source during its build. Push changes before installing or updating the app.
