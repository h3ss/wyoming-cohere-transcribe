# Wyoming Cohere Transcribe

Local speech-to-text for Home Assistant using Cohere Transcribe 2.

Transcribe audio through Wyoming without a hosted transcription API. The app includes a live dashboard for detection speed, recent transcripts, audio playback, and the active inference device.

Choose nano or full models, languages, and CPU, CUDA, ROCm, Vulkan, or MPS devices from the app configuration.

## After installation

Start the app, then open **Open Web UI** or **Cohere Transcribe** in the sidebar. The app requests host networking and uses a Supervisor-assigned ingress port, so the dashboard remains available through Home Assistant ingress.

Home Assistant discovers the Wyoming service through mDNS/Zeroconf by default. Point a Wyoming client to the discovered service, or use `tcp://<HA-IP>:10300` when that port is available. If another app is already using port 10300, the app selects a free port and logs the selected port; the Zeroconf advertisement uses that port too.

The first start downloads the selected model. Model files, detection history, and audio are stored in the app's persistent data directory.
