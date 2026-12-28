# Wyoming Cohere Transcribe

Local speech-to-text for Home Assistant using Cohere Transcribe 2.

Transcribe audio through Wyoming without a hosted transcription API. The app includes a live dashboard for detection speed, recent transcripts, audio playback, and the active inference device.

Choose nano or full models, languages, and CPU, CUDA, ROCm, Vulkan, or MPS devices from the app configuration.

## After installation

Start the app, then open **Open Web UI** or **Cohere Transcribe** in the sidebar. Point your Wyoming client to `tcp://<HA-IP>:10300` to send audio.

The first start downloads the selected model. Model files, detection history, and audio are stored in the app's persistent data directory.
