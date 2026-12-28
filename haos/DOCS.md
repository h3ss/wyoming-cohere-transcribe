# Wyoming Cohere Transcribe app documentation

The app runs a local Wyoming speech-to-text service using Cohere Transcribe 2 Nano. It does not require a hosted transcription API after the initial model download.

## Options

- **model**: `nano` (450M, default) or `full` (2B).
- **language**: default language code or `auto`.
- **device**: `auto`, `cpu`, `cuda`, `rocm`, `vulkan`, or `mps`.
- **clean_transcript**: remove filler words and repetitions; disable to keep verbatim output.

## Cache persistence

The app maps its private data directory to `/data` and sets `HF_HOME=/data/huggingface`. The Hugging Face cache therefore survives container restarts and app updates.

## GPU access

The app requests full device access for CUDA/ROCm/Vulkan passthrough. HAOS must have protection mode off for full device access. If no supported GPU is visible, the service uses CPU.
