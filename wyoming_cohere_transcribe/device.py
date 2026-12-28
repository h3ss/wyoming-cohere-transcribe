"""Device discovery and normalization for local PyTorch inference."""

import torch

AUTO_DEVICE = "auto"


def _cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _vulkan_available() -> bool:
    """Return whether the optional torchvulkan backend has a usable GPU."""
    try:
        import torchvulkan
    except Exception:
        return False

    try:
        return bool(torchvulkan.is_available())
    except Exception:
        return False


def _mps_available() -> bool:
    try:
        return bool(torch.backends.mps.is_available())
    except (AttributeError, RuntimeError):
        return False


def detect_device() -> str:
    """Choose the best available backend, preferring CUDA/ROCm.

    ROCm PyTorch exposes GPUs through the CUDA API, so it is reported as
    ``rocm`` and later mapped to ``cuda`` when tensors are allocated.
    """
    if _cuda_available():
        return "rocm" if getattr(torch.version, "hip", None) else "cuda"
    if _vulkan_available():
        return "vulkan"
    if _mps_available():
        return "mps"
    return "cpu"


def resolve_device_backend(device: str) -> tuple[str, str]:
    """Return the display backend and the PyTorch device string.

    ROCm PyTorch exposes GPUs through the CUDA API, so the backend name is
    preserved separately from the device string used to allocate tensors.
    """
    if device == AUTO_DEVICE:
        device = detect_device()

    if device == "rocm":
        if not _cuda_available() or not getattr(torch.version, "hip", None):
            raise RuntimeError("ROCm was requested but is not available")
        return "rocm", "cuda"

    if device == "vulkan" and not _vulkan_available():
        raise RuntimeError(
            "Vulkan was requested but torchvulkan or a usable Vulkan GPU is unavailable"
        )

    return device, device


def resolve_device(device: str) -> str:
    """Resolve ``auto`` and backend aliases to a torch device string."""
    return resolve_device_backend(device)[1]
