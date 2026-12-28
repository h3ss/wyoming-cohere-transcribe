import wyoming_cohere_transcribe.device as device_module
from wyoming_cohere_transcribe.device import detect_device, resolve_device


def _set_backends(monkeypatch, cuda=False, hip=None, vulkan=False, mps=False):
    monkeypatch.setattr(device_module.torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(device_module.torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(device_module, "_vulkan_available", lambda: vulkan)
    monkeypatch.setattr(
        device_module.torch.backends.mps, "is_available", lambda: mps
    )


def test_auto_detection_prefers_cuda(monkeypatch):
    _set_backends(monkeypatch, cuda=True, vulkan=True, mps=True)

    assert detect_device() == "cuda"


def test_auto_detection_prefers_rocm_over_vulkan(monkeypatch):
    _set_backends(monkeypatch, cuda=True, hip="7.0", vulkan=True)

    assert detect_device() == "rocm"


def test_auto_detection_falls_back_to_vulkan(monkeypatch):
    _set_backends(monkeypatch, vulkan=True, mps=True)

    assert detect_device() == "vulkan"


def test_auto_detection_falls_back_to_mps(monkeypatch):
    _set_backends(monkeypatch, mps=True)

    assert detect_device() == "mps"


def test_auto_detection_falls_back_to_cpu(monkeypatch):
    _set_backends(monkeypatch)

    assert detect_device() == "cpu"


def test_rocm_resolution_uses_pytorch_cuda_api(monkeypatch):
    _set_backends(monkeypatch, cuda=True, hip="7.0")

    assert resolve_device("rocm") == "cuda"
