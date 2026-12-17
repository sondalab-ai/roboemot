"""GPU memory from the NVIDIA driver. PyTorch's own figure leaves out other programs on Windows."""

import ctypes
import os
from functools import cache


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


@cache
def _driver():
    """(library, device) for the card PyTorch uses, or None."""
    import torch
    try:
        nvml = ctypes.WinDLL("nvml.dll") if os.name == "nt" else ctypes.CDLL("libnvidia-ml.so.1")
        device = ctypes.c_void_p()
        name = f"GPU-{torch.cuda.get_device_properties(0).uuid}".encode()
        if nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByUUID(name, ctypes.byref(device)):
            return None
        return nvml, device
    except (OSError, AttributeError):
        return None


def memory() -> tuple[int, int]:
    """Free and total bytes, counting every program."""
    import torch
    found = _driver()
    info = _Memory()
    if found and found[0].nvmlDeviceGetMemoryInfo(found[1], ctypes.byref(info)) == 0:
        return info.free, info.total
    return torch.cuda.mem_get_info()
