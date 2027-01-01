"""显卡：有没有、什么型号、显存在哪。

torch 是可选依赖（跟着 ultralytics 装），所以这里一律不抛错：
没装就当没有显卡，返回空字符串，让调用方自己决定要不要提示。
"""

from __future__ import annotations

from types import ModuleType


def available() -> bool:
    """有没有能用的 NVIDIA 显卡（torch 看得到 CUDA 才算）。"""
    torch = _torch()
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - 驱动坏了也当成没有显卡
        return False


def describe() -> str:
    """显卡型号和显存，例如 ``NVIDIA GeForce RTX 3060（12.0 GB，CUDA 12.1）``。

    没有显卡、没装 torch、驱动读不出来时返回空字符串。
    """
    torch = _torch()
    if torch is None or not available():
        return ""
    try:
        name = str(torch.cuda.get_device_name(0))
        total = float(torch.cuda.get_device_properties(0).total_memory) / (1024**3)
        cuda = str(getattr(torch.version, "cuda", "") or "未知")
        return f"{name}（{total:.1f} GB，CUDA {cuda}）"
    except Exception:  # noqa: BLE001 - 同上
        return ""


def _torch() -> ModuleType | None:
    """torch 装了就返回它，没装返回 None。"""
    try:
        import torch
    except ImportError:
        return None
    return torch
