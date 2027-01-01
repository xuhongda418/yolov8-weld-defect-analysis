"""预测器注册表与统一约定。

一个预测器就是一个类：``__init__(self, card, *, conf, iou, imgsz, device)``，
外加一个 ``predict(images)`` 方法，返回每一张图的检测结果。
评估、推理、两个应用都只调这两个方法，所以换后端只改配置里的一个名字。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from odplatform.common.errors import RegistryError
from odplatform.common.registry import make
from odplatform.models.card import ModelCard
from odplatform.models.prediction import Detection

PREDICTORS = make("predictors", "预测器")

_loaded = False


def load() -> None:
    """导入全部预测器（导入即登记）。只在第一次用到时导入，缺可选依赖也不影响别的功能。"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from odplatform.models import predictors  # noqa: F401


@runtime_checkable
class Predictor(Protocol):
    """预测器的约定。"""

    def predict(self, images: Sequence[Path]) -> list[list[Detection]]:
        """对一批图各预测一次。"""
        ...


def build(
    card: ModelCard,
    *,
    backend: str = "",
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int | None = None,
    device: str = "",
) -> Predictor:
    """按名字造一个预测器。

    Args:
        card: 模型说明，里面记着默认用哪个后端。
        backend: 临时换后端（onnx、tensorrt）；不写就用模型自己的。
        conf: 置信度下限。评估时用 0.001，推理时用模型说明里的每类阈值。
        iou: NMS 的 IoU 下限。
        imgsz: 输入尺寸；不写就用训练时的。
        device: 例如 cpu、0。

    Raises:
        RegistryError: 这个后端没有实现，或者缺可选依赖。
    """
    name = backend or card.predictor or "demo"
    load()
    entry = PREDICTORS.entry(name)
    requires = str(entry.meta.get("requires") or "")
    if requires and not _installed(requires):
        raise RegistryError(
            f"预测器 {name} 需要 {requires}，当前环境没有安装",
            hint=f"uv sync --extra {entry.meta.get('extra', 'infer')}",
        )
    return entry.obj(card, conf=conf, iou=iou, imgsz=imgsz or card.imgsz, device=device)


def _installed(module: str) -> bool:
    """可选依赖装没装。"""
    import importlib.util

    return importlib.util.find_spec(module) is not None


def available(name: str) -> tuple[bool, str]:
    """这个后端能不能用。返回（能用，说明）。"""
    try:
        entry = PREDICTORS.entry(name)
    except RegistryError as exc:
        return False, str(exc)
    requires = str(entry.meta.get("requires") or "")
    if requires and not _installed(requires):
        return False, f"缺少 {requires}"
    return True, ""


def descriptions() -> list[tuple[str, str, str]]:
    """（名字，说明，能不能用）列表，给应用里的模型列表用。"""
    rows = []
    for entry in PREDICTORS:
        ok, why = available(entry.name)
        rows.append((entry.name, entry.description, "能用" if ok else why))
    return rows
