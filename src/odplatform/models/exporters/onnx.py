"""ONNX 导出：先用 ultralytics 导出，再用 onnxruntime 跑一遍自检。

自检不过不挡导出——文件已经写出来了，记录里会写明“自检没跑通，为什么”，
是选错后端还是 opset 不对，看一眼记录就知道。没装 onnxruntime 时只记一句跳过。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from odplatform.common import fileio, paths
from odplatform.common.errors import ConfigError, OdpError
from odplatform.data.core.image import load_rgb
from odplatform.models.card import ModelCard
from odplatform.models.exporters.exporter import (
    EXPORTERS,
    record_of,
    sample_images,
)


@EXPORTERS.register(
    "onnx",
    description="ONNX：ultralytics 导出 + onnxruntime 自检",
    requires="ultralytics",
    extra="train",
)
def export_onnx(
    card: ModelCard,
    out_dir: Path,
    *,
    imgsz: int = 640,
    opset: int = 17,
    dynamic: bool = False,
    check_images: int = 20,
) -> dict:
    """把最好的权重导出成 ``exports/model.onnx``。

    Args:
        card: 模型说明。
        out_dir: 导出目录（训练运行目录下的 exports/）。
        imgsz: 导出用的输入尺寸。
        opset: ONNX 的 opset 版本。
        dynamic: 导出动态 batch 与宽高。
        check_images: 自检用几张图，0 表示不自检。

    Returns:
        一条导出记录，``path`` 是相对工作区的路径。

    Raises:
        ConfigError: 权重文件不在了。
        OdpError: ultralytics 导出失败。
    """
    weight = card.weight_path()
    if not weight.is_file():
        raise ConfigError(
            f"找不到权重文件：{paths.display(weight)}",
            hint="权重可能被删了；重新训练，或者把 best.pt 放回原处",
        )
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise OdpError(
            "导出 onnx 需要 ultralytics，当前环境没有安装",
            hint="uv sync --extra train，然后再执行一次导出",
        ) from exc

    target = out_dir / "model.onnx"
    try:
        produced = Path(
            str(
                YOLO(str(weight)).export(
                    format="onnx",
                    imgsz=int(imgsz),
                    opset=int(opset),
                    dynamic=bool(dynamic),
                    simplify=False,
                )
            )
        )
    except Exception as exc:  # noqa: BLE001 - 框架的异常都要变成一条能照做的提示
        raise OdpError(
            f"导出 onnx 失败：{exc}",
            hint="确认 ultralytics 能加载这份权重；内存不够就把 imgsz 调小，或者加 --opset 12 试试",
        ) from exc
    if not produced.is_file():
        raise OdpError(
            "ultralytics 说导出成功了，但没有找到 onnx 文件",
            hint=f"看导出目录里有什么：{paths.display(produced.parent)}",
        )
    fileio.copy_atomic(produced, target)
    check = _self_check(target, card, int(imgsz), int(check_images))
    return record_of(
        target,
        fmt="onnx",
        imgsz=int(imgsz),
        opset=int(opset),
        dynamic=bool(dynamic),
        check=check,
    )


def _self_check(path: Path, card: ModelCard, imgsz: int, limit: int) -> dict:
    """用 onnxruntime 跑几张图，确认文件真能用。跑不通只记录，不中断导出。"""
    try:
        import onnxruntime as ort
    except ImportError:
        return {"ok": False, "images": 0, "note": "没有安装 onnxruntime，跳过自检（uv sync --extra export）"}
    images = sample_images(card, limit)
    if not images:
        return {"ok": False, "images": 0, "note": "数据版本里找不到自检用的图片，跳过自检"}
    try:
        from odplatform.models import yolo_io

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        most = 0
        for image_path in images:
            canvas, letter = yolo_io.letterbox(load_rgb(image_path), imgsz)
            array = _tensor(canvas)
            outputs = session.run(None, {name: array})
            found = yolo_io.decode(outputs[0], list(card.classes), letter, conf=0.25, iou=0.45)
            most = max(most, len(found))
        return {"ok": True, "images": len(images), "note": f"onnxruntime 跑通，最多一张框出 {most} 个目标"}
    except Exception as exc:  # noqa: BLE001 - 自检失败只写进记录
        return {"ok": False, "images": len(images), "note": f"自检没跑通：{exc}"}


def _tensor(image: Image.Image) -> np.ndarray:
    """letterbox 之后转到模型的输入：float32、CHW、除以 255、多一维 batch。"""
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return np.ascontiguousarray(array[None, ...])
