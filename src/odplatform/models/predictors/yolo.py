"""Ultralytics 预测器：加载 ``best.pt`` 真实推理。

前后处理还是走 ``yolo_io``：先 letterbox，再把框架给的框按同一份记录算回原图。
框架自己的 NMS 用我们给的 conf 和 iou，所以三个后端在同样阈值下比得起来。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from odplatform.common import paths
from odplatform.common.errors import ConfigError, RegistryError
from odplatform.models.predictors.loader import read
from odplatform.data.core.model import Box
from odplatform.models import yolo_io
from odplatform.models.card import ModelCard
from odplatform.models.prediction import Detection
from odplatform.models.predictor import PREDICTORS


@PREDICTORS.register(
    "yolo",
    description="Ultralytics YOLOv8：加载 best.pt 真实推理",
    requires="ultralytics",
    extra="infer",
)
class YoloPredictor:
    """用 ultralytics 加载训练出来的权重。

    Args:
        card: 模型说明，权重路径和类别表都从它来。
        conf: 置信度下限。
        iou: NMS 的 IoU 阈值。
        imgsz: 推理输入尺寸。
        device: 例如 cpu、0；空字符串表示让框架自己选。

    Raises:
        RegistryError: 没有安装 ultralytics。
        ConfigError: 权重文件不在了。
    """

    def __init__(
        self,
        card: ModelCard,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str = "",
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RegistryError(
                "预测器 yolo 需要 ultralytics，当前环境没有安装",
                hint="uv sync --extra infer",
            ) from exc
        weight = card.weight_path()
        if not weight.is_file():
            raise ConfigError(
                f"找不到权重文件：{paths.display(weight)}",
                hint="权重可能被删了；重新训练一次，或者把 best.pt 放回原处",
            )
        self.card = card
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.classes = list(card.classes)
        self.model = YOLO(str(weight))

    def predict(self, images: Sequence[Any]) -> list[list[Detection]]:
        """对一批图各预测一次。"""
        results: list[list[Detection]] = []
        for item in images:
            canvas, letter = yolo_io.letterbox(read(item), self.imgsz)
            array = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
            options: dict = {"verbose": False, "conf": self.conf, "iou": self.iou}
            if self.device:
                options["device"] = self.device
            output = self.model.predict(
                source=np.ascontiguousarray(array), imgsz=self.imgsz, **options
            )
            results.append(self._collect(output[0], letter))
        return results

    def _collect(self, result, letter: yolo_io.Letterbox) -> list[Detection]:
        """把框架的结果算回原图。框是在 letterbox 之后的输入坐标上给的。"""
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        names = getattr(result, "names", None) or {}
        found: list[Detection] = []
        for row in boxes:
            coords = [float(value) for value in row.xyxy[0].tolist()]
            index = int(row.cls[0])
            box = yolo_io.restore(Box(*coords), letter)
            if box.width < 1 or box.height < 1:
                continue
            name = (
                self.classes[index]
                if 0 <= index < len(self.classes)
                else str(names.get(index, index))
            )
            found.append(Detection(cls=name, conf=round(float(row.conf[0]), 4), box=box))
        found.sort(key=lambda det: -det.conf)
        return found
