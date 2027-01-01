"""ONNX Runtime 预测器：用 ``exports/model.onnx`` 推理，不依赖 ultralytics。

导出文件从 ``model.json`` 的 ``exports`` 里找该后端最近一次记录，
所以“这个模型到底在跑哪个文件”永远有据可查，不用自己猜路径。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from odplatform.common.errors import RegistryError
from odplatform.models import yolo_io
from odplatform.models.card import ModelCard
from odplatform.models.exporters.exporter import export_path
from odplatform.models.prediction import Detection
from odplatform.models.predictor import PREDICTORS
from odplatform.models.predictors.loader import read


@PREDICTORS.register(
    "onnx",
    description="ONNX Runtime：用导出好的 onnx 推理",
    requires="onnxruntime",
    extra="export",
)
class OnnxPredictor:
    """用 onnxruntime 跑导出的 onnx 文件。

    Args:
        card: 模型说明，导出记录和类别表都从它来。
        conf: 置信度下限。
        iou: NMS 的 IoU 阈值。
        imgsz: 推理输入尺寸，要和导出时的一致。
        device: 写 cpu 用 CPU；写别的值且装了 CUDA 版 onnxruntime 时用显卡。

    Raises:
        RegistryError: 没有安装 onnxruntime。
        NotFoundError: 这个模型还没导出过 onnx。
        ConfigError: 记录里的 onnx 文件不在了。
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
            import onnxruntime as ort
        except ImportError as exc:
            raise RegistryError(
                "预测器 onnx 需要 onnxruntime，当前环境没有安装",
                hint="uv sync --extra export",
            ) from exc
        path = export_path(card, "onnx")
        providers = ["CPUExecutionProvider"]
        if device and device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.card = card
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.classes = list(card.classes)

    def predict(self, images: Sequence[Any]) -> list[list[Detection]]:
        """对一批图各预测一次。"""
        results: list[list[Detection]] = []
        for path in images:
            canvas, letter = yolo_io.letterbox(read(path), self.imgsz)
            array = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
            outputs = self.session.run(None, {self.input_name: np.ascontiguousarray(array)})
            results.append(
                yolo_io.decode(
                    outputs[0],
                    self.classes,
                    letter,
                    conf=self.conf,
                    iou=self.iou,
                )
            )
        return results
