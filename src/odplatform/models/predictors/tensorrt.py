"""TensorRT 预测器：加载 ``exports/model.engine``，只在 NVIDIA 显卡上能用。

引擎文件绑定了导出时的显卡代数和 TensorRT 版本，换台机器往往得重新导一次。
这里只支持固定尺寸的引擎（导出时不要带 --dynamic）：动态尺寸要在每次推理前设定形状，
路径完全不一样，写在这里只会变成没人验证得过的代码，所以直接给一条能照做的提示。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from odplatform.common import paths
from odplatform.common.errors import ConfigError, OdpError, RegistryError
from odplatform.models.predictors.loader import read
from odplatform.models import yolo_io
from odplatform.models.card import ModelCard
from odplatform.models.exporters.exporter import export_path
from odplatform.models.prediction import Detection
from odplatform.models.predictor import PREDICTORS


@PREDICTORS.register(
    "tensorrt",
    description="TensorRT：加载 .engine 推理，需要 NVIDIA 显卡",
    requires="tensorrt",
    extra="train",
)
class TensorRtPredictor:
    """用 TensorRT 引擎推理。

    Args:
        card: 模型说明，导出记录和类别表都从它来。
        conf: 置信度下限。
        iou: NMS 的 IoU 阈值。
        imgsz: 推理输入尺寸，要和导出引擎时的一致。
        device: 显卡编号，例如 0；留空表示 0。

    Raises:
        RegistryError: 没装 tensorrt 或者 pycuda。
        NotFoundError: 这个模型还没导出过 TensorRT 引擎。
        ConfigError: 记录里的引擎文件不在了，或者引擎读不进来。
        OdpError: 引擎是动态尺寸，或者这台机器跑不了。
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
            import tensorrt as trt
        except ImportError as exc:
            raise RegistryError(
                "预测器 tensorrt 需要 tensorrt，当前环境没有安装",
                hint="在带 NVIDIA 显卡的机器上 uv sync --extra train，或者改用 --backend onnx",
            ) from exc
        try:
            import pycuda.autoinit  # noqa: F401 - 导入即初始化显卡上下文
            import pycuda.driver as cuda
        except ImportError as exc:
            raise RegistryError(
                "tensorrt 推理还需要 pycuda 来分配显存",
                hint="pip install pycuda；或者改用 --backend onnx",
            ) from exc
        self.cuda = cuda
        self.trt = trt
        path = export_path(card, "tensorrt")
        try:
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            engine = runtime.deserialize_cuda_engine(path.read_bytes())
        except Exception as exc:  # noqa: BLE001 - 引擎坏了的说法很多，统一成一条提示
            raise ConfigError(
                f"引擎读不进来：{paths.display(path)}（{exc}）",
                hint="重新导出一次：odp model export 模型 --format tensorrt",
            ) from exc
        if engine is None:
            raise ConfigError(
                f"引擎读不进来：{paths.display(path)}",
                hint="引擎和这台机器的显卡或 TensorRT 版本对不上，重新导出一次",
            )
        if not hasattr(engine, "num_bindings"):
            raise OdpError(
                "这个 TensorRT 版本的引擎接口和本平台不兼容",
                hint="改用 --backend onnx 推理；或者装 TensorRT 8.x",
            )
        self.engine = engine
        self.context = engine.create_execution_context()
        self.card = card
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device or "0"
        self.classes = list(card.classes)

    def predict(self, images: Sequence[Path]) -> list[list[Detection]]:
        """对一批图各预测一次。"""
        results: list[list[Detection]] = []
        for path in images:
            canvas, letter = yolo_io.letterbox(read(path), self.imgsz)
            array = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None, ...] / 255.0
            output = self._run(np.ascontiguousarray(array))
            results.append(
                yolo_io.decode(output, self.classes, letter, conf=self.conf, iou=self.iou)
            )
        return results

    def _run(self, array: np.ndarray) -> np.ndarray:
        """跑一次前向。每次重新分配显存，慢一点但不会漏释放。"""
        cuda = self.cuda
        engine, context = self.engine, self.context
        bindings: list[int] = []
        buffers: list[tuple[np.ndarray, Any]] = []
        shapes: dict[int, tuple[int, ...]] = {}
        for index in range(engine.num_bindings):
            shape = tuple(int(size) for size in context.get_binding_shape(index))
            if any(size < 0 for size in shape):
                raise OdpError(
                    "这个引擎是动态尺寸的，本平台只支持固定尺寸引擎",
                    hint="不带 --dynamic 重新导出一次，然后用 odp model bench 确认能跑",
                )
            dtype = self.trt.nptype(engine.get_binding_dtype(index))
            host = np.zeros(int(np.prod(shape)), dtype=dtype)
            device = cuda.mem_alloc(host.nbytes)
            bindings.append(int(device))
            buffers.append((host, device))
            shapes[index] = shape
            if engine.binding_is_input(index):
                if array.size != host.size:
                    raise OdpError(
                        f"引擎要 {host.size} 个输入数，这张图给了 {array.size} 个",
                        hint="推理尺寸要和导出引擎时的一致：用 model.json 里记的 imgsz",
                    )
                host[:] = array.reshape(-1)
        context.execute_v2(bindings=bindings)
        for index in range(engine.num_bindings):
            if engine.binding_is_input(index):
                continue
            host, device = buffers[index]
            cuda.memcpy_dtoh(host, device)
            return host.reshape(shapes[index])
        raise OdpError(
            "引擎里没有输出层",
            hint="重新导出一次；导出失败的引擎会只留下输入层",
        )
