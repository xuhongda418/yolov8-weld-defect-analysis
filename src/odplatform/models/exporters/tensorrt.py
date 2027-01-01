"""TensorRT 导出：需要 NVIDIA 显卡和 CUDA，环境不符就直接说清楚。

引擎只能在导出它的那台机器（同一代显卡、同一个 TensorRT 版本）上用，
所以这里把 GPU 型号和 TensorRT 版本一起记进导出记录，换机器时能对上号。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.common import fileio, paths
from odplatform.common.errors import ConfigError, OdpError
from odplatform.models import gpu
from odplatform.models.card import ModelCard
from odplatform.models.exporters.exporter import EXPORTERS, record_of


@EXPORTERS.register(
    "tensorrt",
    description="TensorRT 引擎：需要 NVIDIA 显卡与 CUDA",
    requires="ultralytics",
    extra="train",
)
def export_tensorrt(
    card: ModelCard,
    out_dir: Path,
    *,
    imgsz: int = 640,
    opset: int = 17,
    dynamic: bool = False,
    check_images: int = 20,
) -> dict:
    """把最好的权重导出成 ``exports/model.engine``。

    Args:
        card: 模型说明。
        out_dir: 导出目录（训练运行目录下的 exports/）。
        imgsz: 导出用的输入尺寸。
        opset: ONNX 的 opset 版本，TensorRT 导出不使用，留在这里是为了导出器签名一致。
        dynamic: 导出动态尺寸的引擎（不吃香，推理会慢一点）。
        check_images: 自检用几张图；引擎的自检只能在 NVIDIA 机器上做，这里不跑。

    Returns:
        一条导出记录，带 GPU 型号与 TensorRT 版本。

    Raises:
        OdpError: 没有 NVIDIA 显卡、没装 TensorRT，或者导出失败。
        ConfigError: 权重文件不在了。
    """
    del check_images  # 引擎自检要靠显卡，导出这一步只保证文件出来
    if not gpu.available():
        raise OdpError(
            "没有可用的 NVIDIA 显卡，导不出 TensorRT 引擎",
            hint="在带 NVIDIA 显卡和 CUDA 的机器上执行；只想换个后端就用 --format onnx",
        )
    try:
        import tensorrt
    except ImportError as exc:
        raise OdpError(
            "这台机器上没有 TensorRT",
            hint="先装 CUDA 版 TensorRT（pip install tensorrt），或者改用 --format onnx",
        ) from exc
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
            "导出 TensorRT 引擎需要 ultralytics，当前环境没有安装",
            hint="uv sync --extra train，然后再执行一次导出",
        ) from exc

    target = out_dir / "model.engine"
    try:
        produced = Path(
            str(
                YOLO(str(weight)).export(
                    format="engine",
                    imgsz=int(imgsz),
                    half=False,
                    dynamic=bool(dynamic),
                    device=0,
                )
            )
        )
    except Exception as exc:  # noqa: BLE001 - 框架的异常都要变成一条能照做的提示
        raise OdpError(
            f"导出 TensorRT 引擎失败：{exc}",
            hint="确认 CUDA、显卡驱动、TensorRT 三者版本对得上；先导 onnx 再手动转引擎也常见",
        ) from exc
    if not produced.is_file():
        raise OdpError(
            "ultralytics 说导出成功了，但没有找到 .engine 文件",
            hint=f"看导出目录里有什么：{paths.display(produced.parent)}",
        )
    fileio.copy_atomic(produced, target)
    version = getattr(tensorrt, "__version__", "")
    return record_of(
        target,
        fmt="tensorrt",
        imgsz=int(imgsz),
        dynamic=bool(dynamic),
        device=gpu.describe(),
        tensorrt=str(version),
        check={
            "ok": False,
            "images": 0,
            "note": "引擎的自检要在 NVIDIA 显卡上跑；换机器之后先跑一次 odp model bench 确认",
        },
    )
