"""模型导出：把训练好的权重换成 onnx 或 tensorrt 引擎。

导入这个包就等于把两个导出器登记进 ``EXPORTERS``；导出文件、导出记录与摘要的写法
统一由 ``exporter.export`` 负责，具体后端只关心“怎么换文件”。
"""

from __future__ import annotations

from odplatform.models.exporters import onnx, tensorrt  # noqa: F401
from odplatform.models.exporters.exporter import (
    EXPORT_DIR,
    EXPORTERS,
    export,
    export_path,
    load,
    record_of,
    run_dir,
    sample_images,
)

__all__ = [
    "EXPORT_DIR",
    "EXPORTERS",
    "export",
    "export_path",
    "load",
    "onnx",
    "record_of",
    "run_dir",
    "sample_images",
    "tensorrt",
]
