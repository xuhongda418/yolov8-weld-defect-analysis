"""预测器实现：demo、yolo、onnx、tensorrt。

导入这个包就等于把四个预测器登记进 ``models.PREDICTORS``，
``predictor.build`` 才能按名字找到它们。``load()`` 只是给“显式登记”的写法留一个入口，
重复调用没有副作用。

预测器的输入既可以是图片路径（评估要按路径回读原图），也可以是已经解码好的图
（推理流水线里帧已经在内存里，没必要再写盘读一次）。``loader.read()`` 把这两种情况统一掉。
"""

from __future__ import annotations

from odplatform.models.predictors import demo
from odplatform.models.predictors import onnx as onnx_predictor
from odplatform.models.predictors import tensorrt as tensorrt_predictor
from odplatform.models.predictors import yolo as yolo_predictor
from odplatform.models.predictors.loader import read


def load() -> None:
    """确认四个预测器都登记好了（导入本包时已经做过，这里是幂等的入口）。"""
    return None


__all__ = ["demo", "load", "onnx_predictor", "read", "tensorrt_predictor", "yolo_predictor"]
