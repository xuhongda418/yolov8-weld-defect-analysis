"""YOLO 的前后处理：letterbox、输出解码、NMS。

三个后端（ultralytics、onnx、tensorrt）共用这里的换算，模型只认方图，所以：
先等比缩放、居中补灰边，把缩放比例和灰边宽度记在 ``Letterbox`` 里；
输出再按同一份记录算回原图，裁掉出界的一半，得到的一定是原图上的像素坐标。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from odplatform.common.errors import ConfigError
from odplatform.data.core.model import Box
from odplatform.models.prediction import Detection

#: letterbox 的填充色，和 ultralytics 一致，换成别的颜色会影响推理结果。
PAD = (114, 114, 114)


@dataclass(frozen=True)
class Letterbox:
    """一次 letterbox 的换算记录。

    Attributes:
        left: 灰边在左边的宽度（模型输入像素）。
        top: 灰边在上边的高度（模型输入像素）。
        gain: 原图到模型输入的缩放比例。
        width: 原图的宽。
        height: 原图的高。
    """

    left: float
    top: float
    gain: float
    width: int
    height: int


def letterbox(
    image: Image.Image,
    size: int,
    *,
    color: tuple[int, int, int] = PAD,
) -> tuple[Image.Image, Letterbox]:
    """等比缩放并居中补边，得到 ``size × size`` 的方图。

    Args:
        image: 原图。
        size: 模型输入边长。
        color: 填充色。

    Returns:
        （方图，换算记录）。方图是新建的 RGB 图，原图不会被改动。

    Raises:
        ConfigError: 图片尺寸是 0。
    """
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ConfigError("图片尺寸是 0，没法做 letterbox", hint="把这张坏图挑出去再跑")
    gain = min(size / width, size / height)
    new_width = max(1, round(width * gain))
    new_height = max(1, round(height * gain))
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas = Image.new("RGB", (size, size), color)
    canvas.paste(image.convert("RGB").resize((new_width, new_height), Image.BILINEAR), (left, top))
    return canvas, Letterbox(float(left), float(top), float(gain), int(width), int(height))


def restore(box: Box, letter: Letterbox) -> Box:
    """把模型输入上的框算回原图，并裁到图片范围内。"""
    gain = letter.gain or 1.0
    return Box(
        (box.x1 - letter.left) / gain,
        (box.y1 - letter.top) / gain,
        (box.x2 - letter.left) / gain,
        (box.y2 - letter.top) / gain,
    ).clip(letter.width, letter.height)


def nms(boxes: Sequence[Box], scores: Sequence[float], iou: float) -> list[int]:
    """贪心 NMS：按分数从高到低留框，和已留的框 IoU 超过阈值就丢。

    Args:
        boxes: 候选框。
        scores: 每个框的分数，和 ``boxes`` 一一对应。
        iou: IoU 阈值。

    Returns:
        留下来的下标，按分数从高到低。
    """
    order = sorted(range(len(boxes)), key=lambda index: -float(scores[index]))
    keep: list[int] = []
    for index in order:
        if all(boxes[index].iou(boxes[other]) <= iou for other in keep):
            keep.append(index)
    return keep


def decode(
    output: np.ndarray,
    classes: list[str],
    letter: Letterbox,
    *,
    conf: float,
    iou: float,
    max_det: int = 300,
) -> list[Detection]:
    """把一次前向的输出解成检测结果。

    约定输出是 YOLOv8 的传统形状 ``(4 + 类别数, N)``：前四行是 cx、cy、w、h，
    后面每一行是一个类别在全部候选点上的分数。``(N, 4 + 类别数)`` 的写法也认，
    多一维 batch 时取第 0 张。

    Args:
        output: 模型输出数组。
        classes: 类别表，顺序就是输出里类别的顺序。
        letter: 这张图做 letterbox 时的换算记录。
        conf: 置信度下限，先按它过滤。
        iou: 同一类别里做 NMS 的 IoU 阈值。
        max_det: 一张图最多留几个框。

    Returns:
        检测结果，按置信度从高到低，坐标已经算回原图。

    Raises:
        ConfigError: 输出形状和类别数对不上。
    """
    array = np.asarray(output, dtype=np.float32)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise ConfigError(
            f"模型输出是 {array.ndim} 维，认不出来",
            hint="检测模型的输出应当是 (4 + 类别数, N)；确认导出的是检测而不是分割模型",
        )
    count = len(classes)
    if not count:
        raise ConfigError("类别表是空的，解不出类别", hint="把 model.json 里的 classes 补全")
    if array.shape[0] != 4 + count and array.shape[1] == 4 + count:
        array = array.T
    if array.shape[0] != 4 + count:
        raise ConfigError(
            f"模型输出有 {array.shape[0]} 行，和 {count} 个类别对不上",
            hint="换回训练时用的类别表；导出的模型和 model.json 里的 classes 必须一致",
        )

    moves = array[:4]
    scores = array[4:]
    picked = scores.max(axis=0)
    labels = scores.argmax(axis=0)
    keep = np.flatnonzero(picked >= conf)
    if keep.size == 0:
        return []

    candidates: list[tuple[Box, float, int]] = []
    for column in keep:
        cx, cy, width, height = (float(value) for value in moves[:, column])
        box = Box(cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
        candidates.append((box, float(picked[column]), int(labels[column])))

    detections: list[Detection] = []
    for index in sorted({item[2] for item in candidates}):
        same = [i for i, item in enumerate(candidates) if item[2] == index]
        boxes = [candidates[i][0] for i in same]
        points = [candidates[i][1] for i in same]
        name = classes[index] if 0 <= index < count else classes[0]
        for kept in nms(boxes, points, iou):
            source = same[kept]
            box = restore(candidates[source][0], letter)
            if box.width < 1 or box.height < 1:
                continue
            detections.append(
                Detection(cls=name, conf=round(candidates[source][1], 4), box=box)
            )
    detections.sort(key=lambda det: -det.conf)
    return detections[:max_det]
