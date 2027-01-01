"""演示预测器：按图像内容找暗斑，不用显卡，同一张图永远给同一个结果。

做法是几个固定步骤，没有任何随机数、没有权重、没有网络：

1. 缩到宽 320 的灰度图，按原图与分析图的尺寸比把坐标换算回去；
2. 用 32 级直方图的均值减去 1.2 倍标准差当阈值（限制在 40～120），比阈值暗的就是暗区；
3. 在暗区里按行程找 4 邻域连通块，只留面积占 0.02%～5% 的，最多 6 个；
4. 按形状分派类别：细长的算裂纹，又小又圆的算飞溅，其余算气孔；
5. 置信度用“比阈值暗多少”和“块填满外框的程度”算，限制在 0.30～0.95。

**它只是把评估、推理、界面这条链路走通用的：框出来的东西不是真的缺陷结论。**
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from odplatform.data.core.model import Box
from odplatform.models.card import ModelCard
from odplatform.models.prediction import Detection
from odplatform.models.predictor import PREDICTORS
from odplatform.models.predictors.loader import read

#: 分析用图的宽。够小才快，又够粗看出斑块；640 时 2～3 像素的小飞溅还留得住。
WIDTH = 640

#: 连通块面积占全图的比例区间：更小的当噪声，更大的当背景。
MIN_RATIO = 0.00002
MAX_RATIO = 0.05

#: 比这还小的算飞溅；气孔比它大，裂纹则按长宽比走。
SPATTER_RATIO = 0.00016

#: 长边比短边超过这个倍数就算细长（裂纹）。
ELONGATED = 2.5

#: 一张图最多给几个框。
MAX_BOXES = 6

#: 置信度的下限和上限。
FLOOR = 0.30
CEILING = 0.95


@dataclass
class Component:
    """一个暗色连通块，坐标是分析尺度上的像素（闭区间）。

    Attributes:
        x0: 左边界。
        y0: 上边界。
        x1: 右边界（含）。
        y1: 下边界（含）。
        area: 像素个数。
        mass: 这些像素的灰度值之和，用来算“有多暗”。
    """

    x0: int
    y0: int
    x1: int
    y1: int
    area: int
    mass: float

    @property
    def box(self) -> Box:
        """外框，闭区间换算成 Box 用的半开坐标。"""
        return Box(float(self.x0), float(self.y0), float(self.x1 + 1), float(self.y1 + 1))


@PREDICTORS.register("demo", description="演示预测器：按图像内容找暗斑，不用显卡，结果可复现")
class DemoPredictor:
    """按图像内容找暗斑的演示预测器。

    Args:
        card: 模型说明，只用来取类别表和类别编号顺序。
        conf: 置信度下限，低于它的框直接丢掉。
        iou: NMS 的 IoU 阈值。这里找出来的连通块本来就不重叠，收下备用。
        imgsz: 输入尺寸。演示预测器按固定宽度分析，这个值不影响结果。
        device: 设备。演示预测器只用 CPU，这个值不影响结果。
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
        self.card = card
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.classes = list(card.classes)

    def predict(self, images: Sequence[Path | Image.Image]) -> list[list[Detection]]:
        """对一批图各预测一次；同一张图多次调用结果完全一致。"""
        return [self._one(item) for item in images]

    def _one(self, item: Path | Image.Image) -> list[Detection]:
        """一张图的全部步骤。"""
        image = read(item)
        width, height = image.size
        if width <= 0 or height <= 0:
            return []
        small_height = max(1, round(height * WIDTH / width))
        gray = image.convert("L").resize((WIDTH, small_height), Image.BILINEAR)
        pixels = np.asarray(gray, dtype=np.uint8)
        threshold = _threshold(pixels)
        scale_x = width / WIDTH
        scale_y = height / small_height
        total = pixels.size

        candidates: list[tuple[float, Component]] = []
        for part in _components(pixels < threshold, pixels):
            ratio = part.area / total
            if MIN_RATIO <= ratio <= MAX_RATIO:
                candidates.append((ratio, part))
        # 同一张图里连通块的发现顺序是固定的，排序键里带上坐标，结果就完全确定
        candidates.sort(key=lambda item: (-item[1].area, item[1].y0, item[1].x0))

        found: list[Detection] = []
        for ratio, part in candidates[:MAX_BOXES]:
            mean = part.mass / max(part.area, 1)
            depth = max(0.0, (threshold - mean) / max(threshold, 1.0))
            fill = part.area / max(part.box.area, 1.0)
            confidence = _confidence(depth, fill)
            if confidence < self.conf:
                continue
            found.append(
                Detection(
                    cls=self._classify(part.box, ratio),
                    conf=confidence,
                    box=Box(
                        part.x0 * scale_x,
                        part.y0 * scale_y,
                        (part.x1 + 1) * scale_x,
                        (part.y1 + 1) * scale_y,
                    ).clip(width, height),
                )
            )
        found.sort(key=lambda det: (-det.conf, det.box.y1, det.box.x1))
        return found

    def _classify(self, box: Box, ratio: float) -> str:
        """按长宽比和面积占比分派类别；类别表里没有的名字落到第一个类别。"""
        long_side = max(box.width, box.height)
        short_side = max(1.0, min(box.width, box.height))
        elongation = long_side / short_side
        if elongation > ELONGATED:
            name = "crack"
        elif ratio < SPATTER_RATIO:
            name = "spatter"
        else:
            name = "porosity"
        if name in self.classes:
            return name
        return self.classes[0] if self.classes else name


def _threshold(pixels: np.ndarray) -> float:
    """多暗算暗区：32 级直方图的均值减去 1.2 倍标准差，限制在 40～120。"""
    counts = np.bincount((pixels.reshape(-1) >> 3).astype(np.int64), minlength=32).astype(np.float64)
    centers = (np.arange(32, dtype=np.float64) + 0.5) * 8.0
    total = float(counts.sum()) or 1.0
    mean = float((counts * centers).sum() / total)
    spread = float(np.sqrt(max(0.0, float((counts * (centers - mean) ** 2).sum()) / total)))
    return min(120.0, max(40.0, mean - 1.2 * spread))


def _confidence(depth: float, fill: float) -> float:
    """置信度：暗得越多、形状越规整，分越高，限制在 0.30～0.95。"""
    score = FLOOR + 0.45 * min(1.0, max(0.0, depth) / 0.45) + 0.20 * min(1.0, max(0.0, fill))
    return round(min(CEILING, max(FLOOR, score)), 4)


def _components(mask: np.ndarray, pixels: np.ndarray) -> list[Component]:
    """按行程找 4 邻域连通块，只依赖 numpy，不依赖 scipy。

    每一行先切成若干段连续的暗像素（行程），再把相邻两行里重叠的行程并起来，
    合并用并查集：行程数远少于像素数，几十毫秒就能跑完一张图。
    """
    runs: list[tuple[int, int, int]] = []
    masses: list[float] = []
    parent: list[int] = []

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        one, other = find(left), find(right)
        if one != other:
            parent[max(one, other)] = min(one, other)

    above: list[int] = []
    for y in range(mask.shape[0]):
        current: list[int] = []
        for x0, x1 in _spans(np.flatnonzero(mask[y])):
            index = len(runs)
            runs.append((y, x0, x1))
            masses.append(float(pixels[y, x0 : x1 + 1].sum()))
            parent.append(index)
            current.append(index)
            for other in above:
                _, ox0, ox1 = runs[other]
                if ox0 <= x1 and x0 <= ox1:
                    union(index, other)
        above = current

    groups: dict[int, list[int]] = {}
    for index in range(len(runs)):
        groups.setdefault(find(index), []).append(index)

    parts: list[Component] = []
    for members in groups.values():
        rows = [runs[index][0] for index in members]
        parts.append(
            Component(
                x0=min(runs[index][1] for index in members),
                y0=min(rows),
                x1=max(runs[index][2] for index in members),
                y1=max(rows),
                area=sum(runs[index][2] - runs[index][1] + 1 for index in members),
                mass=sum(masses[index] for index in members),
            )
        )
    return parts


def _spans(indexes: np.ndarray) -> list[tuple[int, int]]:
    """一串递增的列号切成连续段，返回每段的（起点，终点），两端都含。"""
    if indexes.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indexes) > 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [indexes.size - 1]))
    return [
        (int(indexes[start]), int(indexes[end]))
        for start, end in zip(starts, ends, strict=True)
    ]
