"""焊缝感兴趣区域（ROI）：自动或手动裁出焊缝带。

整张图里有工装、夹具、背景，真正要看的只是那条焊缝。裁出 ROI 有两个好处：
检测只盯着焊缝，区段坐标也更干净——纵向坐标轴是从 ROI 起算的。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from odplatform.common import fileio, paths
from odplatform.common.errors import ConfigError
from odplatform.data.core.model import Box
from odplatform.weld.registry import ROI_STRATEGIES


@dataclass(frozen=True)
class ROI:
    """一块焊缝区域。

    Attributes:
        x: 左上角 x（原图像素）。
        y: 左上角 y。
        width: 宽（像素）。
        height: 高（像素）。
        source: 哪个策略裁出来的，写进分析记录。
    """

    x: float
    y: float
    width: float
    height: float
    source: str = "auto"

    @property
    def x2(self) -> float:
        """右下角 x。"""
        return self.x + self.width

    @property
    def y2(self) -> float:
        """右下角 y。"""
        return self.y + self.height

    @property
    def area(self) -> float:
        """面积（像素²）。"""
        return max(0.0, self.width) * max(0.0, self.height)

    def crop(self, image: Image.Image) -> Image.Image:
        """裁出这块区域。"""
        return image.crop((round(self.x), round(self.y), round(self.x2), round(self.y2)))

    def contains(self, box: Box, *, tolerance: float = 0.0) -> bool:
        """框的中心在不在 ROI 里。"""
        cx, cy = box.center
        return (
            self.x - tolerance <= cx <= self.x2 + tolerance
            and self.y - tolerance <= cy <= self.y2 + tolerance
        )

    def map_box(self, box: Box) -> Box:
        """把整图坐标换算成 ROI 内坐标。"""
        return box.shifted(-self.x, -self.y)

    def to_dict(self) -> dict:
        """写进分析记录（像素坐标 + 来源，谁裁的、裁了多少一看就懂）。"""
        return {
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "source": self.source,
        }


@ROI_STRATEGIES.register("full", description="整张图就是焊缝，不裁")
class FullRoi:
    """不裁。工件已经拍得很紧时用它。"""

    def __init__(self, *, margin: float = 0.0) -> None:
        self.margin = max(0.0, float(margin))

    def detect(self, image: Image.Image) -> ROI:
        """整图。"""
        width, height = image.size
        dx, dy = width * self.margin, height * self.margin
        return ROI(dx, dy, width - 2 * dx, height - 2 * dy, "full")


@ROI_STRATEGIES.register("auto", description="按灰度投影自动找出焊缝带")
class AutoRoi:
    """自动找焊缝带。

    沿焊缝的垂直方向做灰度投影：焊缝比背景暗（或比背景亮），投影曲线里最集中的那段就是焊缝。
    找不到明显的一段时退回画面中间 60%，并把这个决定写进 ROI.source。

    Args:
        margin: 上下各留多少余量（占画面比例）。
        threshold: 判定阈值，取投影峰值到这个比例以上的行/列。
        orientation: 焊缝走向，horizontal 或 vertical。
        min_ratio: 找到的带子至少占画面多少，太小视为没找到。
    """

    def __init__(
        self,
        *,
        margin: float = 0.04,
        threshold: float = 0.35,
        orientation: str = "horizontal",
        min_ratio: float = 0.08,
    ) -> None:
        self.margin = max(0.0, float(margin))
        self.threshold = min(0.95, max(0.05, float(threshold)))
        self.orientation = "vertical" if orientation == "vertical" else "horizontal"
        self.min_ratio = max(0.01, float(min_ratio))

    def detect(self, image: Image.Image) -> ROI:
        """找焊缝带。"""
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        height, width = gray.shape
        profile = gray.mean(axis=1) if self.orientation == "horizontal" else gray.mean(axis=0)
        deviation = np.abs(profile - float(np.median(profile)))
        peak = float(deviation.max()) if deviation.size else 0.0
        span = height if self.orientation == "horizontal" else width
        if peak < 6.0:  # 整张图灰度差不多，说明没有明显的焊缝带
            return self._fallback(width, height, "auto:flat")
        mask = deviation >= peak * self.threshold
        index = np.flatnonzero(mask)
        start, end = int(index[0]), int(index[-1]) + 1
        if (end - start) / span < self.min_ratio:
            return self._fallback(width, height, "auto:thin")
        pad = round(span * self.margin)
        start, end = max(0, start - pad), min(span, end + pad)
        if self.orientation == "horizontal":
            return ROI(0.0, float(start), float(width), float(end - start), "auto")
        return ROI(float(start), 0.0, float(end - start), float(height), "auto")

    def _fallback(self, width: int, height: int, source: str) -> ROI:
        """没找到就取中间 60%。"""
        if self.orientation == "horizontal":
            return ROI(0.0, height * 0.2, float(width), height * 0.6, source)
        return ROI(width * 0.2, 0.0, width * 0.6, float(height), source)


@ROI_STRATEGIES.register("fixed", description="写死的比例框，同一工位固定机位时用")
class FixedRoi:
    """按比例裁。

    Args:
        x: 左边界，占画面宽的比例（0～1）。
        y: 上边界，占画面高的比例。
        width: 宽，占画面宽的比例。
        height: 高，占画面高的比例。
    """

    def __init__(self, *, x: float = 0.0, y: float = 0.2, width: float = 1.0, height: float = 0.6) -> None:
        for name, value in (("x", x), ("y", y), ("width", width), ("height", height)):
            if not 0.0 <= float(value) <= 1.0:
                raise ConfigError(
                    f"weld.roi.params.{name} 要写在 0～1 之间，现在是 {value}",
                    hint="这里写的是占画面的比例，不是像素",
                )
        if float(x) + float(width) > 1.0 + 1e-9 or float(y) + float(height) > 1.0 + 1e-9:
            raise ConfigError(
                "fixed ROI 超出了画面",
                hint=f"x + width 和 y + height 都不能大于 1，现在是 {x}+{width}、{y}+{height}",
            )
        self.x, self.y, self.width, self.height = float(x), float(y), float(width), float(height)

    def detect(self, image: Image.Image) -> ROI:
        """按比例裁。"""
        w, h = image.size
        return ROI(self.x * w, self.y * h, self.width * w, self.height * h, "fixed")


@ROI_STRATEGIES.register("manual", description="每张图一个人工框，放在 data/raw/<数据集>/roi/ 下")
class ManualRoi:
    """读人工框。

    人工框写在 ``data/raw/<数据集>/roi/<图片名>.json``，内容
    ``{"x": 0, "y": 120, "width": 1600, "height": 260}``（像素）。
    没有对应文件时退回自动策略，并在 ROI.source 里写清楚。

    Args:
        dataset: 数据集名，用来找 roi/ 目录。
        fallback: 没有人工框时用哪个策略。
    """

    def __init__(self, *, dataset: str = "weld", fallback: str = "auto") -> None:
        self.dataset = dataset
        self.fallback = fallback

    def detect(self, image: Image.Image, *, sample_id: str = "") -> ROI:
        """先找人工框，没有就退回。"""
        if sample_id:
            path = paths.raw_dir(self.dataset) / "roi" / f"{sample_id.replace('/', '_')}.json"
            if path.is_file():
                data = fileio.read_json(path)
                return ROI(
                    float(data.get("x", 0)),
                    float(data.get("y", 0)),
                    float(data.get("width", image.width)),
                    float(data.get("height", image.height)),
                    "manual",
                )
        strategy = str(self.fallback or "auto")
        params = {"orientation": "horizontal"}
        found = find(image, strategy, params, sample_id=sample_id)
        return ROI(found.x, found.y, found.width, found.height, f"manual:fallback:{found.source}")


def find(
    image: Image.Image,
    strategy: str = "auto",
    params: dict | None = None,
    *,
    sample_id: str = "",
) -> ROI:
    """按名字裁 ROI。

    Args:
        image: 原图。
        strategy: 策略名，必须在 ROI_STRATEGIES 里。
        params: 策略参数，参数名由注册表校验。
        sample_id: 样本身份，manual 策略要靠它找人工框。

    Raises:
        RegistryError: 策略不存在，或者参数写错。
    """
    ROI_STRATEGIES.check_params(strategy, params or {})
    detector = ROI_STRATEGIES.get(strategy)(**(params or {}))
    if isinstance(detector, ManualRoi):
        return detector.detect(image, sample_id=sample_id)
    return detector.detect(image)


def bands(sections: int, *, orientation: str = "horizontal") -> list[dict]:
    """区段边界：把 [0,1] 等分成 sections 段。

    Returns:
        每段 ``{"index", "start", "end"}``，index 从 1 开始给人看。
    """
    count = max(2, int(sections))
    return [
        {"index": i + 1, "start": round(i / count, 4), "end": round((i + 1) / count, 4)}
        for i in range(count)
    ]


__all__ = ["ROI", "AutoRoi", "FixedRoi", "FullRoi", "ManualRoi", "bands", "find"]
