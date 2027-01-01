"""预处理：对比度增强、去噪、锐化。

每一步都是“进一张图、出一张图”的纯函数，按配置里的顺序串起来。
焊缝图普遍偏暗、反光强，气孔和飞溅在小图上很容易糊成一片，所以这几步是必要的。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from odplatform.common.errors import ConfigError
from odplatform.weld.registry import TRANSFORMS


@TRANSFORMS.register("clahe", description="限制对比度自适应直方图均衡（分块，抑制反光过曝）")
class Clahe:
    """分块直方图均衡。

    Args:
        clip: 每块直方图的截断倍数，越大对比越强，过大会放大噪点。
        grid: 分几块，默认 8×8。

    实现说明：只对亮度通道做，彩色信息不动；块与块之间不做插值，边界处可能出现轻微跳变。
    """

    def __init__(self, *, clip: float = 2.5, grid: int = 8) -> None:
        self.clip = max(1.0, float(clip))
        self.grid = max(2, int(grid))

    def apply(self, image: Image.Image) -> Image.Image:
        """处理一张图。"""
        rgb = image.convert("RGB")
        light, a, b = rgb.convert("YCbCr").split()
        array = np.asarray(light, dtype=np.float32)
        height, width = array.shape
        rows = np.linspace(0, height, self.grid + 1).astype(int)
        cols = np.linspace(0, width, self.grid + 1).astype(int)
        result = array.copy()
        for r in range(self.grid):
            for c in range(self.grid):
                block = array[rows[r] : rows[r + 1], cols[c] : cols[c + 1]]
                if block.size == 0:
                    continue
                result[rows[r] : rows[r + 1], cols[c] : cols[c + 1]] = _equalize(block, self.clip)
        merged = Image.merge("YCbCr", (Image.fromarray(result.clip(0, 255).astype(np.uint8)), a, b))
        return merged.convert("RGB")


def _equalize(block: np.ndarray, clip: float) -> np.ndarray:
    """一小块的直方图均衡，直方图先按 clip 截断。"""
    values = block.astype(np.uint8).ravel()
    hist = np.bincount(values, minlength=256).astype(np.float32)
    limit = max(1.0, clip * values.size / 256)
    hist = np.minimum(hist, limit)
    table = np.cumsum(hist)
    if table[-1] <= 0:
        return block
    table = table / table[-1] * 255
    return table[block.astype(np.uint8)]


@TRANSFORMS.register("denoise", description="中值滤波去噪，去掉焊渣和反光噪点")
class Denoise:
    """中值滤波。

    Args:
        k: 核大小，必须是 3、5、7 这类奇数。
    """

    def __init__(self, *, k: int = 3) -> None:
        self.k = max(3, int(k) | 1)

    def apply(self, image: Image.Image) -> Image.Image:
        """处理一张图。"""
        return image.convert("RGB").filter(ImageFilter.MedianFilter(size=self.k))


@TRANSFORMS.register("sharpen", description="锐化边缘，让细裂纹显出来")
class Sharpen:
    """反锐化掩模。

    Args:
        percent: 锐化强度（百分比）。
        threshold: 差异小于它的地方不动，避免放大噪点。
    """

    def __init__(self, *, percent: int = 150, threshold: int = 3) -> None:
        self.percent = max(0, int(percent))
        self.threshold = max(0, int(threshold))

    def apply(self, image: Image.Image) -> Image.Image:
        """处理一张图。"""
        return image.convert("RGB").filter(
            ImageFilter.UnsharpMask(radius=2, percent=self.percent, threshold=self.threshold)
        )


@TRANSFORMS.register("gamma", description="伽马校正：整体偏暗时提亮")
class Gamma:
    """伽马校正。

    Args:
        gamma: 小于 1 提亮，大于 1 压暗。
    """

    def __init__(self, *, gamma: float = 0.9) -> None:
        self.gamma = min(3.0, max(0.2, float(gamma)))

    def apply(self, image: Image.Image) -> Image.Image:
        """处理一张图。"""
        table = [min(255, int(255 * (i / 255) ** self.gamma)) for i in range(256)]
        return image.convert("RGB").point(table * 3)


@TRANSFORMS.register("resize", description="缩放到固定尺寸（只写一边就按比例）")
class Resize:
    """缩放。

    Args:
        width: 目标宽，0 表示按 height 推。
        height: 目标高，0 表示按 width 推。
    """

    def __init__(self, *, width: int = 0, height: int = 0) -> None:
        if width <= 0 and height <= 0:
            raise ConfigError(
                "resize 至少要写 width 或 height 一个",
                hint="例如 params: {width: 1280}，高度按比例算",
            )
        self.width, self.height = int(width), int(height)

    def apply(self, image: Image.Image) -> Image.Image:
        """处理一张图。"""
        rgb = image.convert("RGB")
        if self.width and self.height:
            return rgb.resize((self.width, self.height), Image.Resampling.BILINEAR)
        if self.width:
            ratio = self.width / rgb.width
            return rgb.resize((self.width, round(rgb.height * ratio)), Image.Resampling.BILINEAR)
        ratio = self.height / rgb.height
        return rgb.resize((round(rgb.width * ratio), self.height), Image.Resampling.BILINEAR)


def apply_chain(image: Image.Image, steps: Sequence[tuple[str, dict]]) -> Image.Image:
    """按配置顺序执行预处理链。

    Args:
        image: 输入图（不会被改动）。
        steps: （类型，参数）列表，来自 DatasetConfig.preprocess()。

    Raises:
        ConfigError: 某一步没法构造，提示里写清是第几步、缺什么参数。
    """
    result = image
    for index, (kind, params) in enumerate(steps, start=1):
        try:
            step = TRANSFORMS.get(kind)(**params)
        except ConfigError:
            raise
        except TypeError as exc:
            raise ConfigError(
                f"weld.preprocess 第 {index} 步（{kind}）的参数不对：{exc}",
                hint="写错的参数名会提示相近的写法，去掉多余的那个就行",
            ) from None
        result = step.apply(result)
    return result


def to_gray(image: Image.Image) -> Image.Image:
    """转灰度，保留为三通道（下游绘制仍然按 RGB 处理）。"""
    return ImageOps.grayscale(image).convert("RGB")
