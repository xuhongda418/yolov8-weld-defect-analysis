"""像素与实际物理尺寸的换算。

图纸上给的是毫米，图上量出来的是像素。这里只做一件事：把像素换算成毫米，
所有用到面积、长度、密度的地方都从这里取，别处不许自己乘。
"""

from __future__ import annotations

from dataclasses import dataclass

from odplatform.common.errors import ConfigError


@dataclass(frozen=True)
class Scale:
    """像素与毫米的比例。

    Attributes:
        mm_per_px: 一个像素对应多少毫米。
        note: 这次标定的依据，写进报告（例如“棋盘格 20 mm / 400 px”）。
    """

    mm_per_px: float
    note: str = ""

    def __post_init__(self) -> None:
        if self.mm_per_px <= 0:
            raise ConfigError(
                f"mm_per_px 必须是正数，现在是 {self.mm_per_px}",
                hint="量一个已知尺寸的标定块：毫米数 ÷ 像素数",
            )

    def length(self, px: float) -> float:
        """长度：像素 → 毫米。"""
        return px * self.mm_per_px

    def area(self, px2: float) -> float:
        """面积：像素² → 毫米²。"""
        return px2 * self.mm_per_px * self.mm_per_px

    def density(self, count: int, length_mm: float) -> float:
        """缺陷密度：每米几个。长度为 0 时返回 0。"""
        return count / (length_mm / 1000) if length_mm > 0 else 0.0

    def to_dict(self) -> dict:
        """写进分析结果。"""
        return {"mm_per_px": round(self.mm_per_px, 6), "note": self.note}


def scale_of(mm_per_px: float, note: str = "") -> Scale:
    """按配置里的换算比例造一个 Scale。"""
    return Scale(float(mm_per_px), note)
