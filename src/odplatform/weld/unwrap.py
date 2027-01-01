"""焊缝展开定位：沿焊缝长度方向建一条统一的纵向坐标轴。

一条焊缝上的缺陷，光有像素坐标说明不了“在焊缝的哪一段”。这里做三件事：
把框投影到纵向轴上得到相对位置 t、算出它落在第几区段、判断它在左侧、中部还是右侧。
所有焊缝都用同一套比例坐标，所以不同长度、不同分辨率的焊缝可以直接放在一起比。
"""

from __future__ import annotations

from dataclasses import dataclass

from odplatform.data.core.model import Box
from odplatform.weld.geometry import Scale
from odplatform.weld.roi import ROI

SIDE_TEXT = {"left": "左侧", "middle": "中部", "right": "右侧"}


@dataclass(frozen=True)
class Position:
    """一个缺陷在焊缝上的位置。

    Attributes:
        t: 沿焊缝方向的相对位置，0 是起点，1 是终点。
        lateral: 横向相对位置，0 是焊缝左边缘，1 是右边缘。
        section: 区段编号，从 1 开始。
        side: left、middle 或 right。
        length_mm: 沿焊缝到起点的实际距离（毫米）。
        offset_mm: 离焊缝中心线的横向距离（毫米）。
    """

    t: float
    lateral: float
    section: int
    side: str
    length_mm: float
    offset_mm: float

    @property
    def side_text(self) -> str:
        """中文方位。"""
        return SIDE_TEXT.get(self.side, self.side)

    def to_dict(self) -> dict:
        """写进分析记录。"""
        return {
            "t": round(self.t, 4),
            "lateral": round(self.lateral, 4),
            "section": self.section,
            "side": self.side,
            "side_text": self.side_text,
            "length_mm": round(self.length_mm, 2),
            "offset_mm": round(self.offset_mm, 2),
        }


def axis_of(box: Box, roi: ROI, orientation: str) -> tuple[float, float]:
    """把一个框投影到焊缝坐标轴上。

    Args:
        box: 框（整图坐标）。
        roi: 焊缝区域。
        orientation: horizontal 表示焊缝横着走。

    Returns:
        （沿焊缝方向的相对位置，横向相对位置），都裁到 0～1。
    """
    if orientation == "vertical":
        t = (box.cy - roi.y) / roi.height if roi.height else 0.0
        lateral = (box.cx - roi.x) / roi.width if roi.width else 0.0
    else:
        t = (box.cx - roi.x) / roi.width if roi.width else 0.0
        lateral = (box.cy - roi.y) / roi.height if roi.height else 0.0
    return min(1.0, max(0.0, t)), min(1.0, max(0.0, lateral))


def side_of(lateral: float, bounds: tuple[float, float]) -> str:
    """判左中右。

    Args:
        lateral: 横向相对位置。
        bounds: （左侧上限，右侧起点），来自配置 weld.lateral。
    """
    left, right = bounds
    if lateral < left:
        return "left"
    if lateral > right:
        return "right"
    return "middle"


def section_of(t: float, sections: int) -> int:
    """落在第几区段（从 1 开始）。"""
    count = max(2, int(sections))
    return min(count, max(1, int(t * count) + 1))


def weld_length(roi: ROI, orientation: str) -> float:
    """焊缝在画面里的长度（像素）。"""
    return roi.width if orientation != "vertical" else roi.height


def weld_width(roi: ROI, orientation: str) -> float:
    """焊缝在画面里的宽度（像素），用于算离中心线的距离。"""
    return roi.height if orientation != "vertical" else roi.width


def locate(
    box: Box,
    *,
    roi: ROI,
    sections: int,
    orientation: str = "horizontal",
    lateral_bounds: tuple[float, float] = (0.33, 0.67),
    scale: Scale | None = None,
) -> Position:
    """算出一个缺陷的位置。

    Args:
        box: 缺陷框（整图坐标）。
        roi: 焊缝区域。
        sections: 区段数。
        orientation: 焊缝走向。
        lateral_bounds: 左中右的分界，来自配置。
        scale: 像素与毫米的换算；不写就只给像素意义的位置。

    Returns:
        位置。
    """
    t, lateral = axis_of(box, roi, orientation)
    factor = scale.mm_per_px if scale else 1.0
    return Position(
        t=t,
        lateral=lateral,
        section=section_of(t, sections),
        side=side_of(lateral, lateral_bounds),
        length_mm=t * weld_length(roi, orientation) * factor,
        offset_mm=abs(lateral - 0.5) * weld_width(roi, orientation) * factor,
    )


def bounds(sections: int) -> list[dict]:
    """区段边界表，给绘制和统计用。"""
    count = max(2, int(sections))
    return [
        {"index": i + 1, "start": i / count, "end": (i + 1) / count} for i in range(count)
    ]
