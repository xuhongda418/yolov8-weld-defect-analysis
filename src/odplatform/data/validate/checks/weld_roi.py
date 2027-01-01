"""焊缝专属：框是不是落在焊缝带上、形状对不对得上走向。

焊缝在画面里是一条带，离带子很远的框多半是标错了（标到了夹具、飞溅或者背景纹理）；
沿着焊缝长出来的缺陷应该顺着走向，横竖明显反了的框值得人看一眼。

这一项纯几何，只看 ``Sample`` 里已有的坐标，不读图。
"""

from __future__ import annotations

import statistics
from collections.abc import Iterator

from odplatform.data.core.model import Sample
from odplatform.data.validate.registry import ORIENTATION, Context, check
from odplatform.data.validate.report import Issue

BAND = 0.25
ASPECT = 3.0
CENTER = "weld_center"


@check(
    "weld-roi",
    description="框是否落在焊缝带里、长宽比是否与走向相符",
    cost="light",
    gate="pre",
    codes=("outside_roi", "bad_aspect"),
)
class WeldRoi:
    """按焊缝走向看一眼框的位置和形状。

    整批框的中心（按各自画面归一化）取中位数，当成焊缝中心线；每张图在这条线两侧
    各留一段就是焊缝带。一张图里只有一两个目标时，自己的中心估不出线来，所以中心线
    是整批一起估的。没有目标的图不判。

    Args:
        margin: 允许偏移在画面 25% 之外的放宽量，阈值就是 25% 加它。
        min_ratio: 判长宽比之前，框在垂直于走向方向上至少要占画面该方向的这个比例；
            碎框的方向不可靠，不看（它们由 boxes 的 too_small 管）。
    """

    def __init__(self, /, margin: float = 0.04, min_ratio: float = 0.2) -> None:
        self.margin = float(margin)
        self.min_ratio = float(min_ratio)

    def visit(self, sample: Sample, ctx: Context) -> Iterator[Issue]:
        """逐框看位置和形状。

        Args:
            sample: 要检查的样本。
            ctx: 检查上下文，焊缝走向在 ``ctx.cache["orientation"]`` 里。

        Yields:
            偏得太远的一条、长宽比反了的一条。
        """
        if not sample.objects:
            return
        horizontal = str(ctx.cache.get(ORIENTATION) or "horizontal") == "horizontal"
        across_size = float(sample.height if horizontal else sample.width)
        if across_size <= 0 or min(sample.width, sample.height) <= 0:
            return

        line = _center_ratio(ctx, horizontal) * across_size
        limit = (BAND + self.margin) * across_size
        for index, obj in enumerate(sample.objects):
            center = obj.box.cy if horizontal else obj.box.cx
            offset = abs(center - line)
            if offset > limit:
                yield Issue(
                    "weld-roi",
                    "outside_roi",
                    "warning",
                    f"{obj.cls} 偏离焊缝中心线 {offset:.0f} 像素（超过 {limit:.0f}）",
                    sample.id,
                    index,
                    "review",
                )
            along = obj.box.width if horizontal else obj.box.height
            across = obj.box.height if horizontal else obj.box.width
            if along <= 0 or across < self.min_ratio * across_size:
                continue
            ratio = across / along
            if ratio > ASPECT:
                yield Issue(
                    "weld-roi",
                    "bad_aspect",
                    "warning",
                    f"{obj.cls} 的横竖比是 {ratio:.1f}，和焊缝走向对不上",
                    sample.id,
                    index,
                    "review",
                )


def _center_ratio(ctx: Context, horizontal: bool) -> float:
    """焊缝中心线在画面里的位置，按整批框中心的中位数估一次就记住。"""
    known = ctx.cache.get(CENTER)
    if known is not None:
        return float(known)
    ratios: list[float] = []
    for sample in ctx.samples:
        size = float(sample.height if horizontal else sample.width)
        if size <= 0:
            continue
        for obj in sample.objects:
            ratios.append((obj.box.cy if horizontal else obj.box.cx) / size)
    value = statistics.median(ratios) if ratios else 0.5
    ctx.cache[CENTER] = value
    return value
