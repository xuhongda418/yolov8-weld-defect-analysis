"""框本身的毛病：退化、出界、太小。

这三样都只看样本里已经有的坐标，不读图，所以是轻量检查。
"""

from __future__ import annotations

from collections.abc import Iterator

from odplatform.data.core.model import Sample
from odplatform.data.validate.registry import Context, check
from odplatform.data.validate.report import Issue


@check(
    "boxes",
    description="框退化、超出图片、太小",
    cost="light",
    gate="pre",
    codes=("degenerate", "out_of_bounds", "too_small"),
)
class Boxes:
    """核对每个框的几何。

    Args:
        min_size: 短边小于这个像素数的框算太小，训练时基本学不到。
    """

    def __init__(self, /, min_size: float = 2.0) -> None:
        self.min_size = float(min_size)

    def visit(self, sample: Sample, ctx: Context) -> Iterator[Issue]:
        """逐框检查。

        Args:
            sample: 要检查的样本。
            ctx: 检查上下文，这一项用不到。

        Yields:
            退化框、出界框、过小框各一条。
        """
        for index, obj in enumerate(sample.objects):
            box = obj.box
            if box.width <= 0 or box.height <= 0:
                yield Issue(
                    "boxes",
                    "degenerate",
                    "error",
                    f"{obj.cls} 的框宽或高是 0，标的时候点成了线",
                    sample.id,
                    index,
                    "drop_object",
                )
                continue
            if not box.within(sample.width, sample.height):
                over = box.overflow(sample.width, sample.height)
                yield Issue(
                    "boxes",
                    "out_of_bounds",
                    "warning",
                    f"{obj.cls} 的框超出图片 {over:.1f} 像素",
                    sample.id,
                    index,
                    "clip_box",
                )
            if min(box.width, box.height) < self.min_size:
                yield Issue(
                    "boxes",
                    "too_small",
                    "warning",
                    f"{obj.cls} 的框只有 {box.width:.1f}×{box.height:.1f} 像素"
                    f"（短边小于 {self.min_size:g}）",
                    sample.id,
                    index,
                    "drop_object",
                )
