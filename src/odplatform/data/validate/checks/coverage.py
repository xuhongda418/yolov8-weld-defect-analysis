"""覆盖：某一份里缺了某个类别。

缺一类不是数据坏了，多半是这类太少、划分又正好没抽到；模型在训练里没见过它，
验证和测试就永远抓不到。所以这一项只提示“补数据或者改划分”，不给你自动动手。
"""

from __future__ import annotations

from collections.abc import Iterator

from odplatform.data.core.model import PARTS
from odplatform.data.validate.registry import ASSIGNMENT, Context, check, parts_of
from odplatform.data.validate.report import Issue


@check(
    "coverage",
    description="每一份里每一类都有目标",
    cost="light",
    gate="post",
    codes=("missing_class",),
)
class Coverage:
    """按划分统计每一份里每个类别有多少目标。"""

    def run(self, ctx: Context) -> Iterator[Issue]:
        """整批算一次，不用逐张图跑。

        Args:
            ctx: 检查上下文，划分结果放在 ``ctx.cache["assignment"]`` 里。

        Yields:
            缺类别的份各一条；某一份一张图都没有时只报一条。
        """
        where = parts_of(ctx.cache.get(ASSIGNMENT))
        if not where:
            return
        counts: dict[str, dict[str, int]] = {part: dict.fromkeys(ctx.classes, 0) for part in PARTS}
        images = dict.fromkeys(PARTS, 0)
        for sample in ctx.samples:
            for part in where.get(sample.id, ()):
                if part not in counts:
                    continue
                images[part] += 1
                for obj in sample.objects:
                    counts[part][obj.cls] = counts[part].get(obj.cls, 0) + 1

        present = {cls for row in counts.values() for cls, count in row.items() if count}
        for part in PARTS:
            if images[part] == 0:
                yield Issue(
                    "coverage",
                    "missing_class",
                    "error",
                    f"{part} 里一张图都没有",
                    None,
                    None,
                    "none",
                )
                continue
            for cls in ctx.classes:
                if cls in present and counts[part].get(cls, 0) == 0:
                    yield Issue(
                        "coverage",
                        "missing_class",
                        "error",
                        f"{part} 里没有 {cls} 的目标，补几张大图或者改划分",
                        None,
                        None,
                        "none",
                    )
