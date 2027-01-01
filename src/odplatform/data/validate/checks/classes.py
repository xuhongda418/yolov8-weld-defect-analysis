"""类别对不对：标注里出现了类别表里没有的名字。

多半是转换时把名字写错了，或者换了类别表却没重标。
"""

from __future__ import annotations

from collections.abc import Iterator

from odplatform.data.core.model import Sample
from odplatform.data.validate.registry import Context, check
from odplatform.data.validate.report import Issue


@check("classes", description="类别在不在类别表里", cost="light", gate="pre", codes=("unknown_class",))
class Classes:
    """按类别表核对每个目标的类别名。"""

    def visit(self, sample: Sample, ctx: Context) -> Iterator[Issue]:
        """逐目标检查类别名。

        Args:
            sample: 要检查的样本。
            ctx: 检查上下文，类别表在 ``ctx.classes`` 里。

        Yields:
            每个不在类别表里的目标一条。
        """
        for index, obj in enumerate(sample.objects):
            if obj.cls not in ctx.classes:
                yield Issue(
                    "classes",
                    "unknown_class",
                    "error",
                    f"类别“{obj.cls}”不在类别表里",
                    sample.id,
                    index,
                    "drop_object",
                )
