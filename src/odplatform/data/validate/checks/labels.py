"""标没标：还没标注的图混进训练集会教模型“这里什么都没有”。

没有标注文件时算什么，由配置的 source.missing_label 决定；写成 unlabeled 的到这里报出来。
"""

from __future__ import annotations

from collections.abc import Iterator

from odplatform.data.core.model import STATUS_UNLABELED, Sample
from odplatform.data.validate.registry import Context, check
from odplatform.data.validate.report import Issue


@check("labels", description="有没有还没标注的图", cost="light", gate="pre", codes=("unlabeled",))
class Labels:
    """挑出状态是未标注的图。"""

    def visit(self, sample: Sample, ctx: Context) -> Iterator[Issue]:
        """看一张图标了没有。

        Args:
            sample: 要检查的样本。
            ctx: 检查上下文，这一项用不到。

        Yields:
            未标注的图一条。
        """
        if sample.status == STATUS_UNLABELED:
            yield Issue(
                "labels",
                "unlabeled",
                "warning",
                "这张图还没标注，训练时会当成背景",
                sample.id,
                None,
                "drop_sample",
            )
