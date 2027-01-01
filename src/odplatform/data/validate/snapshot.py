"""只读的检查上下文。

界面和测试想拿一批现成的样本看报告，又不想碰磁盘、不想建缓存库时用这个包一层。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.data.core.model import Sample
from odplatform.data.validate.registry import ASSIGNMENT, Context


def snapshot(
    samples: list[Sample],
    *,
    classes: list[str] | None = None,
    root: Path | None = None,
    assignment: dict[str, str] | None = None,
) -> Context:
    """把一批样本包成 ``Context``。

    Args:
        samples: 样本。
        classes: 类别表，不写就当成空的。
        root: 样本 path 是相对路径时按它拼。
        assignment: 划分结果，喂给需要它的检查项。

    Returns:
        一个不带缓存库、按轻量模式跑的上下文。
    """
    return Context(
        samples=list(samples),
        classes=list(classes or ()),
        root=root,
        light=True,
        cache={ASSIGNMENT: dict(assignment or {})},
    )
