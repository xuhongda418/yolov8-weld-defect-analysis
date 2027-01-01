"""重复与泄漏：一张图判了两次，或者同一张图跨了两份。

内容哈希一样就是同一张图（换个名字、改个扩展名都算）；同一份身份同时出现在
train 和 test 里，验证成绩就会虚高，那是最难发现也最致命的一种。
"""

from __future__ import annotations

from collections.abc import Iterator

from odplatform.common import fingerprint
from odplatform.data.core.model import Sample
from odplatform.data.validate.registry import ASSIGNMENT, Context, check, parts_of
from odplatform.data.validate.report import Issue

MISSING = "0" * 64


@check(
    "duplicates",
    description="内容相同的图、跨份泄漏",
    cost="heavy",
    gate=("pre", "post"),
    codes=("duplicate", "leak"),
)
class Duplicates:
    """按内容哈希找重复，按划分结果找泄漏。

    保留哈希第一次出现的那张，后面的都建议丢掉；哈希值跨次复用，不会每次都重读。
    """

    def __init__(self, /) -> None:
        self._seen: dict[str, str] = {}

    def visit(self, sample: Sample, ctx: Context) -> Iterator[Issue]:
        """看一张图是不是重复、是不是跨了份。

        Args:
            sample: 要检查的样本。
            ctx: 检查上下文，划分结果放在 ``ctx.cache["assignment"]`` 里。

        Yields:
            跨份一条，重复一条。
        """
        where = parts_of(ctx.cache.get(ASSIGNMENT)).get(sample.id) or set()
        if len(where) > 1:
            yield Issue(
                "duplicates",
                "leak",
                "error",
                f"这一张同时出现在 {'、'.join(sorted(where))} 里",
                sample.id,
                None,
                "none",
            )
        digest = fingerprint.sha256_file(ctx.path(sample))
        if digest == MISSING:
            return  # 文件都不在，交给 readable 报
        first = self._seen.setdefault(digest, sample.id)
        if first != sample.id:
            yield Issue(
                "duplicates",
                "duplicate",
                "warning",
                f"内容和 {first} 完全一样，只留第一张",
                sample.id,
                None,
                "drop_sample",
            )
