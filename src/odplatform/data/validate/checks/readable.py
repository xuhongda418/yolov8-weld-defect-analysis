"""能不能解码：只读文件头看不出来，真解一遍才知道。

传坏的图、硬盘上截断的图都能打开文件头，训练时才会炸；这一项真的解码一次，
结论可以缓存在 cache/checks.sqlite 里，下次不再读。
"""

from __future__ import annotations

from collections.abc import Iterator

from odplatform.data.core import image
from odplatform.data.core.model import Sample
from odplatform.data.validate.registry import CHECK_CACHE, Context, check
from odplatform.data.validate.report import Issue

OK = "ok"


@check(
    "readable",
    description="图片能完整解码",
    cost="heavy",
    gate="pre",
    codes=("unreadable",),
    cacheable=True,
)
class Readable:
    """把每张图真的解码一遍。"""

    def visit(self, sample: Sample, ctx: Context) -> Iterator[Issue]:
        """解一张图。

        Args:
            sample: 要检查的样本。
            ctx: 检查上下文，缓存库放在 ``ctx.cache["check_cache"]`` 里。

        Yields:
            解不开的图一条。
        """
        path = ctx.path(sample)
        store = ctx.cache.get(CHECK_CACHE)
        known = store.get("readable", path) if store else None
        if known is None:
            ok, detail = image.decodable(path)
            known = OK if ok else (detail[:200] or "解码失败")
            if store:
                store.put("readable", path, known)
        if known != OK:
            yield Issue(
                "readable",
                "unreadable",
                "error",
                f"图解不开：{known}",
                sample.id,
                None,
                "drop_sample",
            )
