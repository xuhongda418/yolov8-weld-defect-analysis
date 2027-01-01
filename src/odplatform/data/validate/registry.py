"""检查项注册表与检查上下文。

一项检查一个文件，都登记到这张表里，``odp registry list checks`` 直接读它。
检查项只拿得到 ``Context``：样本、类别表、图片根目录，以及几样由调用方塞进来的东西
（焊缝走向、划分结果、data.yaml 的位置）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from odplatform.common.registry import make
from odplatform.data.core.errors import ImageError
from odplatform.data.core.model import PARTS, Sample

CHECKS = make("checks", "检查项")

T = TypeVar("T")

#: cache 里放这些东西的键名，写死一处，别处照着用。
ORIENTATION = "orientation"
ASSIGNMENT = "assignment"
DATA_YAML = "data_yaml"
CHECK_CACHE = "check_cache"


@dataclass
class Context:
    """一次质检手里的全部东西。

    Attributes:
        samples: 要检查的样本。
        classes: 类别表，未知类别靠它判断。
        root: 原始数据目录；样本的 path 是相对路径时按它拼。
        light: 只跑轻量检查。
        cache: 调用方塞进来的额外信息，见模块里的几个键名。
    """

    samples: list[Sample]
    classes: list[str] = field(default_factory=list)
    root: Path | None = None
    light: bool = False
    cache: dict[str, Any] = field(default_factory=dict)
    _blobs: dict[str, bytes] = field(default_factory=dict, repr=False)

    def path(self, sample: Sample) -> Path:
        """样本对应到磁盘上的哪个文件。"""
        raw = Path(sample.path or sample.id)
        if raw.is_absolute() or self.root is None:
            return raw
        return self.root / raw

    def read(self, sample: Sample) -> bytes:
        """读样本的原始字节，读过的留在内存里。

        Raises:
            ImageError: 文件读不出来。
        """
        known = self._blobs.get(sample.id)
        if known is not None:
            return known
        target = self.path(sample)
        try:
            data = target.read_bytes()
        except OSError as exc:
            raise ImageError(
                f"读不出图片：{target.name}（{exc}）",
                hint="确认原始数据还在，或者先跑一遍 readable 检查",
            ) from None
        self._blobs[sample.id] = data
        return data


def parts_of(assignment: dict[str, Any] | None) -> dict[str, set[str]]:
    """把划分结果归一成“身份 → 出现在哪几份”。

    两种写法都认：身份 → 份名，或者 份名 → 身份列表。身份出现在不止一份里就是泄漏。

    Args:
        assignment: 划分结果，可以是空的。

    Returns:
        样本身份 → 份名集合。
    """
    if not assignment:
        return {}
    if all(str(key) in PARTS for key in assignment):
        result: dict[str, set[str]] = {}
        for part, ids in assignment.items():
            for sample_id in [ids] if isinstance(ids, str) else list(ids or ()):
                result.setdefault(str(sample_id), set()).add(str(part))
        return result
    result = {}
    for sample_id, parts in assignment.items():
        values = [parts] if isinstance(parts, str) else list(parts or ())
        result[str(sample_id)] = {str(part) for part in values}
    return result


def check(
    name: str,
    *,
    description: str,
    cost: str = "light",
    gate: str | tuple[str, ...] = "pre",
    codes: tuple[str, ...] = (),
    cacheable: bool = False,
) -> Callable[[T], T]:
    """把一个检查类登记进 ``CHECKS``。

    类上写 ``visit(sample, ctx)`` 就逐样本跑，写 ``run(ctx)`` 就整批跑一次；
    两个都写时听 ``run`` 的。构造函数的参数会被 ``CHECKS.check_params`` 校验，
    因为注册表只看得到关键字参数，``__init__`` 的 self 要写成位置专用。

    Args:
        name: 配置里写的名字，例如 boxes。
        description: 一句话说明，``odp registry list`` 直接显示。
        cost: light 只用样本自带的数，heavy 要读图，跑得慢。
        gate: pre 在重建数据时跑，post 在版本写出来之后跑，也可以两个都给。
        codes: 这一项会给出哪几种问题代码，clean 按代码决定怎么处理。
        cacheable: 结论能不能跨次复用，写进 cache/checks.sqlite。

    Returns:
        类本身，注册表里多了一条。

    Raises:
        RegistryError: 同名检查项登记了两次。
    """

    def wrap(cls: T) -> T:
        return CHECKS.register(
            name,
            description=description,
            cost=cost,
            gate=gate,
            codes=tuple(codes),
            cacheable=cacheable,
        )(cls)

    return wrap


_loaded = False


def load() -> None:
    """导入全部检查项（导入即登记）。"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from odplatform.data.validate import checks  # noqa: F401
