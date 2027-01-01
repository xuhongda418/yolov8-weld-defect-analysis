"""沿用数据自带的 train、valid、test 划分。

下载来的公开数据集多半已经分好了，用它才能和别人在同一份测试集上比成绩；
只有一部分样本带了划分时，剩下的按 ``fallback`` 指定的方法补。
"""

from __future__ import annotations

from collections.abc import Sequence

from odplatform.common.errors import ConfigError
from odplatform.data.core import origin
from odplatform.data.core.model import Sample
from odplatform.data.split.registry import SPLITTERS


@SPLITTERS.register("preset", description="沿用数据自带的 train/valid/test 划分")
def split_preset(
    samples: list[Sample],
    /,
    *,
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    fallback: str = "hash",
) -> dict[str, str]:
    """有自带划分的照原样用，没有的按 fallback 分。

    Args:
        samples: 全部样本。
        ratios: 交给 fallback 用的比例。
        seed: 交给 fallback 用的种子。
        fallback: 没有自带划分时用哪种方法，默认 hash。

    Returns:
        样本身份 → 份名。

    Raises:
        ConfigError: ratios 写得不对，或者 fallback 又写成了 preset。
        RegistryError: fallback 这个方法不存在。
    """
    from odplatform.data.split import ratios as ratio_rules
    from odplatform.data.split import registry as split_registry

    split_registry.load()
    ratio_rules.check(ratios)

    assignment: dict[str, str] = {}
    leftovers: list[Sample] = []
    for sample in samples:
        part = origin.part_of(sample.id)
        if part is None:
            leftovers.append(sample)
        else:
            assignment[sample.id] = part
    if not leftovers:
        return assignment
    if fallback == "preset":
        raise ConfigError(
            "preset 的 fallback 不能再写 preset",
            hint="换成 hash、stratified、group 或 random",
        )
    params = {"ratios": ratios, "seed": seed}
    entry = SPLITTERS.entry(fallback)
    assignment.update(entry.obj(leftovers, **{k: v for k, v in params.items() if k in entry.params}))
    return assignment
