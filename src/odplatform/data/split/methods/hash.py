"""按样本身份哈希划分。

这是本系统的默认做法：身份不变，落点就不变，所以补进来一批新图不会把老图挪位置，
拿两次训练的成绩比来比去才有意义。
"""

from __future__ import annotations

from collections.abc import Sequence

from odplatform.data.core.model import Sample
from odplatform.data.split import ratios as ratio_rules
from odplatform.data.split.registry import SPLITTERS


@SPLITTERS.register("hash", description="按样本身份算，新增数据不影响老图")
def split_hash(
    samples: list[Sample],
    /,
    *,
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    salt: str = "",
) -> dict[str, str]:
    """每个样本按自己的身份落进三份之一。

    Args:
        samples: 全部样本。
        ratios: train、val、test 的比例。
        seed: 种子，和 salt 一起参与哈希；换一个整批重划。
        salt: 额外扰动，数据集换了要重划时写一个别的值。

    Returns:
        样本身份 → 份名。

    Raises:
        ConfigError: 比例写得不对。
    """
    bounds = ratio_rules.check(ratios)
    salt_text = f"{salt}{seed}"
    return {
        sample.id: ratio_rules.pick(ratio_rules.unit(sample.id, salt_text), bounds)
        for sample in samples
    }
