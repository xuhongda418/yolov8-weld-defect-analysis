"""随机划分：固定种子洗牌后按比例切。

只作对照用。它也算得出来一样的结果，但补一张图就可能把老图挪到别的份里，
两次训练的成绩就没法放在一起比了。
"""

from __future__ import annotations

import random as _shuffle
from collections.abc import Sequence

from odplatform.data.core.model import PARTS, Sample
from odplatform.data.split import ratios as ratio_rules
from odplatform.data.split.registry import SPLITTERS


@SPLITTERS.register("random", description="固定种子洗牌后按比例切，只作对照")
def split_random(
    samples: list[Sample],
    /,
    *,
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, str]:
    """洗一遍牌，按比例切成三份。

    Args:
        samples: 全部样本。
        ratios: train、val、test 的比例。
        seed: 随机种子；同一个种子结果一样。

    Returns:
        样本身份 → 份名。

    Raises:
        ConfigError: 比例写得不对。
    """
    bounds = ratio_rules.check(ratios)
    order = list(samples)
    _shuffle.Random(seed).shuffle(order)
    total = len(order)
    first = round(total * bounds[0])
    second = round(total * (bounds[0] + bounds[1]))
    assignment: dict[str, str] = {}
    for index, sample in enumerate(order):
        if index < first:
            assignment[sample.id] = PARTS[0]
        elif index < second:
            assignment[sample.id] = PARTS[1]
        else:
            assignment[sample.id] = PARTS[2]
    return assignment
