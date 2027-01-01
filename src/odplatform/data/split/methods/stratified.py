"""分层划分：让每一份里各类的比例都接近整体。

按类别一批一批地放，每张图都放进“当前缺口最大”的那一份；一张图里有好几种缺陷时，
按最多的那类算（一张图只能进一份）。没有目标的图最后按比例补进三份。
"""

from __future__ import annotations

from collections.abc import Sequence

from odplatform.data.core.model import PARTS, Sample
from odplatform.data.split import ratios as ratio_rules
from odplatform.data.split.registry import SPLITTERS


@SPLITTERS.register("stratified", description="按类别分层，每份里各类比例接近")
def split_stratified(
    samples: list[Sample],
    /,
    *,
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    min_per_class: int = 5,
) -> dict[str, str]:
    """按类别轮流放，尽量让三份的类别分布一致。

    Args:
        samples: 全部样本。
        ratios: train、val、test 的比例。
        seed: 种子，决定同一类别内部的先后。
        min_per_class: 全库目标数少于这个数的类别不拆开，整类落进缺口最大的那一份
            （每份只放一两个目标没有意义，缺类别由质检的 coverage 报出来）。

    Returns:
        样本身份 → 份名。

    Raises:
        ConfigError: 比例写得不对。
    """
    bounds = ratio_rules.check(ratios)
    keys = {sample.id: ratio_rules.unit(sample.id, f"strat{seed}") for sample in samples}
    buckets: dict[str, list[Sample]] = {}
    background: list[Sample] = []
    for sample in samples:
        if sample.empty:
            background.append(sample)
        else:
            buckets.setdefault(_dominant(sample), []).append(sample)

    assignment: dict[str, str] = {}
    filled = {part: 0 for part in PARTS}
    for cls in sorted(buckets):
        group = sorted(buckets[cls], key=lambda s: (keys[s.id], s.id))
        if sum(len(s.objects) for s in group) < min_per_class:
            part = _widest_gap(bounds, filled, len(samples))
            for sample in group:
                assignment[sample.id] = part
            filled[part] += len(group)
            continue
        target = {part: bounds[index] * len(group) for index, part in enumerate(PARTS)}
        placed = {part: 0 for part in PARTS}
        for sample in group:
            part = _widest_gap(bounds, placed, len(group), target)
            assignment[sample.id] = part
            placed[part] += 1
            filled[part] += 1

    total = len(samples)
    whole = {part: bounds[index] * total for index, part in enumerate(PARTS)}
    for sample in sorted(background, key=lambda s: (keys[s.id], s.id)):
        part = _widest_gap(bounds, filled, total, whole)
        assignment[sample.id] = part
        filled[part] += 1
    return assignment


def _dominant(sample: Sample) -> str:
    """一张图算哪一类：目标最多的那一类，一样多时取名字靠前的。"""
    return min(sample.classes().items(), key=lambda kv: (-kv[1], kv[0]))[0]


def _widest_gap(
    bounds: Sequence[float],
    filled: dict[str, int],
    total: int,
    target: dict[str, float] | None = None,
) -> str:
    """缺口最大的那一份；一样大时按 train、val、test 的顺序取前面的。"""
    goals = target or {part: bounds[index] * total for index, part in enumerate(PARTS)}
    return max(PARTS, key=lambda part: (goals[part] - filled[part], -PARTS.index(part)))
