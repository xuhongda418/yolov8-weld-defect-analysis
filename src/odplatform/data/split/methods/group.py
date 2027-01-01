"""按组划分：同一条焊缝的多张图整组进同一份。

焊缝、批次、工位这类东西一旦被拆到 train 和 val 两边，验证成绩就会虚高——
模型见过同一条焊缝的另一面。分组划分把整组当作一个不可拆的样本。
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from odplatform.common.errors import ConfigError
from odplatform.data.core.model import Sample
from odplatform.data.split import ratios as ratio_rules
from odplatform.data.split.registry import SPLITTERS

FOLDER = "folder"
REGEX = "regex"
GROUP_BY = (FOLDER, REGEX)


def groups(samples: list[Sample], *, group_by: str = FOLDER, pattern: str = "") -> dict[str, str]:
    """算出每个样本属于哪个组。

    Args:
        samples: 全部样本。
        group_by: folder 用身份上一级文件夹当组名，regex 用 pattern 的第一个捕获组。
        pattern: group_by 为 regex 时的正则；匹配不上的样本自成一组。

    Returns:
        样本身份 → 组名。

    Raises:
        ConfigError: group_by 不认识、regex 没给 pattern、或者 pattern 写不对。
    """
    compiled: re.Pattern[str] | None = None
    if group_by not in GROUP_BY:
        raise ConfigError(
            f"不认识的 group_by：{group_by}",
            hint=f"可选的有：{'、'.join(GROUP_BY)}",
        )
    if group_by == REGEX:
        if not pattern:
            raise ConfigError(
                "group_by 写成 regex 时要给 pattern",
                hint='例如 pattern: "seam(\\d+)"，用第一个捕获组当组名',
            )
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise ConfigError(
                f"pattern 写不对：{exc}",
                hint='例如 "seam(\\d+)"：把变化的那一段括起来',
            ) from None

    names: dict[str, str] = {}
    for sample in samples:
        if compiled is None:
            head, sep, _ = sample.id.rpartition("/")
            names[sample.id] = head if sep else ""
            continue
        match = compiled.search(sample.id)
        names[sample.id] = match.group(1) if match and compiled.groups else sample.id
    return names


@SPLITTERS.register("group", description="同一组的样本整组进同一份，避免同一条焊缝跨份")
def split_group(
    samples: list[Sample],
    /,
    *,
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 0,
    group_by: str = FOLDER,
    pattern: str = "",
    salt: str = "",
) -> dict[str, str]:
    """组按哈希排好队，整组整组地进份。

    Args:
        samples: 全部样本。
        ratios: train、val、test 的比例。
        seed: 种子，决定组的先后。
        group_by: folder 或 regex，见 ``groups``。
        pattern: group_by 为 regex 时用的正则。
        salt: 额外扰动。

    Returns:
        样本身份 → 份名。

    Raises:
        ConfigError: 比例或分组写法不对。
    """
    bounds = ratio_rules.check(ratios)
    names = groups(samples, group_by=group_by, pattern=pattern)
    members: dict[str, list[Sample]] = {}
    for sample in samples:
        members.setdefault(names[sample.id], []).append(sample)

    salt_text = f"{salt}{seed}"
    order = sorted(members, key=lambda name: (ratio_rules.unit(name, salt_text), name))
    total = len(samples)
    assignment: dict[str, str] = {}
    placed = 0
    for name in order:
        rows = members[name]
        middle = (placed + len(rows) / 2) / total if total else 0.0
        part = ratio_rules.pick(middle, bounds)
        for sample in rows:
            assignment[sample.id] = part
        placed += len(rows)
    return assignment
