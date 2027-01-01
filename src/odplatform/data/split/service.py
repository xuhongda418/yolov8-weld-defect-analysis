"""划分服务：读配置、调方法、冻结老测试集、算出一张给人看的表。

划分只在这里做一次，结果写进 split.json 之后训练和评估只读它——
两次训练的成绩能放在一起比，靠的就是这一条。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from odplatform.common import paths
from odplatform.common.errors import OdpError
from odplatform.data.core import manifest
from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.model import PARTS, Sample, Split
from odplatform.data.split import ratios as ratio_rules
from odplatform.data.split import registry as split_registry

DEFAULT_RATIOS = (0.7, 0.15, 0.15)
IMAGES = "images"


@dataclass
class SplitReport:
    """一次划分的结果。

    Attributes:
        split: 划分本身，写进 split.json 的就是它。
        warnings: 划分之后需要人看一眼的地方，一句话一条。
        table: 份 → {"images": 张数, 类别名: 目标数}。
    """

    split: Split
    warnings: list[str] = field(default_factory=list)
    table: dict[str, dict[str, int]] = field(default_factory=dict)


def run(samples: list[Sample], config: DatasetConfig) -> SplitReport:
    """按配置划分一批样本。

    Args:
        samples: 全部样本。
        config: 数据集配置，划分方法、比例、种子、冻结来源都从这里读。

    Returns:
        划分结果、提示和数量表。

    Raises:
        ConfigError: 比例不对，或者停用的检查项没写原因。
        RegistryError: 划分方法不存在，或者参数名写错。
    """
    section = dict(config.split or {})
    method = str(section.get("method") or "hash")
    seed = int(section.get("seed") or 0)
    bounds = ratio_rules.check(section.get("ratios") or DEFAULT_RATIOS)
    min_per_class = int(section.get("min_per_class") or 0)

    params: dict[str, Any] = dict(section.get("params") or {})
    params["ratios"] = bounds
    params["seed"] = seed
    split_registry.load()
    SPLITTERS = split_registry.SPLITTERS
    SPLITTERS.check_params(method, params)
    assignment = dict(SPLITTERS.get(method)(samples, **params))

    warnings: list[str] = []
    freeze = str(section.get("freeze_from") or "")
    if freeze:
        frozen, notes = _frozen_test(config, freeze)
        warnings.extend(notes)
        kept = {sample.id for sample in samples}
        forced = 0
        for sample_id in sorted(frozen & kept):
            assignment[sample_id] = PARTS[2]
            forced += 1
        if forced:
            params["freeze_from"] = freeze
        gone = len(frozen - kept)
        if gone:
            warnings.append(f"注意：老 test 里有 {gone} 张图这批数据里没有")

    split = Split(assignment=assignment, method=method, params=params)
    table = _table(samples, assignment, config.classes)
    warnings.extend(_warnings(table, min_per_class))
    if method == "group":
        warnings.extend(_group_warning(samples, params))
    return SplitReport(split=split, warnings=warnings, table=table)


def describe(report: SplitReport, classes: list[str]) -> list[str]:
    """把一次划分写成人看的几行。

    Args:
        report: ``run`` 的结果。
        classes: 类别表，决定表里类别的先后。

    Returns:
        每一行一段文字，依次是方法、数量表、注意。
    """
    columns = [cls for cls in classes if any(cls in report.table.get(part, {}) for part in PARTS)]
    for part in PARTS:
        for name in report.table.get(part, {}):
            if name != IMAGES and name not in columns:
                columns.append(name)

    rows = [[IMAGES, *(str(report.table.get(part, {}).get(IMAGES, 0)) for part in PARTS)]]
    for cls in columns:
        rows.append([cls, *(str(report.table.get(part, {}).get(cls, 0)) for part in PARTS)])
    body = [["", *PARTS], *rows]
    widths = [max(len(row[index]) for row in body) for index in range(len(PARTS) + 1)]

    lines = [f"划分方法：{report.split.method}"]
    for row in body:
        cells = []
        for index, cell in enumerate(row):
            pad = " " * (widths[index] - len(cell))
            cells.append(cell + pad if index == 0 else pad + cell)
        lines.append("  ".join(cells).rstrip())
    if report.warnings:
        lines.append("注意：")
        lines.extend(f"- {warning.removeprefix('注意：')}" for warning in report.warnings)
    return lines


def _frozen_test(config: DatasetConfig, freeze: str) -> tuple[set[str], list[str]]:
    """读老版本的 test 名单。

    Args:
        config: 数据集配置，freeze_from 只写了版本编号时用它的数据集名。
        freeze: 3c92046fb42e 或者 weld@3c92046fb42e。

    Returns:
        （老 test 的样本身份，提示）。读不到时返回空集合和一句提示，不抛错。
    """
    dataset, _, version = freeze.partition("@")
    if not version:
        dataset, version = config.name, dataset
    try:
        path = paths.processed_dir(dataset) / version / manifest.SPLIT
    except OdpError as exc:
        return set(), [f"注意：读不到冻结的划分（{exc}），这次全部重新分"]
    if not path.is_file():
        return set(), [f"注意：找不到 {paths.display(path)}，这次按新方法重新分"]
    try:
        old = manifest.read_split(path)
    except (OSError, ValueError) as exc:
        return set(), [f"注意：老划分读不懂（{exc}），这次按新方法重新分"]
    return set(old.ids(PARTS[2])), []


def _table(
    samples: list[Sample], assignment: dict[str, str], classes: list[str]
) -> dict[str, dict[str, int]]:
    """每份多少张图、每个类别多少个目标。"""
    found: list[str] = list(classes)
    extras = sorted({obj.cls for sample in samples for obj in sample.objects} - set(found))
    columns = found + extras
    table = {part: {IMAGES: 0, **dict.fromkeys(columns, 0)} for part in PARTS}
    for sample in samples:
        row = table.setdefault(assignment.get(sample.id, PARTS[0]), {IMAGES: 0})
        row[IMAGES] = row.get(IMAGES, 0) + 1
        for obj in sample.objects:
            row[obj.cls] = row.get(obj.cls, 0) + 1
    return table


def _columns(table: dict[str, dict[str, int]]) -> list[str]:
    """表里的类别列，按第一次出现的顺序。"""
    names: list[str] = []
    for part in PARTS:
        for name in table.get(part, {}):
            if name != IMAGES and name not in names:
                names.append(name)
    return names


def _warnings(table: dict[str, dict[str, int]], min_per_class: int) -> list[str]:
    """哪一份太空、哪个类别在哪一份里太少。"""
    columns = _columns(table)
    present = {name for name in columns if any(table.get(part, {}).get(name, 0) for part in PARTS)}

    notes: list[str] = []
    for part in PARTS:
        row = table.get(part, {})
        images = row.get(IMAGES, 0)
        if images == 0:
            notes.append(f"注意：{part} 一张图都没有")
            continue
        if not any(row.get(name, 0) for name in present):
            notes.append(f"注意：{part} 里一个目标都没有")
        for name in columns:
            if name not in present:
                continue
            count = row.get(name, 0)
            if count == 0:
                notes.append(f"注意：{part} 里没有 {name} 的目标")
            elif min_per_class and count < min_per_class:
                notes.append(f"注意：{part} 里 {name} 只有 {count} 个目标（少于 {min_per_class}）")
    return notes


def _group_warning(samples: list[Sample], params: dict[str, Any]) -> list[str]:
    """组太少时整组进一份，val 和 test 可能分不到图。"""
    from odplatform.data.split.methods.group import groups

    names = groups(
        samples,
        group_by=str(params.get("group_by") or "folder"),
        pattern=str(params.get("pattern") or ""),
    )
    count = len(set(names.values()))
    if count >= 3:
        return []
    return [f"注意：只有 {count} 个样本组，整组进同一份之后 val 和 test 可能分不到图"]
