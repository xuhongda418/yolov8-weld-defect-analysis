"""认出自带的划分和增强图。

下载来的公开数据集多半已经分好 train、valid、test；Roboflow 导出的还会带增强副本。
沿用自带的划分，你的成绩才能和别人在同一份测试集上比。
"""

from __future__ import annotations

import re
from collections import Counter

PRESET_ALIASES = {
    "train": "train",
    "training": "train",
    "valid": "val",
    "validation": "val",
    "val": "val",
    "test": "test",
    "testing": "test",
}

AUGMENTED = re.compile(r"(\.rf\.[0-9a-z]+$|(_aug|_flip|_rot|_crop)[-_]?\d*$)", re.IGNORECASE)


def part_of(sample_id: str) -> str | None:
    """样本身份的第一段如果是 train/valid/test，就认成自带的划分。"""
    head = sample_id.split("/")[0].lower()
    return PRESET_ALIASES.get(head)


def preset_counts(sample_ids: list[str]) -> dict[str, int]:
    """按自带划分统计每份多少张。"""
    return dict(Counter(part for part in map(part_of, sample_ids) if part))


def looks_preset(sample_ids: list[str]) -> bool:
    """是不是大部分样本都落在 train/val/test 里。"""
    if not sample_ids:
        return False
    hits = sum(1 for sid in sample_ids if part_of(sid))
    return hits >= max(1, int(len(sample_ids) * 0.8))


def is_augmented(sample_id: str) -> bool:
    """看起来像增强副本（Roboflow 的 .rf.xxx，或者 _aug1 这类后缀）。"""
    return bool(AUGMENTED.search(sample_id))


def augmented_ratio(sample_ids: list[str]) -> float:
    """增强副本占多少。"""
    if not sample_ids:
        return 0.0
    return sum(map(is_augmented, sample_ids)) / len(sample_ids)
