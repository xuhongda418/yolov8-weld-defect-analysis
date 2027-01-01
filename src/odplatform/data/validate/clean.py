"""按配置执行质检给的处理建议。

三条规矩：
- 丢样本只在训练集上做。验证集和测试集一张都不动，否则上一版和这一版的成绩没法比。
- 丢目标、裁框只改坐标，不减少图片张数，三份都做。
- 只认配置里写明的代码：报告里报了但配置没列出来的问题，一律留着给人看。

样本属于哪一份看 ``sample.meta["part"]``；没有这个字段的一律当训练集——
清洗发生在划分之前，那时还没有划分结果。
"""

from __future__ import annotations

from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.model import PARTS, STATUS_LABELED, STATUS_NO_OBJECTS, Obj, Sample
from odplatform.data.validate.report import Report

TIERS = ("drop_sample", "drop_object", "clip_box")


def apply(
    samples: list[Sample], report: Report, config: DatasetConfig
) -> tuple[list[Sample], dict[str, int]]:
    """按配置处理质检给出的建议。

    Args:
        samples: 全部样本。
        report: 质检报告；被执行的那几条会被置上 ``executed``。
        config: 数据集配置，``clean`` 三段各写一串问题代码。

    Returns:
        （新样本列表，统计）。统计有 cleaned、dropped_samples、dropped_objects、clipped 四项。
    """
    rules = {tier: set(map(str, config.clean.get(tier) or ())) for tier in TIERS}
    index = {sample.id: sample for sample in samples}
    dropped: set[str] = set()
    objects: dict[str, set[int]] = {}
    clips: dict[str, set[int]] = {}
    cleaned = 0

    for issue in report.issues:
        sample = index.get(issue.sample) if issue.sample else None
        if sample is None:
            continue
        if issue.code in rules["drop_sample"]:
            if _part(sample) != PARTS[0]:
                continue
            dropped.add(sample.id)
        elif issue.code in rules["drop_object"] and issue.object_index is not None:
            objects.setdefault(sample.id, set()).add(issue.object_index)
        elif issue.code in rules["clip_box"] and issue.object_index is not None:
            clips.setdefault(sample.id, set()).add(issue.object_index)
        else:
            continue
        issue.executed = True
        cleaned += 1

    stats = {"cleaned": cleaned, "dropped_samples": 0, "dropped_objects": 0, "clipped": 0}
    kept: list[Sample] = []
    for sample in samples:
        if sample.id in dropped:
            stats["dropped_samples"] += 1
            continue
        gone = objects.get(sample.id) or set()
        cut = clips.get(sample.id) or set()
        if not gone and not cut:
            kept.append(sample)
            continue
        remaining: list[Obj] = []
        for position, obj in enumerate(sample.objects):
            if position in gone:
                stats["dropped_objects"] += 1
                continue
            if position in cut:
                box = obj.box.clip(sample.width, sample.height)
                if box.width <= 0 or box.height <= 0:
                    stats["dropped_objects"] += 1
                    continue
                obj = Obj(obj.cls, box, obj.conf, dict(obj.meta))
                stats["clipped"] += 1
            remaining.append(obj)
        updated = sample.renamed(sample.id, objects=tuple(remaining))
        if not remaining and sample.status == STATUS_LABELED:
            updated.status = STATUS_NO_OBJECTS
        kept.append(updated)
    return kept, stats


def _part(sample: Sample) -> str:
    """样本属于哪一份。"""
    return str(sample.meta.get("part") or PARTS[0])
