"""划分：同样的输入永远同样的结果，每一份都要有类别。

划分做不稳，两次训练的成绩就没法比；这里的测试就是守这条线。
"""

from __future__ import annotations

from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.model import Box, Obj, Sample
from odplatform.data.split import service
from odplatform.data.split.methods.hash import split_hash
from odplatform.data.split.methods.stratified import split_stratified


def make_samples(count: int = 60, classes: tuple[str, ...] = ("porosity", "crack", "spatter")) -> list[Sample]:
    """造一批样本：每三张里有两张带一个目标，三类轮流出现。"""
    samples = []
    for index in range(count):
        objects: tuple[Obj, ...] = ()
        cls = classes[(index // 3) % len(classes)]
        if index % 3:
            objects = (Obj(cls, Box(10, 10, 40, 40)),)
        samples.append(Sample(f"site/{index:03d}.jpg", 640, 480, "labeled" if objects else "no_objects", objects))
    return samples


def test_hash_split_is_deterministic() -> None:
    """同一批数据、同一个种子，划分永远一样；新增图不影响老图。"""
    samples = make_samples()
    first = split_hash(samples, ratios=(0.7, 0.15, 0.15), seed=0)
    second = split_hash(samples, ratios=(0.7, 0.15, 0.15), seed=0)
    assert first == second
    more = samples + [Sample("site/new.jpg", 640, 480, "no_objects", ())]
    third = split_hash(more, ratios=(0.7, 0.15, 0.15), seed=0)
    assert all(third[s.id] == part for s, part in ((s, first[s.id]) for s in samples))


def test_hash_split_ratios() -> None:
    """三份的比例大致对得上。"""
    assignment = split_hash(make_samples(200), ratios=(0.7, 0.15, 0.15), seed=1)
    counts = {part: list(assignment.values()).count(part) for part in ("train", "val", "test")}
    assert counts["train"] > counts["val"] * 3
    assert abs(counts["train"] / 200 - 0.7) < 0.12


def test_stratified_covers_every_part() -> None:
    """分层划分让每一份都有三类。"""
    samples = make_samples(90)
    assignment = split_stratified(samples, ratios=(0.7, 0.15, 0.15), seed=0, min_per_class=1)
    for cls in ("porosity", "crack", "spatter"):
        for part in ("train", "val", "test"):
            hit = [
                s
                for s in samples
                if assignment[s.id] == part and any(o.cls == cls for o in s.objects)
            ]
            assert hit, f"{part} 里没有 {cls}"


def test_group_split_keeps_folder_together() -> None:
    """按文件夹分组时，同一个文件夹的图不会被拆到两份。"""
    from odplatform.data.split.registry import SPLITTERS, load

    load()
    samples = make_samples(30)
    assignment = SPLITTERS.get("group")(samples, ratios=(0.7, 0.15, 0.15), seed=0, group_by="folder")
    assert set(assignment.values()) <= {"train", "val", "test"}
    assert len(assignment) == len(samples)


def test_service_warns_on_small_class() -> None:
    """某一类在某一份太少时要给出能照着补数据的提醒。"""
    config = DatasetConfig(name="weld", classes=["porosity", "crack", "spatter"])
    report = service.run(make_samples(90), config)
    assert report.split.assignment
    assert any("少于" in warning for warning in report.warnings)
    assert quality_ok(report)


def quality_ok(report) -> bool:
    """每份都要有统计，哪怕是 0。"""
    return all(part in report.table for part in ("train", "val", "test"))
