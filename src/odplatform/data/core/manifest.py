"""样本清单与划分文件。

一行一个样本，写进 ``manifest.jsonl``；划分写进 ``split.json``，训练和评估只读它，
不许临时划分——两次训练的成绩能放在一起比，靠的就是这一条。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.common import fileio
from odplatform.data.core.model import Sample, Split

MANIFEST = "manifest.jsonl"
SPLIT = "split.json"


def write_manifest(path: Path, samples: list[Sample]) -> Path:
    """写样本清单。"""
    return fileio.write_jsonl(path, (s.to_dict() for s in samples))


def read_manifest(path: Path) -> list[Sample]:
    """读样本清单。"""
    return [Sample.from_dict(row) for row in fileio.read_jsonl(path)]


def write_split(path: Path, split: Split) -> Path:
    """写划分。"""
    return fileio.write_json(path, split.to_dict())


def read_split(path: Path) -> Split:
    """读划分。"""
    return Split.from_dict(fileio.read_json(path))


def index(samples: list[Sample]) -> dict[str, Sample]:
    """样本身份 → 样本。"""
    return {s.id: s for s in samples}
