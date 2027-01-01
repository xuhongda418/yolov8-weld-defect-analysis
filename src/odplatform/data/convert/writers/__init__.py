"""三个写出器：YOLO、VOC、COCO。

统一签名 ``write_xxx(samples, out, *, classes, parts=None) -> dict``，返回
``{"images": 写出的图数, "objects": 写出的目标数, "files": 写出的文件数, "out": 输出目录}``。
每个写出器都在输出目录留一份 ``_meta.json``，写明这次写出的时间、类别表和数量。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.common import fileio
from odplatform.common.naming import stamp
from odplatform.data.core.model import Sample
from odplatform.data.core.origin import part_of


def _write_meta(out: Path, *, classes: list[str], images: int, objects: int) -> Path:
    """在输出目录留一份这次写出的记录。"""
    return fileio.write_json(
        out / "_meta.json",
        {"written_at": stamp(), "classes": list(classes), "images": images, "objects": objects},
    )


def _relative_id(sample: Sample, part: str | None) -> Path:
    """样本在输出目录里的相对路径；身份自带的那一段份名去掉，免得写出一层层 train/train。"""
    segments = sample.id.split("/")
    if part and len(segments) > 1 and part_of(sample.id) == part:
        segments = segments[1:]
    return Path(*segments)


def _yolo_lines(sample: Sample, index: dict[str, int]) -> tuple[list[str], int]:
    """一张图的标签行，以及被丢掉的目标数（类别不在表里、或框裁完没有面积）。"""
    lines: list[str] = []
    dropped = 0
    if sample.width <= 0 or sample.height <= 0:
        return lines, len(sample.objects)
    for obj in sample.objects:
        cls = index.get(obj.cls)
        box = obj.box.clip(sample.width, sample.height)
        if cls is None or box.width <= 0 or box.height <= 0:
            dropped += 1
            continue
        lines.append(
            f"{cls} {box.cx / sample.width:.6f} {box.cy / sample.height:.6f}"
            f" {box.width / sample.width:.6f} {box.height / sample.height:.6f}"
        )
    return lines, dropped


from odplatform.data.convert.writers import coco, voc, yolo  # noqa: E402,F401
