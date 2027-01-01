"""YOLO 写出器：images/ 与 labels/ 成对，另附 classes.txt 与 data.yaml。

给了 parts 就按 train/val/test 分子目录，没给就平铺。图一律复制：链接会在原始数据
被挪走之后留下空目录，复制多占的那点空间比“训练时图不见了”好处理。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.common import fileio, logs
from odplatform.data.convert.registry import WRITERS
from odplatform.data.convert.writers import _relative_id, _write_meta, _yolo_lines
from odplatform.data.core.model import PARTS, Sample


def _data_yaml(out: Path, classes: list[str], parts: dict[str, str] | None) -> dict:
    """data.yaml 的内容：字段顺序固定，缺的份写空字符串。"""
    data: dict = {"path": out.resolve().as_posix()}
    if parts:
        present = set(parts.values())
        for part in PARTS:
            data[part] = f"images/{part}" if part in present else ""
    else:
        data["train"] = "images"
    data["nc"] = len(classes)
    data["names"] = list(classes)
    return data


@WRITERS.register("yolo", description="YOLO：images/ 与 labels/ 成对，附 classes.txt 与 data.yaml")
def write_yolo(
    samples: list[Sample],
    out: Path,
    *,
    classes: list[str],
    parts: dict[str, str] | None = None,
) -> dict:
    """写 YOLO 检测格式。

    Args:
        samples: 样本。
        out: 输出目录，不存在会建。
        classes: 类别表，顺序就是编号。
        parts: 样本身份 → 份名；给了就按 train/val/test 分子目录。

    Returns:
        ``{"images": 图数, "objects": 目标数, "files": 文件数, "out": 输出目录}``。
    """
    index = {name: position for position, name in enumerate(classes)}
    fileio.ensure_dir(out)
    images = objects = files = dropped = 0
    for sample in samples:
        part = (parts or {}).get(sample.id)
        base = Path(part) if part else Path()
        rel = _relative_id(sample, part)
        fileio.copy_atomic(Path(sample.path), out / "images" / base / rel)
        lines, lost = _yolo_lines(sample, index)
        dropped += lost
        objects += len(lines)
        fileio.atomic_write_text(
            out / "labels" / base / rel.with_suffix(".txt"),
            "".join(f"{line}\n" for line in lines),
        )
        images += 1
        files += 2
    fileio.atomic_write_text(out / "classes.txt", "".join(f"{name}\n" for name in classes))
    fileio.write_yaml(out / "data.yaml", _data_yaml(out, classes, parts))
    _write_meta(out, classes=classes, images=images, objects=objects)
    files += 3
    if dropped:
        logs.info("写出 yolo 时跳过 %d 个目标：类别不在类别表里，或者框裁完没有面积", dropped)
    return {"images": images, "objects": objects, "files": files, "out": out.as_posix()}
