"""把样本和划分导成训练框架直接能读的 YOLO 目录。

导出目录是训练的唯一入口：图按份放好、标签按份放好、data.yaml 指向它们。
写 data.yaml 的时候把 path 写成绝对路径，换个工作目录执行训练也不会找不到图。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.common import fileio
from odplatform.data.convert.writers import _relative_id, _yolo_lines
from odplatform.data.core.model import PARTS, Sample, Split


def export_yolo(
    samples: list[Sample],
    split: Split,
    out_dir: Path,
    *,
    classes: list[str],
    display_names: dict[str, str] | None = None,
) -> dict:
    """导出成 YOLO 目录：images/{train,val,test}/、labels/{train,val,test}/、data.yaml。

    Args:
        samples: 样本。
        split: 划分；只导出这里出现过的样本。
        out_dir: 导出目录，不存在会建。
        classes: 类别表，顺序就是编号。
        display_names: 类别名 → 画在图上的中文，给了就一起写进 data.yaml。

    Returns:
        ``{"images": 图数, "objects": 目标数, "missing": 原图找不到的张数,
        "data_yaml": data.yaml 的路径, "parts": {份: 张数}}``。
    """
    index = {name: position for position, name in enumerate(classes)}
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    for part in PARTS:
        fileio.ensure_dir(images_dir / part)
        fileio.ensure_dir(labels_dir / part)

    counts = {part: 0 for part in PARTS}
    images = objects = missing = 0
    for sample in samples:
        part = split.assignment.get(sample.id)
        if part is None:
            continue
        source = Path(sample.path)
        if not source.is_file():
            missing += 1
            continue
        rel = _relative_id(sample, part)
        fileio.copy_atomic(source, images_dir / part / rel)
        lines, _ = _yolo_lines(sample, index)
        fileio.atomic_write_text(
            labels_dir / part / rel.with_suffix(".txt"),
            "".join(f"{line}\n" for line in lines),
        )
        images += 1
        objects += len(lines)
        counts[part] = counts.get(part, 0) + 1

    data: dict = {"path": out_dir.resolve().as_posix()}
    for part in PARTS:
        data[part] = f"images/{part}" if counts.get(part) else ""
    data["nc"] = len(classes)
    data["names"] = list(classes)
    if display_names:
        data["display_names"] = dict(display_names)
    yaml_path = fileio.write_yaml(out_dir / "data.yaml", data)
    return {
        "images": images,
        "objects": objects,
        "missing": missing,
        "data_yaml": yaml_path.as_posix(),
        "parts": counts,
    }
