"""VOC 写出器：Annotations/*.xml 配 JPEGImages/。

统一表示是从 0 起算的，VOC 从 1 起算，所以写回去的时候每个坐标都加 1，
再裁到图片范围内——有些老工具对越界的框会直接报错。
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

from odplatform.common import fileio, logs
from odplatform.data.convert.registry import WRITERS
from odplatform.data.convert.writers import _relative_id, _write_meta
from odplatform.data.core.model import Obj, Sample


def _annotation_xml(sample: Sample, filename: str, objects: list[Obj]) -> str:
    """一份 VOC 标注文件的文字。"""
    root = ElementTree.Element("annotation")
    ElementTree.SubElement(root, "folder").text = "JPEGImages"
    ElementTree.SubElement(root, "filename").text = filename
    size = ElementTree.SubElement(root, "size")
    ElementTree.SubElement(size, "width").text = str(sample.width)
    ElementTree.SubElement(size, "height").text = str(sample.height)
    ElementTree.SubElement(size, "depth").text = "3"
    ElementTree.SubElement(root, "segmented").text = "0"
    for obj in objects:
        box = obj.box.clip(sample.width, sample.height)
        node = ElementTree.SubElement(root, "object")
        ElementTree.SubElement(node, "name").text = obj.cls
        ElementTree.SubElement(node, "pose").text = "Unspecified"
        ElementTree.SubElement(node, "truncated").text = "0"
        ElementTree.SubElement(node, "difficult").text = "0"
        bndbox = ElementTree.SubElement(node, "bndbox")
        for key, value in (
            ("xmin", round(box.x1) + 1),
            ("ymin", round(box.y1) + 1),
            ("xmax", round(box.x2) + 1),
            ("ymax", round(box.y2) + 1),
        ):
            limit = sample.width if key.startswith("x") else sample.height
            ElementTree.SubElement(bndbox, key).text = str(int(min(max(value, 1), limit)))
    ElementTree.indent(root, space="  ")
    return ElementTree.tostring(root, encoding="unicode") + "\n"


@WRITERS.register("voc", description="VOC：Annotations/*.xml 配 JPEGImages/，坐标从 1 起算")
def write_voc(
    samples: list[Sample],
    out: Path,
    *,
    classes: list[str],
    parts: dict[str, str] | None = None,
) -> dict:
    """写 VOC 格式的标注，图复制到 JPEGImages/。

    Args:
        samples: 样本。
        out: 输出目录，不存在会建。
        classes: 类别表；不在表里的目标跳过。
        parts: 样本身份 → 份名；给了就在 Annotations/ 和 JPEGImages/ 下再分一层。

    Returns:
        ``{"images": 图数, "objects": 目标数, "files": 文件数, "out": 输出目录}``。
    """
    known = set(classes)
    fileio.ensure_dir(out)
    images = objects = files = dropped = 0
    for sample in samples:
        part = (parts or {}).get(sample.id)
        base = Path(part) if part else Path()
        rel = _relative_id(sample, part)
        kept = [
            obj
            for obj in sample.objects
            if obj.cls in known and obj.box.clip(sample.width, sample.height).area > 0
        ]
        dropped += len(sample.objects) - len(kept)
        fileio.copy_atomic(Path(sample.path), out / "JPEGImages" / base / rel)
        fileio.atomic_write_text(
            out / "Annotations" / base / rel.with_suffix(".xml"),
            _annotation_xml(sample, rel.as_posix(), kept),
        )
        images += 1
        objects += len(kept)
        files += 2
    _write_meta(out, classes=classes, images=images, objects=objects)
    files += 1
    if dropped:
        logs.info("写出 voc 时跳过 %d 个目标：类别不在类别表里，或者框裁完没有面积", dropped)
    return {"images": images, "objects": objects, "files": files, "out": out.as_posix()}
