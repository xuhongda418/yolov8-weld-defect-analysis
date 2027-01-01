"""VOC 读取器：每张图配一个 XML。

VOC 的坐标从 1 起算，这里统一减 1，换成和别处一样的 0 起算。
``filename`` 写得和图对不上时按图片主名配对，``<size>`` 缺了就读图片文件头。
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

from odplatform.data.convert.readers import _box, _missing_status, _sample, _size
from odplatform.data.convert.registry import READERS
from odplatform.data.convert.scan import Found, identity, scan, source_data
from odplatform.data.core.errors import AnnotationError
from odplatform.data.core.model import STATUS_LABELED, STATUS_NO_OBJECTS, Obj, Sample, SourceData


def _parse(found: Found, xml: Path) -> ElementTree.Element:
    """把一份 XML 读成树。

    Raises:
        AnnotationError: XML 语法不对。
    """
    try:
        return ElementTree.fromstring(found.read_text(xml))
    except ElementTree.ParseError as exc:
        raise AnnotationError(
            f"XML 读不懂：{found.where(xml)}（{exc}）",
            hint="用浏览器打开这个文件，看看标签是不是没闭合",
        ) from None


def _int_or_none(text: str | None) -> int | None:
    """标注里的整数，读不出来就给 None（交给图片文件头顶上）。"""
    try:
        return int(float(str(text).strip()))
    except (TypeError, ValueError):
        return None


def _number(text: str | None, *, where: str, what: str) -> float:
    """框上的一个数字。

    Raises:
        AnnotationError: 不是数字。
    """
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        raise AnnotationError(
            f"{what} 不是数字：{where}",
            hint="bndbox 里的 xmin、ymin、xmax、ymax 都要写数字（VOC 从 1 起算）",
        ) from None


@READERS.register("voc", description="VOC：每张图一个 XML，坐标从 1 起算")
def read_voc(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读 VOC 格式的标注。

    Args:
        src: 原始数据目录。
        missing_label: 有图没有 XML 时算什么：``unlabeled``（没标）或 ``no_objects``（确认无目标）。

    Returns:
        读出来的全部样本。

    Raises:
        AnnotationError: XML 读不懂，或者框的坐标写坏了。
        DataError: 目录里一张图都没有。
    """
    found = scan(src)
    trees: dict[Path, ElementTree.Element] = {}
    by_key: dict[str, Path] = {}
    by_name: dict[str, Path] = {}
    for xml in (p for p in found.others if p.suffix.lower() == ".xml"):
        element = _parse(found, xml)
        trees[xml] = element
        by_key.setdefault(identity(Path(found.where(xml))).rpartition(".")[0].lower(), xml)
        declared = (element.findtext("filename") or "").strip()
        if declared:
            by_name.setdefault(Path(declared).stem.lower(), xml)

    samples: list[Sample] = []
    for sid, image in found.images.items():
        xml = by_key.get(sid.rpartition(".")[0].lower()) or by_name.get(image.stem.lower())
        if xml is None:
            width, height = _size(image)
            samples.append(_sample(sid, image, width, height, _missing_status(missing_label), []))
            continue
        element = trees[xml]
        width, height = _size(
            image,
            _int_or_none(element.findtext("size/width")),
            _int_or_none(element.findtext("size/height")),
        )
        objects: list[Obj] = []
        where = found.where(xml)
        for node in element.iter("object"):
            name = (node.findtext("name") or "").strip()
            if not name:
                raise AnnotationError(
                    f"有一个 object 没写 name：{where}",
                    hint="每个 object 都要有 <name>，类别名要和类别表里的写法一致",
                )
            bndbox = node.find("bndbox")
            if bndbox is None:
                raise AnnotationError(
                    f"object 没有 bndbox：{where}",
                    hint="VOC 的框写在 <bndbox> 里的 xmin、ymin、xmax、ymax",
                )
            x1 = _number(bndbox.findtext("xmin"), where=where, what="xmin") - 1
            y1 = _number(bndbox.findtext("ymin"), where=where, what="ymin") - 1
            x2 = _number(bndbox.findtext("xmax"), where=where, what="xmax") - 1
            y2 = _number(bndbox.findtext("ymax"), where=where, what="ymax") - 1
            objects.append(Obj(name, _box(x1, y1, x2, y2)))
        status = STATUS_LABELED if objects else STATUS_NO_OBJECTS
        samples.append(_sample(sid, image, width, height, status, objects))

    return source_data(found, samples, "voc")
