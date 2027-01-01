"""LabelMe 读取器：一张图配一个 JSON。

``rectangle`` 取两个对角点，``polygon`` 取外接矩形；点、线、圆这类形状对检测没用，跳过并记一笔。
"""

from __future__ import annotations

import json
from pathlib import Path

from odplatform.data.convert.readers import _box, _missing_status, _sample, _size
from odplatform.data.convert.registry import READERS
from odplatform.data.convert.scan import Found, identity, scan, source_data
from odplatform.data.core.errors import AnnotationError
from odplatform.data.core.model import STATUS_LABELED, STATUS_NO_OBJECTS, Obj, Sample, SourceData

SHAPES = ("rectangle", "polygon")


def _load(found: Found, path: Path) -> dict | None:
    """读一份 JSON；不像 LabelMe 标注的返回 None。

    Raises:
        AnnotationError: JSON 语法不对。
    """
    try:
        data = json.loads(found.read_text(path))
    except ValueError as exc:
        raise AnnotationError(
            f"JSON 读不懂：{found.where(path)}（{exc}）",
            hint="LabelMe 的 JSON 里应该有 shapes 一段，确认文件没有损坏",
        ) from None
    if not isinstance(data, dict) or not isinstance(data.get("shapes"), list):
        return None
    return data


def _int_or_none(value: object) -> int | None:
    """JSON 里的宽高，读不出来就给 None（交给图片文件头顶上）。"""
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


@READERS.register("labelme", description="LabelMe：一张图一个 JSON，polygon 取外接矩形")
def read_labelme(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读 LabelMe 格式的标注。

    Args:
        src: 原始数据目录。
        missing_label: 有图没有 JSON 时算什么：``unlabeled``（没标）或 ``no_objects``（确认无目标）。

    Returns:
        读出来的全部样本。

    Raises:
        AnnotationError: JSON 读不懂，或者 shape 里缺 label、坐标不是数字。
        DataError: 目录里一张图都没有。
    """
    found = scan(src)
    trees: dict[Path, dict] = {}
    by_key: dict[str, Path] = {}
    by_name: dict[str, Path] = {}
    for path in (p for p in found.others if p.suffix.lower() == ".json"):
        data = _load(found, path)
        if data is None:
            continue
        trees[path] = data
        by_key.setdefault(identity(Path(found.where(path))).rpartition(".")[0].lower(), path)
        by_name.setdefault(path.stem.lower(), path)

    skipped = 0
    samples: list[Sample] = []
    for sid, image in found.images.items():
        json_path = by_key.get(sid.rpartition(".")[0].lower()) or by_name.get(image.stem.lower())
        if json_path is None:
            width, height = _size(image)
            samples.append(_sample(sid, image, width, height, _missing_status(missing_label), []))
            continue
        data = trees[json_path]
        width, height = _size(image, _int_or_none(data.get("imageWidth")), _int_or_none(data.get("imageHeight")))
        where = found.where(json_path)
        objects: list[Obj] = []
        for shape in data.get("shapes") or []:
            kind = str(shape.get("shape_type") or "polygon").lower()
            points = shape.get("points") or []
            if kind not in SHAPES or len(points) < 2:
                skipped += 1
                continue
            label = str(shape.get("label") or "").strip()
            if not label:
                raise AnnotationError(
                    f"有一个 shape 没写 label：{where}",
                    hint="每个 shape 都要有 label，写法要和类别表里的类别一致",
                )
            try:
                xs = [float(point[0]) for point in points]
                ys = [float(point[1]) for point in points]
            except (IndexError, TypeError, ValueError):
                raise AnnotationError(
                    f"points 里不是坐标：{where}",
                    hint="points 写成 [[x, y], …]，单位是像素",
                ) from None
            objects.append(Obj(label, _box(min(xs), min(ys), max(xs), max(ys))))
        status = STATUS_LABELED if objects else STATUS_NO_OBJECTS
        samples.append(_sample(sid, image, width, height, status, objects))

    result = source_data(found, samples, "labelme")
    if skipped:
        result.notes.append(f"{skipped} 个点、线、圆之类的 shape 对检测没用，已跳过")
    return result
