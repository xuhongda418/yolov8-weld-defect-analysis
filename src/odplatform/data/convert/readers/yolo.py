"""YOLO 读取器：每张图配一个 txt，每行写 类别 cx cy w h，后四个是比例。

空 txt 表示“确认没有目标”，没有 txt 才是“还没标”，两者要分开——
负样本是训练时的宝贝，不能和未标注混在一起。
"""

from __future__ import annotations

from pathlib import Path

import yaml

from odplatform.data.convert.readers import _box, _missing_status, _sample, _size
from odplatform.data.convert.registry import READERS
from odplatform.data.convert.scan import Found, scan, source_data
from odplatform.data.core.errors import AnnotationError, ConfigError
from odplatform.data.core.model import STATUS_LABELED, STATUS_NO_OBJECTS, Obj, Sample, SourceData

IMAGE_DIRS = ("images", "image", "imgs", "img")


def _names_of(text: str) -> list[str]:
    """data.yaml 里的 names，列表和 {编号: 类别} 两种写法都认。"""
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        return []
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, dict):
        try:
            keys = sorted(names, key=lambda k: int(k))
        except (TypeError, ValueError):
            keys = sorted(names, key=str)
        return [str(names[k]).strip() for k in keys if str(names[k]).strip()]
    if isinstance(names, list):
        return [str(name).strip() for name in names if str(name).strip()]
    return []


def _class_names(found: Found) -> list[str]:
    """类别名：先找 classes.txt，再找 data.yaml 的 names。

    Raises:
        ConfigError: 两样都没找到，或者都是空的。
    """
    for path in sorted(
        (p for p in found.others if p.name.lower() == "classes.txt"),
        key=lambda p: (len(p.parts), p.as_posix()),
    ):
        names = [line.strip() for line in found.read_text(path).splitlines() if line.strip()]
        if names:
            return names
    for path in sorted(
        (p for p in found.others if p.name.lower() in ("data.yaml", "data.yml")),
        key=lambda p: (len(p.parts), p.as_posix()),
    ):
        names = _names_of(found.read_text(path))
        if names:
            return names
    raise ConfigError(
        f"YOLO 数据里没有类别名：{found.root.as_posix()}",
        hint="在数据目录放一份 classes.txt（一行一个类别），或者让 data.yaml 里写上 names",
    )


def _label_file(found: Found, sid: str, image: Path) -> Path | None:
    """找这张图的 txt：同目录、images 换成 labels、或者根下的 labels/。"""
    rel = Path(found.where(image))
    candidates = [image.with_suffix(".txt")]
    segments = list(rel.parts)
    for index, part in enumerate(segments[:-1]):
        if part.lower() in IMAGE_DIRS:
            swapped = list(segments)
            swapped[index] = "labels"
            candidates.append(found.root / Path(*swapped).with_suffix(".txt"))
            break
    candidates.append(found.root / "labels" / Path(sid).with_suffix(".txt"))
    return next((path for path in candidates if path.is_file()), None)


@READERS.register("yolo", description="YOLO：每张图一个 txt，每行 类别 cx cy w h（比例）")
def read_yolo(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读 YOLO 检测格式的标注。

    Args:
        src: 原始数据目录。
        missing_label: 有图没有 txt 时算什么：``unlabeled``（没标）或 ``no_objects``（确认无目标）。

    Returns:
        读出来的全部样本。

    Raises:
        ConfigError: 找不到类别名。
        AnnotationError: txt 里的行写法不对。
        DataError: 目录里一张图都没有。
    """
    found = scan(src)
    names = _class_names(found)
    unknown: set[int] = set()
    no_label = 0
    samples: list[Sample] = []
    for sid, image in found.images.items():
        width, height = _size(image)
        label = _label_file(found, sid, image)
        if label is None:
            no_label += 1
            samples.append(_sample(sid, image, width, height, _missing_status(missing_label), []))
            continue
        where = found.where(label)
        objects: list[Obj] = []
        for number, line in enumerate(found.read_text(label).splitlines(), start=1):
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise AnnotationError(
                    f"第 {number} 行写了 {len(fields)} 个数：{where}",
                    hint="检测用的 txt 每行只写 5 个：类别 cx cy w h",
                )
            try:
                index = int(fields[0])
                cx, cy, box_w, box_h = (float(value) for value in fields[1:])
            except ValueError:
                raise AnnotationError(
                    f"第 {number} 行读不出数字：{where}",
                    hint="每行写 类别 cx cy w h，类别是整数编号，后四个是 0 到 1 的比例",
                ) from None
            if 0 <= index < len(names):
                name = names[index]
            else:
                name = str(index)  # 名字未知先按编号记，质检时会提示“类别不在表里”
                unknown.add(index)
            x1 = (cx - box_w / 2) * width
            y1 = (cy - box_h / 2) * height
            x2 = (cx + box_w / 2) * width
            y2 = (cy + box_h / 2) * height
            objects.append(Obj(name, _box(x1, y1, x2, y2)))
        status = STATUS_LABELED if objects else STATUS_NO_OBJECTS
        samples.append(_sample(sid, image, width, height, status, objects))

    result = source_data(found, samples, "yolo")
    if unknown:
        listed = "、".join(str(index) for index in sorted(unknown))
        result.notes.append(f"类别编号 {listed} 在 classes.txt / data.yaml 里没有，先按编号记")
    if no_label:
        result.notes.append(f"{no_label} 张图没有 txt，按 {missing_label} 处理")
    return result
