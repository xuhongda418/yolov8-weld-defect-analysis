"""COCO 读取器：一个 JSON 管很多张图。

``images`` 里的 ``file_name`` 按身份和图片配对，配不上的图先跳过；
``bbox`` 写的是 [x, y, w, h]，绝对像素，本身就是 0 起算。
"""

from __future__ import annotations

import json
from pathlib import Path

from odplatform.data.convert.readers import _box, _missing_status, _sample, _size
from odplatform.data.convert.registry import READERS
from odplatform.data.convert.scan import Found, identity, scan, source_data
from odplatform.data.core.errors import AnnotationError
from odplatform.data.core.model import STATUS_LABELED, STATUS_NO_OBJECTS, Obj, Sample, SourceData


def _candidates(found: Found) -> list[Path]:
    """可能装着标注的那几个 JSON，越像越靠前。"""
    jsons = [p for p in found.others if p.suffix.lower() == ".json"]
    preferred = [p for p in jsons if p.name.lower().startswith("instances")]
    if preferred:
        return preferred
    nested = [p for p in jsons if p.parent.name.lower() in ("annotations", "annotation")]
    return nested or jsons


def _load(found: Found, path: Path) -> dict | None:
    """读一份 JSON；不像 COCO 的返回 None。

    Raises:
        AnnotationError: JSON 语法不对。
    """
    try:
        data = json.loads(found.read_text(path))
    except ValueError as exc:
        raise AnnotationError(
            f"JSON 读不懂：{found.where(path)}（{exc}）",
            hint="这个文件可能下载不完整，重新导出一份",
        ) from None
    if not isinstance(data, dict) or not isinstance(data.get("images"), list):
        return None
    return data


def _as_int(value: object, *, where: str, what: str) -> int:
    """JSON 里的一个整数 id。

    Raises:
        AnnotationError: 不是整数。
    """
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise AnnotationError(
            f"{what} 不是整数：{where}",
            hint="COCO 里的 image_id、category_id 都写整数",
        ) from None


@READERS.register("coco", description="COCO：一个 JSON 管很多张图，bbox 写 [x, y, w, h]")
def read_coco(src: Path, *, missing_label: str = "unlabeled") -> SourceData:
    """读 COCO 格式的标注。

    Args:
        src: 原始数据目录。
        missing_label: 有图没被任何 JSON 收录时算什么：``unlabeled`` 或 ``no_objects``。

    Returns:
        读出来的全部样本。

    Raises:
        AnnotationError: JSON 读不懂，或者 bbox、类别对不上。
        DataError: 目录里一张图都没有。
    """
    found = scan(src)
    loaded = [(p, d) for p in _candidates(found) if (d := _load(found, p)) is not None]
    if not loaded:
        raise AnnotationError(
            f"{found.root.as_posix()} 里没有 COCO 标注",
            hint="COCO 的 JSON 要含 images 一段，通常叫 instances_train.json 或放在 annotations/ 下",
        )

    by_key = {sid.rpartition(".")[0].lower(): sid for sid in found.images}
    by_name: dict[str, str] = {}
    for sid in found.images:
        by_name.setdefault(Path(sid).stem.lower(), sid)

    objects_by_sid: dict[str, list[Obj]] = {}
    seen: set[str] = set()
    absent = 0
    for path, data in loaded:
        where = found.where(path)
        categories: dict[int, str] = {}
        for item in data.get("categories") or []:
            cid = _as_int(item.get("id"), where=where, what="categories[].id")
            categories[cid] = str(item.get("name") or cid).strip() or str(cid)
        grouped: dict[int, list[dict]] = {}
        for ann in data.get("annotations") or []:
            grouped.setdefault(_as_int(ann.get("image_id"), where=where, what="annotations[].image_id"), []).append(ann)
        for entry in data.get("images") or []:
            file_name = str(entry.get("file_name") or "")
            if not file_name:
                continue
            sid = by_key.get(identity(Path(file_name)).rpartition(".")[0].lower()) or by_name.get(
                Path(file_name).stem.lower()
            )
            if sid is None:
                absent += 1
                continue
            bucket = objects_by_sid.setdefault(sid, [])
            image_id = _as_int(entry.get("id"), where=where, what="images[].id")
            for ann in grouped.get(image_id, []):
                bbox = list(ann.get("bbox") or [])
                if len(bbox) < 4:
                    raise AnnotationError(
                        f"bbox 要四个数：{where}",
                        hint="COCO 的 bbox 写成 [x, y, w, h]，单位是像素",
                    )
                try:
                    x, y, w, h = (float(v) for v in bbox[:4])
                except (TypeError, ValueError):
                    raise AnnotationError(
                        f"bbox 里有不是数字的值：{where}",
                        hint="COCO 的 bbox 写成 [x, y, w, h]，四个都是数字",
                    ) from None
                cid = _as_int(ann.get("category_id"), where=where, what="annotations[].category_id")
                if cid not in categories:
                    raise AnnotationError(
                        f"category_id {cid} 在 categories 里没有：{where}",
                        hint="categories 要把用到的每个类别都列出来",
                    )
                bucket.append(Obj(categories[cid], _box(x, y, x + w, y + h)))
            seen.add(sid)

    samples: list[Sample] = []
    for sid, image in found.images.items():
        width, height = _size(image)
        if sid in seen:
            objects = objects_by_sid.get(sid, [])
            status = STATUS_LABELED if objects else STATUS_NO_OBJECTS
        else:
            objects, status = [], _missing_status(missing_label)
        samples.append(_sample(sid, image, width, height, status, objects))

    result = source_data(found, samples, "coco")
    if absent:
        result.notes.append(f"{absent} 张图在 JSON 里有记录、磁盘上找不到，已跳过")
    return result
