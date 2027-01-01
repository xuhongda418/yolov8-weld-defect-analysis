"""COCO 写出器：一个 instances.json 装下 images、annotations、categories 三段。

只写标注，不搬图——训练读的是 dataset 版本里的导出目录，这里图只是多占一份磁盘。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.common import fileio, logs
from odplatform.common.naming import stamp
from odplatform.data.convert.registry import WRITERS
from odplatform.data.convert.writers import _relative_id, _write_meta
from odplatform.data.core.model import Sample


@WRITERS.register("coco", description="COCO：一个 instances.json 装下全部图、框与类别")
def write_coco(
    samples: list[Sample],
    out: Path,
    *,
    classes: list[str],
    parts: dict[str, str] | None = None,
) -> dict:
    """写 COCO 检测格式。

    Args:
        samples: 样本。
        out: 输出目录，不存在会建。
        classes: 类别表，编号从 1 起（COCO 的写法）。
        parts: 样本身份 → 份名；给了就写进 file_name 的前缀里。

    Returns:
        ``{"images": 图数, "objects": 目标数, "files": 文件数, "out": 输出目录}``。
    """
    index = {name: position + 1 for position, name in enumerate(classes)}
    images: list[dict] = []
    annotations: list[dict] = []
    dropped = 0
    for number, sample in enumerate(samples, start=1):
        part = (parts or {}).get(sample.id)
        rel = _relative_id(sample, part)
        file_name = Path(part, *rel.parts).as_posix() if part else rel.as_posix()
        images.append(
            {
                "id": number,
                "file_name": file_name,
                "width": int(sample.width),
                "height": int(sample.height),
            }
        )
        for obj in sample.objects:
            category_id = index.get(obj.cls)
            box = obj.box.clip(sample.width, sample.height)
            if category_id is None or box.width <= 0 or box.height <= 0:
                dropped += 1
                continue
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": number,
                    "category_id": category_id,
                    "bbox": [round(box.x1, 2), round(box.y1, 2), round(box.width, 2), round(box.height, 2)],
                    "area": round(box.area, 2),
                    "iscrowd": 0,
                }
            )
    payload = {
        "info": {"description": "odplatform 转换产出", "date_created": stamp()},
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": position + 1, "name": name, "supercategory": ""}
            for position, name in enumerate(classes)
        ],
    }
    fileio.write_json(out / "instances.json", payload)
    _write_meta(out, classes=classes, images=len(images), objects=len(annotations))
    if dropped:
        logs.info("写出 coco 时跳过 %d 个目标：类别不在类别表里，或者框裁完没有面积", dropped)
    return {
        "images": len(images),
        "objects": len(annotations),
        "files": 2,
        "out": out.as_posix(),
    }
