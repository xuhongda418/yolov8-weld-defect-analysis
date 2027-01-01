"""四个读取器：VOC、COCO、YOLO、LabelMe。

每个文件只做一件事：把一种标注读成统一表示。读取器不判断类别名对不对，
那由质检里的 classes 检查负责；坐标一律换成从 0 起算的绝对像素，精确到 0.01。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.data.core.image import read_image_info
from odplatform.data.core.model import STATUS_NO_OBJECTS, STATUS_UNLABELED, Box, Obj, Sample


def _box(x1: float, y1: float, x2: float, y2: float) -> Box:
    """拼一个框，坐标四舍五入到 0.01。"""
    return Box(round(float(x1), 2), round(float(y1), 2), round(float(x2), 2), round(float(y2), 2))


def _size(image: Path, width: int | None = None, height: int | None = None) -> tuple[int, int]:
    """图片的宽高：标注里写了就用标注的，没写就读文件头。"""
    if width and height and width > 0 and height > 0:
        return int(width), int(height)
    info = read_image_info(image)
    return info.width, info.height


def _sample(
    sid: str,
    image: Path,
    width: int,
    height: int,
    status: str,
    objects: list[Obj],
) -> Sample:
    """拼一个样本，路径写成绝对路径的正斜杠形式。"""
    return Sample(
        id=sid,
        width=int(width),
        height=int(height),
        status=status,
        objects=tuple(objects),
        path=image.resolve().as_posix(),
    )


def _missing_status(missing_label: str) -> str:
    """有图没有标注时算什么：没标，还是确认无目标。"""
    return STATUS_NO_OBJECTS if missing_label == "no_objects" else STATUS_UNLABELED


from odplatform.data.convert.readers import coco, labelme, voc, yolo  # noqa: E402,F401
