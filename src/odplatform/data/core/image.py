"""图片尺寸、EXIF 方向、能不能解码。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from odplatform.data.core.errors import ImageError

FORMATS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


@dataclass(frozen=True)
class ImageInfo:
    """一张图的尺寸。

    Attributes:
        width: 显示方向（EXIF 已转正）的宽。
        height: 显示方向的高。
        orientation: EXIF 里的方向标记，1 表示正常。
    """

    width: int
    height: int
    orientation: int = 1

    @property
    def rotated(self) -> bool:
        """这张图是不是需要转正才能看。"""
        return self.orientation in (6, 8, 5, 7)


def read_image_info(path: Path) -> ImageInfo:
    """只读文件头，拿到转正之后的宽高。

    只读文件头时一切正常、真解码才发现是截断的图，这种坑由 readable 检查负责，不在这里。

    Raises:
        ImageError: 文件读不开。
    """
    try:
        with Image.open(path) as image:
            orientation = int(image.getexif().get(274, 1) or 1)
            width, height = image.size
    except (OSError, ValueError) as exc:
        raise ImageError(f"读不出图片尺寸：{path.name}（{exc}）", hint="确认文件没有损坏") from None
    if orientation in (5, 6, 7, 8):
        width, height = height, width
    return ImageInfo(int(width), int(height), orientation)


def open_image(path: Path) -> Image.Image:
    """打开图片并按 EXIF 转正。调用方负责关闭。"""
    try:
        image = Image.open(path)
    except (OSError, ValueError) as exc:
        raise ImageError(f"打不开图片：{path.name}（{exc}）", hint="挑出坏图再跑") from None
    return ImageOps.exif_transpose(image)


def load_rgb(path: Path) -> Image.Image:
    """读成 RGB，EXIF 转正，返回新的图（不持有文件句柄）。"""
    with open_image(path) as image:
        return image.convert("RGB")


def decodable(path: Path) -> tuple[bool, str]:
    """能不能完整解码。返回（可以，说明）。"""
    try:
        with Image.open(path) as image:
            image.load()
        return True, ""
    except (OSError, ValueError) as exc:
        return False, str(exc)


def is_image(path: Path) -> bool:
    """按扩展名判断是不是图片。"""
    return path.suffix.lower() in FORMATS
