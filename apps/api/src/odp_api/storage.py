"""图片落地：原图与画好框的图。

目录按日期分：``var/api/images/<YYYYMMDD>/<记录编号>_original.<扩展名>`` 与 ``_rendered.jpg``。
记录里只存相对工作区的路径，工作区搬走之后数据库还能对上。
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

from PIL import Image

from odplatform.common import fileio, paths
from odplatform.common.errors import UsageError
from odplatform.common.naming import now, rel
from odplatform.data.core.image import FORMATS

IMAGES = "images"
RENDERED_SUFFIX = ".jpg"
QUALITY = 88


def day_dir(moment: datetime | None = None) -> Path:
    """某一天的原图目录。"""
    return paths.var_dir("api", IMAGES, (moment or now()).strftime("%Y%m%d"))


def suffix_of(filename: str) -> str:
    """按文件名取扩展名，顺便挡掉不是图片的东西。

    Raises:
        UsageError: 扩展名不在支持列表里。
    """
    suffix = Path(filename or "").suffix.lower()
    if suffix not in FORMATS:
        raise UsageError(
            f"不认识的文件类型：{filename or '未命名'}",
            hint=f"只收图片：{'、'.join(FORMATS)}；压缩包请走批量接口",
        )
    return suffix


def save_original(record_id: str, data: bytes, *, suffix: str, moment: datetime | None = None) -> Path:
    """存原图，返回绝对路径。"""
    path = day_dir(moment) / f"{record_id}_original{suffix.lower()}"
    return fileio.atomic_write_bytes(path, data)


def save_rendered(record_id: str, image: Image.Image, moment: datetime | None = None) -> Path:
    """存画好框的图（一律 JPEG，页面上够看又省地方）。"""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=QUALITY, optimize=True)
    path = day_dir(moment) / f"{record_id}_rendered{RENDERED_SUFFIX}"
    return fileio.atomic_write_bytes(path, buffer.getvalue())


def relative(path: Path) -> str:
    """写进数据库的路径：相对工作区，统一用斜杠。"""
    return rel(path, paths.get_workspace())


def resolve(stored: str) -> Path:
    """数据库里的路径还原成绝对路径。"""
    path = Path(stored or "")
    return path if path.is_absolute() else paths.get_workspace() / path
