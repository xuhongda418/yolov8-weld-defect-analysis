"""一个文件夹里的图。

离线批量推理最常用的帧源：按路径排序，跑到哪张算哪张，结果顺序每次都一样。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from odplatform.common import paths
from odplatform.common.errors import DataError
from odplatform.data.core.image import is_image
from odplatform.infer.frames import FRAME_SOURCES, Frame
from odplatform.infer.sources.image import read_image


@FRAME_SOURCES.register("folder", description="一个文件夹里的图，按路径排序一张一张交出来")
def folder(*, path: str, limit: int = 0, pattern: str = "**/*") -> Iterator[Frame]:
    """把一个文件夹里的图当成帧源。

    Args:
        path: 文件夹；相对路径从工作区根目录算。
        limit: 最多交几帧，0 表示全部。
        pattern: 找图的通配符，默认递归。

    Yields:
        一张图一帧，帧号按路径顺序从 0 起。

    Raises:
        DataError: 文件夹不在、里面没有图，或者某张图解不开。
    """
    root = Path(path).expanduser()
    root = root if root.is_absolute() else paths.get_workspace() / root
    if not root.is_dir():
        raise DataError(
            f"找不到文件夹：{path}",
            hint="路径写错了？相对路径从工作区根目录算，例如 data/raw/weld",
        )
    files = sorted(item for item in root.glob(pattern) if item.is_file() and is_image(item))
    if not files:
        raise DataError(
            f"{paths.display(root)} 里没有图片",
            hint=f"换个 pattern（现在是 {pattern}），或者确认图已经解压到这里",
        )
    if limit > 0:
        files = files[:limit]
    for index, file in enumerate(files):
        yield Frame(index, read_image(file), file.relative_to(root).as_posix(), meta={"path": file.as_posix()})
