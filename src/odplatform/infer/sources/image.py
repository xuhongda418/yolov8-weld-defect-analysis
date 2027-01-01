"""一张图。

试跑配置、验收新模型、给讲义配图都用它，跑完一秒不到。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from PIL import Image

from odplatform.common import paths
from odplatform.common.errors import DataError
from odplatform.data.core.image import load_rgb
from odplatform.infer.frames import FRAME_SOURCES, Frame


@FRAME_SOURCES.register("image", description="一张图：只交出一帧，用来试跑")
def image(*, path: str) -> Iterator[Frame]:
    """把一张图当成帧源。

    Args:
        path: 图片路径。只有一帧，所以没有 limit。

    Yields:
        一帧，帧号 0、时间戳 0。

    Raises:
        DataError: 文件不在，或者解不开码。
    """
    file = _absolute(path)
    yield Frame(0, read_image(file), file.name, meta={"path": Path(file).as_posix()})


def read_image(file: Path) -> Image.Image:
    """读一张图；坏了就说清楚要挑出去。

    Args:
        file: 图片路径。

    Raises:
        DataError: 读不开或者解不了码。
    """
    try:
        return load_rgb(file)
    except (OSError, ValueError, DataError) as exc:
        raise DataError(
            f"这张图解不开：{paths.display(file)}（{exc}）",
            hint="挑出去再跑：把它从这批图里移走，或者重新导出一次",
        ) from None


def _absolute(path: str) -> Path:
    """相对路径从工作区算。"""
    file = Path(path).expanduser()
    return file if file.is_absolute() else paths.get_workspace() / file
