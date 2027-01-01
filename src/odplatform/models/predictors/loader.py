"""预测器的输入：路径和已解码的图都收。

单独一个文件，避免预测器实现反过来导入包（那样会绕成循环导入）。
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from odplatform.data.core.image import load_rgb


def read(item: Path | str | Image.Image) -> Image.Image:
    """把预测器的输入统一成 RGB 图。

    Args:
        item: 图片路径，或者已经打开的图。

    Returns:
        RGB 图。传进来的是图时返回副本，调用方那张不会被改动。
    """
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    return load_rgb(Path(item))
