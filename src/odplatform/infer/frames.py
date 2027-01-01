"""帧源：任何能交出图的东西，都长成 Frame。

约定只有一条：每个帧源只负责“交出 Frame”——打开文件、读摄像头、按原速出帧都是它自己的事，
它不知道下游有谁在推理，也不知道结果写去哪里。所以换一个帧源（图片、文件夹、视频、
摄像头、RTSP）只改配置里的一个 type，推理、绘制、输出一行都不用动。
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from odplatform.common.errors import ConfigError
from odplatform.common.registry import make

#: 帧源注册表：配置里写 type，这里找实现。
FRAME_SOURCES = make("sources", "帧源")

_loaded = False


@dataclass
class Frame:
    """一帧。

    Attributes:
        index: 从 0 起算的帧号，输出文件里的编号和图上角的编号都用它。
        image: RGB 图，已经解码好、EXIF 已转正。
        source: 这一帧从哪来，写进 detections.jsonl 给人看。
        timestamp: 这一帧在源里的时间（秒）；一张图记 0。
        meta: 额外信息，例如原始文件路径。
    """

    index: int
    image: Image.Image
    source: str
    timestamp: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> int:
        """宽（像素）。"""
        return self.image.width

    @property
    def height(self) -> int:
        """高（像素）。"""
        return self.image.height


def open_source(spec: dict[str, Any]) -> Iterator[Frame]:
    """按配置打开一个帧源。

    Args:
        spec: 至少要有 ``type``，其余键原样交给帧源当参数，
            例如 ``{"type": "folder", "path": "data/raw", "limit": 10}``。

    Returns:
        帧的迭代器；调用方负责用完就关（生成器都带 ``close()``）。

    Raises:
        ConfigError: 没写 type。
        RegistryError: 这个名字没有实现，或者参数名写错。
    """
    load()
    params = dict(spec or {})
    kind = str(params.pop("type", "") or "").strip()
    if not kind:
        raise ConfigError(
            "帧源没有写 type",
            hint=f"可选的有：{'、'.join(FRAME_SOURCES.names) or '（空表）'}",
        )
    FRAME_SOURCES.check_params(kind, params)
    return FRAME_SOURCES.get(kind)(**params)


def accepts(kind: str, param: str) -> bool:
    """这个帧源认不认某个参数。

    命令行用 ``--limit`` 盖住配置里的上限时，先问一句：像“一张图”这种帧源没有 limit，
    盖上去只会平白报错。

    Args:
        kind: 帧源名。
        param: 参数名，例如 limit。

    Returns:
        认不认。
    """
    load()
    return param in FRAME_SOURCES.entry(kind).params


def load() -> None:
    """导入全部帧源实现（导入即登记）。"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from odplatform.infer import sources  # noqa: F401
