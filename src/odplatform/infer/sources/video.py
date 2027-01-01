"""一个视频文件。

和文件夹帧源的区别只有一个：视频里帧与帧之间有时间关系，所以要能跳开头、隔帧取、按原速放。
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

from PIL import Image

from odplatform.common import paths
from odplatform.common.errors import DataError, RegistryError
from odplatform.infer.frames import FRAME_SOURCES, Frame


@FRAME_SOURCES.register("video", description="一个视频文件：能跳开头、隔帧取、按原速放")
def video(
    *,
    path: str,
    start_s: float = 0.0,
    stride: int = 1,
    pace: bool = False,
    limit: int = 0,
) -> Iterator[Frame]:
    """把视频文件当成帧源。

    Args:
        path: 视频路径；相对路径从工作区根目录算。
        start_s: 跳过开头几秒再开始，用来避开片头。
        stride: 隔着取几帧；1 表示每帧都要，5 表示每 5 帧取 1 帧。
        pace: 按原速出帧（等够时间再交出来），用来模拟真实产线的节奏。
        limit: 最多交几帧，0 表示全部。

    Yields:
        一帧，时间戳是这一帧在原视频里的秒数。

    Raises:
        DataError: 文件不在，或者打不开。
        RegistryError: 没有装 opencv-python。
    """
    cv2 = _cv2()
    file = Path(path).expanduser()
    file = file if file.is_absolute() else paths.get_workspace() / file
    if not file.is_file():
        raise DataError(f"找不到视频：{path}", hint="相对路径从工作区根目录算")
    capture = cv2.VideoCapture(str(file))
    if not capture.isOpened():
        raise DataError(
            f"打不开视频：{paths.display(file)}",
            hint="确认文件没坏；实在读不出来就先转成 mp4（h264）再跑",
        )
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0
        if start_s > 0:
            capture.set(cv2.CAP_PROP_POS_MSEC, float(start_s) * 1000)
        step = max(1, int(stride))
        raw = 0
        kept = 0
        begin = time.perf_counter()
        while not (limit and kept >= limit):
            ok, array = capture.read()
            if not ok or array is None:
                break
            if raw % step:
                raw += 1
                continue
            if pace:
                delay = kept * (step / fps) - (time.perf_counter() - begin)
                if delay > 0:
                    time.sleep(delay)
            yield Frame(
                kept,
                Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB)),
                file.name,
                timestamp=raw / fps,
                meta={"path": file.as_posix()},
            )
            kept += 1
            raw += 1
    finally:
        capture.release()


def _cv2():
    """取 cv2；缺的时候说清楚怎么装。"""
    try:
        import cv2
    except ImportError:
        raise RegistryError(
            "视频帧源需要 opencv-python，当前环境没有安装",
            hint="uv sync --extra infer",
        ) from None
    return cv2
