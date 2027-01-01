"""本地摄像头。

产线联调用它：实时模式下的丢帧、延迟都在这条路上量出来。
"""

from __future__ import annotations

from collections.abc import Iterator

from PIL import Image

from odplatform.common import logs
from odplatform.common.errors import DataError, RegistryError
from odplatform.infer.frames import FRAME_SOURCES, Frame


@FRAME_SOURCES.register("camera", description="本地摄像头（0 是本机默认的那个）")
def camera(*, device: int = 0, width: int = 0, height: int = 0, fps: float = 0.0, limit: int = 0) -> Iterator[Frame]:
    """把本地摄像头当成帧源。

    Args:
        device: 摄像头编号，0 是系统默认的那个。
        width: 期望的宽，0 表示按驱动给的来。
        height: 期望的高，0 表示按驱动给的来。
        fps: 期望的帧率，0 表示按驱动给的来。
        limit: 最多交几帧，0 表示一直取到按 Ctrl+C。

    Yields:
        一帧，时间戳是拿到它的时刻距开始多少秒。

    Raises:
        DataError: 摄像头打不开。
        RegistryError: 没有装 opencv-python。
    """
    cv2 = _cv2()
    number = int(device)
    capture = cv2.VideoCapture(number)
    try:
        if not capture.isOpened():
            raise DataError(
                f"打不开摄像头 {number}",
                hint="换一个编号试试（0、1、2）；被别的程序占着的时候也会打不开",
            )
        for prop, value in (
            (cv2.CAP_PROP_FRAME_WIDTH, width),
            (cv2.CAP_PROP_FRAME_HEIGHT, height),
            (cv2.CAP_PROP_FPS, fps),
        ):
            if value:
                capture.set(prop, float(value))
        real_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0
        logs.info("摄像头 %s 打开：%.0f×%.0f，%.1f 帧/秒", number,
                  capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT), real_fps)
        index = 0
        while not (limit and index >= limit):
            ok, array = capture.read()
            if not ok or array is None:
                raise DataError(
                    f"摄像头 {number} 读不到画面",
                    hint="线松了或者被别的程序抢走了；重插之后重新跑",
                )
            yield Frame(
                index,
                Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB)),
                f"camera:{number}",
                timestamp=index / real_fps,
                meta={"device": number},
            )
            index += 1
    finally:
        capture.release()


def _cv2():
    """取 cv2；缺的时候说清楚怎么装。"""
    try:
        import cv2
    except ImportError:
        raise RegistryError(
            "摄像头帧源需要 opencv-python，当前环境没有安装",
            hint="uv sync --extra infer",
        ) from None
    return cv2
