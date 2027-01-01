"""RTSP 网络摄像头。

相机地址里通常带着账号口令，所以这个文件里凡是写日志的地方一律先过 ``mask_url``：
口令不许进 run.log，也不许进 detections.jsonl 的 source 字段。
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator

from PIL import Image

from odplatform.common import logs
from odplatform.common.errors import DataError, RegistryError
from odplatform.infer.frames import FRAME_SOURCES, Frame

_CREDENTIALS = re.compile(r"(?<=://)[^/@]*@")


@FRAME_SOURCES.register("rtsp", description="RTSP 网络摄像头：断线自动重连，日志里不出现账号口令")
def rtsp(*, url: str, reconnect_s: float = 3.0, max_retries: int = 5, limit: int = 0) -> Iterator[Frame]:
    """把 RTSP 流当成帧源。

    Args:
        url: 形如 ``rtsp://user:pass@192.168.1.10:554/stream1``。
        reconnect_s: 每次重连前等几秒。
        max_retries: 连续重连几次还不行就放弃；0 表示一直重连。
        limit: 最多交几帧，0 表示一直取到按 Ctrl+C。

    Yields:
        一帧，时间戳是这一路流里第几帧除以帧率。

    Raises:
        DataError: 重试次数用完还连不上。
        RegistryError: 没有装 opencv-python。
    """
    cv2 = _cv2()
    shown = mask_url(url)
    index = 0
    retries = 0
    capture = None
    try:
        while not (limit and index >= limit):
            if capture is None:
                logs.info("连接 %s", shown)
                capture = cv2.VideoCapture(url)
            ok, array = capture.read() if capture.isOpened() else (False, None)
            if not ok or array is None:
                retries += 1
                if max_retries and retries > max_retries:
                    raise DataError(
                        f"连不上 {shown}",
                        hint=f"确认地址和网络；也可以把 max_retries 调大（现在是 {max_retries}）",
                    )
                logs.warning("第 %d 次断开，%.1f 秒后重连 %s", retries, reconnect_s, shown)
                if capture is not None:
                    capture.release()
                    capture = None
                time.sleep(max(0.0, float(reconnect_s)))
                continue
            retries = 0
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 25.0
            yield Frame(
                index,
                Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB)),
                shown,
                timestamp=index / fps,
                meta={"url": shown},
            )
            index += 1
    finally:
        if capture is not None:
            capture.release()


def mask_url(url: str) -> str:
    """把地址里的账号口令换成 ``***``，这样写进日志和记录里都不会泄露。"""
    return _CREDENTIALS.sub("***@", str(url))


def _cv2():
    """取 cv2；缺的时候说清楚怎么装。"""
    try:
        import cv2
    except ImportError:
        raise RegistryError(
            "RTSP 帧源需要 opencv-python，当前环境没有安装",
            hint="uv sync --extra infer",
        ) from None
    return cv2
