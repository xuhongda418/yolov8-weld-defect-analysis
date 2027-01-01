"""流水线上的有上限队列。

在线（摄像头、RTSP）和离线（一堆图）对“满了”的处理正好相反：
离线不能丢帧，宁可慢一点；在线不能等，宁可丢掉最旧的一帧保住实时性。
这个差别只在这一处判断，四段流水线别的代码不用知道。
"""

from __future__ import annotations

import contextlib
import queue
import threading
from typing import Any

#: 阻塞等待时的醒来间隔（秒）。只是为了让“被关掉”能及时唤醒，不影响吞吐。
POLL_S = 0.02

#: 关队列时放进去的结束标记：等着的 ``get`` 立刻醒来，不用干等到超时。
END = object()


class FrameQueue:
    """有上限的队列。

    Args:
        size: 最多放几个；小于 1 时按 1 算。
        realtime: 实时模式。满了就挤掉最旧的一个，永远不阻塞。
            离线模式（默认）满了就等消费端取走。
    """

    def __init__(self, size: int = 4, *, realtime: bool = False) -> None:
        self.size = max(1, int(size))
        self.realtime = bool(realtime)
        self.dropped = 0
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self.size)
        self._closed = threading.Event()

    @property
    def closed(self) -> bool:
        """关没关。关掉之后 ``put`` 直接丢，``get`` 取空就返回 None。"""
        return self._closed.is_set()

    @property
    def qsize(self) -> int:
        """现在积压了几个。"""
        return self._queue.qsize()

    def put(self, item: Any) -> bool:
        """放一个进去。

        Args:
            item: 随便什么；流水线上是 Frame、或（Frame，检测结果）。

        Returns:
            有没有丢东西：实时模式挤掉最旧的一帧、或者队列已经关掉时返回 True。
        """
        dropped = False
        while True:
            if self.closed:
                self.dropped += 1
                return True
            try:
                self._queue.put_nowait(item)
                return dropped
            except queue.Full:
                pass
            if not self.realtime:
                self._closed.wait(POLL_S)  # 离线：等消费端腾位置
                continue
            if self._drop_oldest():
                self.dropped += 1
                dropped = True

    def get(self, timeout: float = 0.1) -> Any:
        """取一个。

        Args:
            timeout: 最多等多久（秒）。队列被关掉、或者等超时就返回 None。

        Returns:
            放进去的那个东西，或者 None。
        """
        try:
            item = self._queue.get(timeout=max(0.001, float(timeout)))
        except queue.Empty:
            return None
        return None if item is END else item

    def close(self) -> None:
        """关掉。放一个结束标记进去，等着的 ``put``/``get`` 立刻醒来。"""
        self._closed.set()
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(END)

    def _drop_oldest(self) -> bool:
        """挤掉最旧的一个，返回是否真的挤掉了。"""
        try:
            self._queue.get_nowait()
            return True
        except queue.Empty:
            return False
