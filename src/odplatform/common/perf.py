"""分段计时。

每一段都写一行 perf.jsonl，运行结束时按总耗时从多到少汇总进 run.json 的 summary.perf。
先量出瓶颈，再决定要不要优化——这是推理流水线和数据管线共同的第一条规矩。
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from odplatform.common import fileio


class Stage:
    """一段的累计。"""

    __slots__ = ("name", "count", "total", "samples")

    def __init__(self, name: str) -> None:
        self.name = name
        self.count = 0
        self.total = 0.0
        self.samples: list[float] = []

    def add(self, seconds: float) -> None:
        self.count += 1
        self.total += seconds
        self.samples.append(seconds)

    def to_dict(self) -> dict:
        """一行汇总。"""
        return {
            "name": self.name,
            "count": self.count,
            "total_s": round(self.total, 6),
            "mean_s": round(self.total / self.count, 6) if self.count else 0.0,
        }

    def percentile(self, q: float) -> float:
        """P95 之类的分位数。"""
        if not self.samples:
            return 0.0
        ordered = sorted(self.samples)
        index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
        return ordered[index]


class Recorder:
    """一次运行里的全部计时。"""

    def __init__(self) -> None:
        self.stages: OrderedDict[str, Stage] = OrderedDict()
        self.started = time.perf_counter()

    def add(self, name: str, seconds: float) -> None:
        """记一段。"""
        self.stages.setdefault(name, Stage(name)).add(seconds)

    @contextmanager
    def timer(self, name: str) -> Iterator[None]:
        """量一段代码。出错也照样记下已经花的时间。"""
        begin = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - begin)

    def summary(self) -> list[dict]:
        """从多到少排。"""
        return [s.to_dict() for s in sorted(self.stages.values(), key=lambda s: -s.total)]

    def slowest(self) -> Stage | None:
        """最慢的那一段。"""
        return max(self.stages.values(), key=lambda s: s.total, default=None)

    def write(self, path: Path) -> None:
        """把明细写成 JSONL，逐段一行。"""
        for stage in self.stages.values():
            fileio.append_jsonl(path, stage.to_dict())

    @property
    def elapsed(self) -> float:
        """从创建到现在过了多久。"""
        return time.perf_counter() - self.started


_current: ContextVar[Recorder | None] = ContextVar("odp_recorder", default=None)


def begin(recorder: Recorder | None = None) -> Recorder:
    """开始一次计时，返回记录器。"""
    recorder = recorder or Recorder()
    _current.set(recorder)
    return recorder


def current() -> Recorder:
    """当前的记录器；没有就建一个（命令行之外的调用也能用）。"""
    recorder = _current.get()
    if recorder is None:
        recorder = begin()
    return recorder


@contextmanager
def timer(name: str) -> Iterator[None]:
    """给一段代码计时。"""
    with current().timer(name):
        yield


def record(name: str, seconds: float) -> None:
    """手工记一段（例如推理里已经量好的耗时）。"""
    current().add(name, seconds)


@contextmanager
def measure(name: str) -> Iterator[list[float]]:
    """量一段，并把这一次的秒数交出去，便于同时统计分位数。"""
    begin = time.perf_counter()
    box: list[float] = []
    try:
        yield box
    finally:
        seconds = time.perf_counter() - begin
        box.append(seconds)
        current().add(name, seconds)
