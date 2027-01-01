"""后端测速：同一个模型、同一批图，比一比每个后端每张图要多久。

先量再说——哪个后端够快、显卡到底帮上忙没有，看这张表就够了。
每个后端都跑 ``warmup`` 次预热（第一次推理要建上下文，不算数），再跑 ``repeat`` 次计时，
报平均值、中位数、P95 和每秒能出几张图（FPS）。

某个后端起不来（没装依赖、没导出、显卡不对）就只在那一条上写 ``error``，
别的后端照常测——一条坏掉不该让整张表空着。
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from pathlib import Path

from odplatform.common.errors import OdpError
from odplatform.models.catalog import ModelEntry
from odplatform.models.predictor import build


def bench_backends(
    entry: ModelEntry,
    names: Sequence[str],
    images: Sequence[Path],
    *,
    repeat: int = 20,
    warmup: int = 3,
) -> dict:
    """逐个后端测速。

    Args:
        entry: 模型目录里的一项，模型说明和权重都在里面。
        names: 要测的后端名字，例如 ``["demo", "onnx"]``；留空就测模型默认后端。
        images: 计时用的图，按顺序轮着用。
        repeat: 每个后端计时几次。
        warmup: 每个后端预热几次。

    Returns:
        后端名 → ``{"mean_s", "median_s", "p95_s", "fps"}``，起不来的写 ``{"error": 说明}``。
    """
    targets = [str(name) for name in names if str(name).strip()] or [entry.card.predictor]
    paths = [Path(image) for image in images]
    return {
        name: _bench_one(entry, name, paths, repeat=max(1, repeat), warmup=max(0, warmup))
        for name in targets
    }


def _bench_one(
    entry: ModelEntry,
    name: str,
    images: Sequence[Path],
    *,
    repeat: int,
    warmup: int,
) -> dict:
    """一个后端的测速。任何一步失败都折成一条 ``error``。"""
    if not images:
        return {"error": "没有可用于测速的图片"}
    try:
        predictor = build(entry.card, backend=name)
    except OdpError as exc:
        return {"error": _line(exc)}
    except Exception as exc:  # noqa: BLE001 - 后端的初始化错误五花八门，统一成一条说明
        return {"error": f"{type(exc).__name__}: {exc}"}

    timings: list[float] = []
    try:
        for index in range(warmup):
            predictor.predict([images[index % len(images)]])
        for index in range(repeat):
            begin = time.perf_counter()
            predictor.predict([images[index % len(images)]])
            timings.append(time.perf_counter() - begin)
    except OdpError as exc:
        return {"error": _line(exc)}
    except Exception as exc:  # noqa: BLE001 - 同上
        return {"error": f"{type(exc).__name__}: {exc}"}
    if not timings:
        return {"error": "一次都没测到时间"}

    ordered = sorted(timings)
    mean = sum(ordered) / len(ordered)
    return {
        "mean_s": round(mean, 6),
        "median_s": round(statistics.median(ordered), 6),
        "p95_s": round(ordered[min(len(ordered) - 1, max(0, round(0.95 * (len(ordered) - 1))))], 6),
        "fps": round(1 / mean, 3) if mean > 0 else 0.0,
    }


def _line(exc: OdpError) -> str:
    """把一条错误写成“发生了什么（怎么做）”。"""
    return f"{exc.message}（{exc.hint}）" if exc.hint else exc.message
