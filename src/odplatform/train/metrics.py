"""训练指标表 metrics.csv。

每轮一行，列是固定的 ``HEAD``，演示训练器和 ultralytics 训练器写出来的表长得一样，
所以评估和界面不用管是谁训的。文件带 UTF-8 BOM，双击用 Excel 打开不乱码。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from odplatform.common import fileio

METRICS = "metrics.csv"

#: 列顺序。前两列是轮次和累计耗时，最后几列是这一轮的成绩。
HEAD = (
    "epoch",
    "time",
    "box_loss",
    "cls_loss",
    "dfl_loss",
    "precision",
    "recall",
    "mAP50",
    "mAP50-95",
    "lr",
)


def start(path: Path) -> Path:
    """写表头，覆盖已有的文件。"""
    return fileio.atomic_write_text(path, ",".join(HEAD) + "\n", encoding="utf-8-sig")


def append(path: Path, row: dict) -> Path:
    """追加一轮。文件不存在时先写表头；缺的列留空。"""
    if not path.is_file():
        start(path)
    fileio.ensure_dir(path.parent)
    line = ",".join(_text(row.get(key)) for key in HEAD)
    with path.open("a", encoding="utf-8", newline="") as handle:
        handle.write(line + "\n")
    return path


def read(path: Path) -> list[dict]:
    """读回来。数字列转成数，读不出来的保持原文；文件不存在时返回空列表。"""
    if not path.is_file():
        return []
    rows: list[dict] = []
    for raw in fileio.read_csv(path):
        rows.append({key: _value(key, text) for key, text in raw.items() if key})
    return rows


def best(rows: list[dict]) -> dict:
    """按 mAP50-95 取最高的那一行；没有可信的行时返回空字典。"""
    picked: dict = {}
    top = -1.0
    for row in rows:
        value = _as_float(row.get("mAP50-95"))
        if value is None or value <= top:
            continue
        top, picked = value, row
    return picked


def _text(value: Any) -> str:
    """一个单元格的写法：浮点保留 6 位有效数字，空值留空。"""
    if value is None or value == "":
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _value(key: str, text: str) -> Any:
    """一个单元格读回来的样子。"""
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None
    number = _as_float(raw)
    if key == "epoch":
        return int(number) if number is not None else raw
    return raw if number is None else number


def _as_float(value: Any) -> float | None:
    """尽量转成浮点数；转不出来返回 None。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None
