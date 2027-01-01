"""终端表格。

中文按两格宽算，所以列一定能对齐。放在 common 里，是因为评估和推理也要生成给人看的几行，
它们不该反过来依赖命令行层。
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence


def width(text: str) -> int:
    """显示宽度：中日韩全角字符算两格。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(text))


def pad(text: str, target: int, *, align: str = "left") -> str:
    """补空格到指定显示宽度。"""
    fill = " " * max(0, target - width(text))
    return fill + str(text) if align == "right" else str(text) + fill


def format_table(
    head: Sequence[str],
    rows: Sequence[Sequence[object]],
    *,
    right: Sequence[int] = (),
    indent: str = "",
) -> list[str]:
    """排成一张表，返回每一行文字。

    Args:
        head: 表头。
        rows: 每一行的单元格。
        right: 哪几列右对齐（数字列）。
        indent: 每行前面的缩进空格。
    """
    body = [[("" if cell is None else str(cell)) for cell in row] for row in rows]
    widths = [width(h) for h in head]
    for row in body:
        for i, cell in enumerate(row[: len(widths)]):
            widths[i] = max(widths[i], width(cell))
    lines = [indent + "  ".join(pad(h, widths[i]) for i, h in enumerate(head)).rstrip()]
    for row in body:
        cells = []
        for i, cell in enumerate(row[: len(widths)]):
            cells.append(pad(cell, widths[i], align="right" if i in right else "left"))
        lines.append(indent + "  ".join(cells).rstrip())
    return lines


def format_bytes(size: float) -> str:
    """字节数写成人看的样子。"""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def format_seconds(seconds: float) -> str:
    """耗时写成人看的样子。"""
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    if seconds < 1:
        return f"{seconds * 1e3:.1f} ms"
    return f"{seconds:.2f} 秒"
