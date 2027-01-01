"""热力图：区段 × 批次（或类别）的缺陷分布，直接生成 SVG。

不依赖任何绘图库：数字算好之后拼成矩形，颜色深浅表示多少，打开就能看，也能贴进论文。
"""

from __future__ import annotations

from html import escape

LOW = (238, 242, 245)
HIGH = (198, 58, 94)


def matrix(
    records: list[dict],
    *,
    sections: int,
    row_key: str = "batch",
    classes: list[str] | None = None,
) -> dict:
    """算格子。

    Args:
        records: 全部分析记录。
        sections: 区段数。
        row_key: 行按什么分：``batch``、``station`` 或 ``class``。
        classes: 类别表，row_key 为 class 时使用。

    Returns:
        ``{"rows": [...], "cols": [1..n], "values": [[...]], "max": n}``。
    """
    count = max(2, int(sections))
    if row_key == "class":
        rows = [c for c in (classes or [])]
        values = [[0] * count for _ in rows]
        for record in records:
            for defect in record.get("defects") or ():
                index = int((defect.get("position") or {}).get("section") or 1) - 1
                if 0 <= index < count and defect["cls"] in rows:
                    values[rows.index(defect["cls"])][index] += 1
    else:
        groups: dict[str, list[int]] = {}
        for record in records:
            name = str(record.get(row_key) or "未标注")
            groups.setdefault(name, [0] * count)
            for defect in record.get("defects") or ():
                index = int((defect.get("position") or {}).get("section") or 1) - 1
                if 0 <= index < count:
                    groups[name][index] += 1
        rows = sorted(groups)
        values = [groups[name] for name in rows]
    return {
        "rows": rows,
        "cols": list(range(1, count + 1)),
        "values": values,
        "max": max((max(row) for row in values), default=0),
    }


def to_svg(grid: dict, *, title: str = "", cell: int = 34, label_width: int = 96) -> str:
    """把格子画成 SVG。

    Args:
        grid: matrix 的结果。
        title: 图上方的一行标题。
        cell: 每个格子的边长（像素）。
        label_width: 左侧行名的宽度。
    """
    rows, cols, values = grid["rows"], grid["cols"], grid["values"]
    top = 26 if title else 6
    width = label_width + cell * len(cols) + 12
    height = top + cell * max(1, len(rows)) + 30
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%">']
    parts.append(f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>')
    if title:
        parts.append(
            f'<text x="0" y="16" font-size="14" fill="#18222E" font-family="sans-serif">{escape(title)}</text>'
        )
    peak = max(1, int(grid.get("max") or 1))
    for c, index in enumerate(cols):
        x = label_width + c * cell + cell / 2
        parts.append(
            f'<text x="{x}" y="{top + 12}" font-size="11" fill="#51647C" text-anchor="middle"'
            f' font-family="sans-serif">{index}</text>'
        )
    for r, name in enumerate(rows):
        y = top + 18 + r * cell
        parts.append(
            f'<text x="{label_width - 8}" y="{y + cell * 0.62}" font-size="12" fill="#18222E"'
            f' text-anchor="end" font-family="sans-serif">{escape(str(name))}</text>'
        )
        for c, value in enumerate(values[r] if r < len(values) else []):
            ratio = min(1.0, value / peak)
            color = _mix(LOW, HIGH, ratio)
            x = label_width + c * cell
            parts.append(
                f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="3"'
                f' fill="rgb({color[0]},{color[1]},{color[2]})"><title>{escape(str(name))} 第 {cols[c]} 段：{value} 处</title></rect>'
            )
            if value:
                ink = "#FFFFFF" if ratio > 0.55 else "#18222E"
                parts.append(
                    f'<text x="{x + cell / 2}" y="{y + cell * 0.65}" font-size="12" fill="{ink}"'
                    f' text-anchor="middle" font-family="sans-serif">{value}</text>'
                )
    axis_y = top + 24 + len(rows) * cell
    parts.append(
        f'<text x="{label_width}" y="{axis_y}" font-size="11" fill="#51647C" font-family="sans-serif">'
        f"区段（沿焊缝长度方向）</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def to_html(grid: dict, *, title: str = "缺陷区段分布热力图") -> str:
    """包成一份能单独打开的网页。"""
    return (
        '<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">'
        f"<title>{escape(title)}</title>"
        '<body style="font:15px/1.7 \'Microsoft YaHei\',sans-serif;max-width:960px;margin:32px auto">'
        f"<h2>{escape(title)}</h2>{to_svg(grid, title='')}"
        "<p style=\"color:#51647C\">颜色越深，缺陷越多。每一列是一个区段，每一行是一批焊缝。</p>"
        "</body></html>"
    )


def _mix(low: tuple[int, int, int], high: tuple[int, int, int], ratio: float) -> tuple[int, int, int]:
    """两色之间插值。"""
    ratio = min(1.0, max(0.0, ratio))
    return tuple(round(a + (b - a) * ratio) for a, b in zip(low, high, strict=True))
