"""焊接质量统计：缺陷率、等级分布、帕累托图。

三个数字回答三个问题：这一批有多少条焊缝不合格、不合格的有多严重、主要是什么缺陷。
帕累托图把“少数几类缺陷造成大部分问题”这件事画出来，改进先改前两三类就够了。
"""

from __future__ import annotations

from collections import Counter

from odplatform.common.errors import ConfigError


def grade_of(count: int, area_ratio: float, grades: list[dict]) -> dict:
    """按缺陷数与缺陷面积占比判级。

    Args:
        count: 这条焊缝的缺陷数。
        area_ratio: 缺陷总面积占焊缝面积的比例。
        grades: 配置里的等级表，按 max_count 从小到大。

    Raises:
        ConfigError: 等级表是空的。
    """
    if not grades:
        raise ConfigError("没有等级标准", hint="在数据集配置的 weld.grades 里写至少一个等级")
    for item in grades:
        if count <= int(item.get("max_count", 0)) and area_ratio <= float(item.get("max_area_ratio", 0)):
            return dict(item)
    return dict(grades[-1])


def pareto(by_class: dict[str, int]) -> list[dict]:
    """帕累托数据：按数量从多到少，附占比与累计占比。"""
    total = sum(by_class.values())
    rows = []
    running = 0
    for cls, count in sorted(by_class.items(), key=lambda kv: -kv[1]):
        running += count
        rows.append(
            {
                "cls": cls,
                "count": count,
                "share": round(count / total, 4) if total else 0.0,
                "cumulative": round(running / total, 4) if total else 0.0,
            }
        )
    return rows


def summarize(
    records: list[dict],
    *,
    classes: list[str],
    grades: list[dict],
    display_names: dict[str, str] | None = None,
) -> dict:
    """整批焊缝的质量统计。

    Args:
        records: 全部分析记录（每条焊缝一条）。
        classes: 类别表。
        grades: 等级标准。
        display_names: 类别 → 中文名。

    Returns:
        ``{"welds","defective","defect_rate","grades","by_class","pareto","areas"}``。
    """
    names = display_names or {}
    welds = len(records)
    defective = 0
    grade_counter: Counter[str] = Counter()
    class_counter: Counter[str] = Counter()
    class_area: Counter[str] = Counter()
    class_welds: Counter[str] = Counter()
    area_total = 0.0
    area_weld = 0.0
    count_total = 0
    for record in records:
        defects = record.get("defects") or []
        count_total += len(defects)
        area_weld += float((record.get("areas") or {}).get("total_mm2") or 0.0)
        area_total += float(record.get("weld_area_mm2") or 0.0)
        if defects:
            defective += 1
        grade = record.get("grade") or grade_of(len(defects), float(record.get("area_ratio") or 0.0), grades)
        grade_counter[str(grade.get("name"))] += 1
        seen: set[str] = set()
        for defect in defects:
            class_counter[defect["cls"]] += 1
            class_area[defect["cls"]] += float(defect.get("area_mm2") or 0.0)
            seen.add(defect["cls"])
        for cls in seen:
            class_welds[cls] += 1
    rows = pareto(dict(class_counter))
    for row in rows:
        row["name"] = names.get(row["cls"], row["cls"])
        row["area_mm2"] = round(class_area[row["cls"]], 2)
        row["welds"] = class_welds[row["cls"]]
    return {
        "welds": welds,
        "defective": defective,
        "defect_rate": round(defective / welds, 4) if welds else 0.0,
        "defects": count_total,
        "grades": [
            {
                "name": str(item.get("name")),
                "text": str(item.get("text") or ""),
                "welds": grade_counter.get(str(item.get("name")), 0),
                "share": round(grade_counter.get(str(item.get("name")), 0) / welds, 4) if welds else 0.0,
            }
            for item in grades
        ],
        "by_class": {cls: {"count": class_counter.get(cls, 0), "area_mm2": round(class_area[cls], 2), "welds": class_welds[cls]} for cls in classes},
        "pareto": rows,
        "areas": {
            "defect_mm2": round(area_weld, 2),
            "weld_mm2": round(area_total, 2),
            "ratio": round(area_weld / area_total, 6) if area_total else 0.0,
        },
    }


def pareto_svg(rows: list[dict], *, width: int = 660, height: int = 280) -> str:
    """帕累托图：柱子是数量，折线是累计占比。"""
    if not rows:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 120"><text x="0" y="60" font-size="14">没有缺陷</text></svg>'
    left, bottom = 56, height - 46
    span = bottom - 24
    peak = max(row["count"] for row in rows) or 1
    slot = (width - left - 20) / len(rows)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%">']
    parts.append(f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>')
    for i in range(5):
        y = bottom - span * i / 4
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - 16}" y2="{y:.1f}" stroke="#E4EAF0"/>')
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" fill="#51647C" text-anchor="end">{round(peak * i / 4)}</text>'
        )
    points = []
    for i, row in enumerate(rows):
        x = left + i * slot + slot * 0.18
        bar = span * row["count"] / peak
        parts.append(
            f'<rect x="{x:.1f}" y="{bottom - bar:.1f}" width="{slot * 0.64:.1f}" height="{bar:.1f}" fill="#1D62DD" rx="2">'
            f'<title>{row.get("name", row["cls"])}：{row["count"]} 处（{row["share"]:.0%}）</title></rect>'
        )
        parts.append(
            f'<text x="{x + slot * 0.32:.1f}" y="{bottom + 16}" font-size="11" fill="#18222E" text-anchor="middle">'
            f'{row.get("name", row["cls"])}</text>'
        )
        py = bottom - span * row["cumulative"]
        points.append(f"{left + i * slot + slot * 0.5:.1f},{py:.1f}")
    parts.append(
        f'<polyline points="{" ".join(points)}" fill="none" stroke="#BF5204" stroke-width="2"/>'
    )
    for i, row in enumerate(rows):
        py = bottom - span * row["cumulative"]
        parts.append(
            f'<circle cx="{left + i * slot + slot * 0.5:.1f}" cy="{py:.1f}" r="3" fill="#BF5204"/>'
        )
        parts.append(
            f'<text x="{left + i * slot + slot * 0.5:.1f}" y="{py - 7:.1f}" font-size="11" fill="#BF5204" text-anchor="middle">'
            f'{row["cumulative"]:.0%}</text>'
        )
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{width - 16}" y2="{bottom}" stroke="#91A1B2"/>')
    parts.append("</svg>")
    return "".join(parts)
