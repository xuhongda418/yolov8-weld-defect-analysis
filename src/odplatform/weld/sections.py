"""缺陷高发区段：把区段统计、密度和高发区段识别放在一起。

一条焊缝看不出规律，一个批次几十条放在一起，问题就浮出来了：
哪一段总是出气孔、哪一段飞溅最多。密度按“每米焊缝几个”算，长短焊缝才能放在一起比。
"""

from __future__ import annotations

import statistics
from collections import Counter

from odplatform.common.errors import ConfigError
from odplatform.weld.unwrap import SIDE_TEXT


def _blank(classes: list[str]) -> dict:
    """一个区段的空计数。"""
    return {"count": 0, "classes": {c: 0 for c in classes}, "area_mm2": 0.0, "length_m": 0.0}


def summarize(
    records: list[dict],
    *,
    sections: int,
    classes: list[str],
) -> dict:
    """一条焊缝（或一整批）的区段统计。

    Args:
        records: 分析记录，每条要有 ``defects``（含 position.section、area_mm2）和 ``weld_length_mm``。
        sections: 区段数。
        classes: 类别表。

    Returns:
        ``{"sections": [...], "totals": {...}, "sides": {...}}``；每个区段给数量、分类数量、面积与密度。
    """
    rows = [{"index": i + 1, **_blank(classes)} for i in range(max(2, int(sections)))]
    sides = {key: 0 for key in SIDE_TEXT}
    total = 0
    for record in records:
        length_m = float(record.get("weld_length_mm") or 0.0) / 1000
        per_section = length_m / len(rows) if rows else 0.0
        for row in rows:
            row["length_m"] += per_section
        for defect in record.get("defects") or ():
            position = defect.get("position") or {}
            index = int(position.get("section") or 1)
            if not 1 <= index <= len(rows):
                continue
            row = rows[index - 1]
            row["count"] += 1
            row["classes"][defect["cls"]] = row["classes"].get(defect["cls"], 0) + 1
            row["area_mm2"] += float(defect.get("area_mm2") or 0.0)
            sides[position.get("side", "middle")] = sides.get(position.get("side", "middle"), 0) + 1
            total += 1
    for row in rows:
        row["density"] = round(row["count"] / row["length_m"], 3) if row["length_m"] else 0.0
        row["area_mm2"] = round(row["area_mm2"], 2)
        row["length_m"] = round(row["length_m"], 3)
    return {
        "sections": rows,
        "totals": {
            "count": total,
            "welds": len(records),
            "length_m": round(sum(float(r.get("weld_length_mm") or 0.0) for r in records) / 1000, 3),
        },
        "sides": sides,
    }


def hot_spots(rows: list[dict], *, method: str = "mean+std", top: int = 3) -> list[dict]:
    """找出缺陷集中出现的区段。

    Args:
        rows: summarize 给出的 sections。
        method: ``mean+std`` 表示超过“平均 + 一个标准差”的算高发；``top`` 表示直接取最多的几段。
        top: 最多给几段。

    Returns:
        每段 ``{"index","count","density","reason"}``，按数量从多到少。
    """
    if not rows:
        return []
    counts = [row["count"] for row in rows]
    mean = statistics.fmean(counts)
    deviation = statistics.pstdev(counts) if len(counts) > 1 else 0.0
    if method == "top":
        chosen = [row for row in rows if row["count"] > 0]
    else:
        limit = mean + deviation
        # 严格大于“平均 + 一个标准差”才算高发；各段一样多时一条也不给，别硬凑
        chosen = [row for row in rows if row["count"] > 0 and row["count"] > limit]
    chosen = sorted(chosen, key=lambda r: (-r["count"], r["index"]))[: max(1, int(top))]
    return [
        {
            "index": row["index"],
            "count": row["count"],
            "density": row["density"],
            "reason": f"缺陷 {row['count']} 处，每米 {row['density']:.2f} 处（平均 {mean:.2f} 处）",
        }
        for row in chosen
    ]


def aggregate(
    records: list[dict],
    *,
    key: str = "batch",
    sections: int,
    classes: list[str],
) -> dict:
    """按批次或工位分组统计。

    Args:
        records: 全部分析记录。
        key: 按哪个字段分组，``batch`` 或 ``station``。
        sections: 区段数。
        classes: 类别表。

    Raises:
        ConfigError: key 不是 batch 或 station。
    """
    if key not in ("batch", "station"):
        raise ConfigError(
            f"分组字段只能是 batch 或 station，现在是 {key}",
            hint="按批次统计写 --by batch，按工位统计写 --by station",
        )
    groups: dict[str, list[dict]] = {}
    for record in records:
        name = str(record.get(key) or "未标注")
        groups.setdefault(name, []).append(record)
    result = {}
    for name, rows in sorted(groups.items()):
        summary = summarize(rows, sections=sections, classes=classes)
        result[name] = {
            **summary,
            "hot": hot_spots(summary["sections"]),
        }
    return {"by": key, "groups": result}


def compare(groups: dict[str, dict], *, sections: int) -> list[dict]:
    """不同批次/工位之间逐段对比。

    Returns:
        每段一行：区段编号、各组数量、数量最多的那组。
    """
    rows = []
    for index in range(1, max(2, int(sections)) + 1):
        counts = {
            name: next((s["count"] for s in data["sections"] if s["index"] == index), 0)
            for name, data in groups.items()
        }
        worst = max(counts, key=lambda k: counts[k], default="")
        rows.append({"index": index, "counts": counts, "worst": worst, "max": max(counts.values(), default=0)})
    return rows


def class_by_section(records: list[dict], *, sections: int, classes: list[str]) -> list[dict]:
    """每一类在各区段的分布，用于画“类别 × 区段”的热力图。"""
    rows = [{"index": i + 1, "classes": {c: 0 for c in classes}} for i in range(max(2, int(sections)))]
    for record in records:
        for defect in record.get("defects") or ():
            index = int((defect.get("position") or {}).get("section") or 1)
            if 1 <= index <= len(rows):
                cls = defect["cls"]
                rows[index - 1]["classes"][cls] = rows[index - 1]["classes"].get(cls, 0) + 1
    return rows


def side_counts(records: list[dict]) -> dict[str, int]:
    """左中右各多少处缺陷。"""
    counter: Counter[str] = Counter()
    for record in records:
        for defect in record.get("defects") or ():
            counter[(defect.get("position") or {}).get("side", "middle")] += 1
    return {key: counter.get(key, 0) for key in SIDE_TEXT}
