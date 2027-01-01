"""历史统计、区段分布、质量统计与追溯。

全部输入只有一处：``records`` 表里已经算好的结果。所以翻历史、改筛选条件、导出报表
都不需要再跑一遍推理，速度只跟行数有关。

区段和质量那两块直接交给 ``odplatform.weld``：这里只把数据库的行还原成它认的结构
（焊缝长度、焊缝面积、每个缺陷的位置），统计算法一行都不重写。
"""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import date
from typing import Any

from odplatform.common import logs, runs
from odplatform.common.errors import OdpError, UsageError
from odplatform.common.naming import now
from odplatform.data.core.config import DatasetConfig
from odplatform.models import catalog as model_catalog
from odplatform.models.catalog import ModelEntry
from odplatform.weld import heatmap
from odplatform.weld import quality as quality_module
from odplatform.weld import sections as section_module

from . import catalog, config, db, records

#: 统计的时间粒度。
GRANULARITIES = ("day", "week")

#: 区段可以按哪个字段分组。
GROUP_KEYS = ("batch", "station")


def stats(
    conn: sqlite3.Connection,
    *,
    granularity: str = "day",
    batch: str = "",
    station: str = "",
) -> dict[str, Any]:
    """按天或按周的历史统计。

    Args:
        conn: 数据库连接。
        granularity: ``day`` 或 ``week``。
        batch: 只看这个批次。
        station: 只看这个工位。

    Returns:
        ``{"points", "by_class", "grades", "pareto"}``。

    Raises:
        UsageError: granularity 写错。
    """
    if granularity not in GRANULARITIES:
        raise UsageError(
            f"granularity 只能是 {' 或 '.join(GRANULARITIES)}，现在是 {granularity}",
            hint="按天看写 granularity=day，按周看写 granularity=week",
        )
    settings = config.dataset_config(catalog.dataset_name(conn))
    rows = records.select_rows(conn, batch=batch, station=station)
    classes = _classes(rows, settings)
    summary = quality_module.summarize(
        _weld_records(rows, settings),
        classes=classes,
        grades=_grades(settings),
        display_names=settings.display_names,
    )
    return {
        "points": _points(rows, granularity, classes),
        "by_class": [
            {
                "cls": cls,
                "name": settings.display(cls),
                "count": int((summary["by_class"].get(cls) or {}).get("count") or 0),
            }
            for cls in classes
        ],
        "grades": summary["grades"],
        "pareto": summary["pareto"],
    }


def sections(
    conn: sqlite3.Connection,
    *,
    by: str = "batch",
    batch: str = "",
    station: str = "",
) -> dict[str, Any]:
    """区段分布：每段多少处、高发区段、左中右、热力图、分组对比。

    Args:
        conn: 数据库连接。
        by: 按 ``batch`` 或 ``station`` 分组。
        batch: 只看这个批次。
        station: 只看这个工位。

    Returns:
        接口要的那份区段结果。

    Raises:
        UsageError: by 写错。
    """
    if by not in GROUP_KEYS:
        raise UsageError(
            f"by 只能是 {' 或 '.join(GROUP_KEYS)}，现在是 {by}",
            hint="按批次分组写 by=batch，按工位分组写 by=station",
        )
    settings = config.dataset_config(catalog.dataset_name(conn))
    rows = records.select_rows(conn, batch=batch, station=station)
    classes = _classes(rows, settings)
    welds = _weld_records(rows, settings)
    method, top = _hot_params(settings)
    overall = section_module.summarize(welds, sections=settings.sections, classes=classes)
    grouped = section_module.aggregate(
        welds, key=by, sections=settings.sections, classes=classes
    )
    groups = []
    for name, data in sorted(grouped["groups"].items()):
        hot = section_module.hot_spots(data["sections"], method=method, top=top)
        groups.append({"name": name, "sections": data["sections"], "hot": hot})
    grid = heatmap.matrix(welds, sections=settings.sections, row_key=by, classes=classes)
    return {
        "by": by,
        "sections": overall["sections"],
        "hot": section_module.hot_spots(overall["sections"], method=method, top=top),
        "sides": overall["sides"],
        "total": overall["totals"],
        "heat": {"rows": grid["rows"], "cols": grid["cols"], "values": grid["values"]},
        "groups": groups,
    }


def quality(
    conn: sqlite3.Connection,
    *,
    batch: str = "",
    station: str = "",
) -> dict[str, Any]:
    """质量统计：缺陷率、等级分布、帕累托、面积。"""
    settings = config.dataset_config(catalog.dataset_name(conn))
    rows = records.select_rows(conn, batch=batch, station=station)
    return quality_module.summarize(
        _weld_records(rows, settings),
        classes=_classes(rows, settings),
        grades=_grades(settings),
        display_names=settings.display_names,
    )


def trace(
    conn: sqlite3.Connection,
    *,
    batch: str = "",
    station: str = "",
    cls: str = "",
) -> dict[str, Any]:
    """追溯：这批记录是哪来的，用哪个模型、哪套阈值、哪个数据版本。

    Args:
        conn: 数据库连接。
        batch: 只看这个批次。
        station: 只看这个工位。
        cls: 只看含这一类的记录。

    Returns:
        ``{"records", "chain", "summary"}``。
    """
    rows = records.select_rows(conn, batch=batch, station=station, cls=cls)
    page = records.list_records(
        conn, batch=batch, station=station, cls=cls, page=1, size=200
    )
    defective = sum(1 for row in rows if int(row["is_defect"]))
    defects = sum(int(row["defect_count"]) for row in rows)
    return {
        "records": page["items"],
        "chain": _chain(conn, rows),
        "summary": {
            "records": len(rows),
            "defects": defects,
            "defect_rate": round(defective / len(rows), 4) if rows else 0.0,
        },
    }


def sections_csv(
    conn: sqlite3.Connection,
    *,
    batch: str = "",
    station: str = "",
) -> tuple[str, str]:
    """导出区段统计表。

    Returns:
        （文件名，CSV 文本）。
    """
    data = sections(conn, batch=batch, station=station)
    classes = sorted({cls for row in data["sections"] for cls in row["classes"]})
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["index", "count", "density", "area_mm2", *classes])
    for row in data["sections"]:
        writer.writerow(
            [
                row["index"],
                row["count"],
                row["density"],
                row["area_mm2"],
                *[int((row["classes"] or {}).get(cls, 0)) for cls in classes],
            ]
        )
    return f"sections-{now().strftime('%Y%m%d')}.csv", "\ufeff" + buffer.getvalue()


def _points(rows: list[sqlite3.Row], granularity: str, classes: list[str]) -> list[dict[str, Any]]:
    """按天或按周分桶。"""
    buckets: dict[str, dict[str, Any]] = {}
    for row in rows:
        period = _period(str(row["created_at"] or ""), granularity)
        bucket = buckets.get(period)
        if bucket is None:
            bucket = {
                "period": period,
                "records": 0,
                "defective": 0,
                "counts": {cls: 0 for cls in classes},
            }
            buckets[period] = bucket
        bucket["records"] += 1
        if int(row["is_defect"]):
            bucket["defective"] += 1
        counts = db.json_load(row["class_counts"], {})
        for cls in classes:
            bucket["counts"][cls] += int(counts.get(cls, 0) or 0)
    points = []
    for period in sorted(buckets):
        bucket = buckets[period]
        points.append(
            {
                **bucket,
                "defect_rate": round(bucket["defective"] / bucket["records"], 4)
                if bucket["records"]
                else 0.0,
            }
        )
    return points


def _period(created_at: str, granularity: str) -> str:
    """时间戳落到哪一天或哪一周。"""
    try:
        day = date.fromisoformat(created_at[:10])
    except ValueError:
        return created_at[:10] or "未知"
    if granularity == "week":
        year, week, _ = day.isocalendar()
        return f"{year}-W{week:02d}"
    return day.isoformat()


def _weld_records(rows: list[sqlite3.Row], settings: DatasetConfig) -> list[dict[str, Any]]:
    """把数据库的行还原成 weld 那一层认的分析记录。"""
    result = []
    for index, row in enumerate(rows):
        detections = db.json_load(row["detections"], [])
        length_mm, area_mm2 = _weld_geometry(db.json_load(row["roi"], {}), settings)
        result.append(
            {
                "index": index,
                "weld_id": str(row["id"]),
                "image": str(row["image_path"] or ""),
                "batch": str(row["batch"] or ""),
                "station": str(row["station"] or ""),
                "weld_length_mm": length_mm,
                "weld_area_mm2": area_mm2,
                "area_ratio": float(row["area_ratio"] or 0.0),
                "grade": db.json_load(row["grade"], {}),
                "defects": detections,
                "areas": {
                    "total_mm2": round(
                        sum(float(item.get("area_mm2") or 0.0) for item in detections), 4
                    )
                },
            }
        )
    return result


def _weld_geometry(roi: dict[str, Any], settings: DatasetConfig) -> tuple[float, float]:
    """焊缝长度与面积（毫米），像素尺度一律从数据集配置里取。"""
    width = float(roi.get("width") or 0.0)
    height = float(roi.get("height") or 0.0)
    factor = settings.mm_per_px
    length_px = height if settings.orientation == "vertical" else width
    return round(length_px * factor, 2), round(width * height * factor * factor, 2)


def _classes(rows: list[sqlite3.Row], settings: DatasetConfig) -> list[str]:
    """统计用的类别表：配置里的类别在前，记录里出现过的额外类别补在后面。"""
    names = list(settings.classes)
    for row in rows:
        for key in db.json_load(row["class_counts"], {}):
            if key != "total" and key not in names:
                names.append(key)
    return names


def _grades(settings: DatasetConfig) -> list[dict[str, Any]]:
    """等级表。"""
    return list(settings.weld.get("grades") or [])


def _hot_params(settings: DatasetConfig) -> tuple[str, int]:
    """高发区段的判定方法与取几段，来自配置 weld.hot_spot。"""
    spot = settings.weld.get("hot_spot") or {}
    return str(spot.get("method") or "mean+std"), int(spot.get("top") or 3)


def _chain(conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> dict[str, Any]:
    """追溯链：模型、阈值、数据版本、待复核数。"""
    entry = _entry_of(rows)
    if entry is None:
        entry = catalog.entry_of(conn)
    card = entry.card if entry is not None else None
    thresholds = dict(card.thresholds) if card is not None else {}
    if not thresholds and rows:
        thresholds = db.json_load(rows[0]["thresholds"], {})
    label = card.dataset if card is not None else ""
    pending = conn.execute(
        "SELECT COUNT(*) AS n FROM reviews WHERE status = 'pending'"
    ).fetchone()["n"]
    return {
        "model": {
            "ref": card.ref if card is not None else "",
            "display_name": card.display_name if card is not None else "",
            "arch": card.arch if card is not None else "",
            "dataset": card.dataset if card is not None else "",
        },
        "thresholds": thresholds,
        "dataset": {"label": label, "created_at": _dataset_time(label)},
        "reviews": {"pending": int(pending)},
    }


def _entry_of(rows: list[sqlite3.Row]) -> ModelEntry | None:
    """这批记录用的是哪个模型：看最新那条记录记的引用。"""
    if not rows:
        return None
    ref = str(rows[0]["model_ref"] or "")
    if not ref:
        return None
    try:
        return model_catalog.get(ref)
    except OdpError:
        return None


def _dataset_time(label: str) -> str:
    """数据版本是什么时候生成的；查不到就留空。"""
    dataset, _, version = label.partition("@")
    if not dataset:
        return ""
    try:
        rows = runs.list_runs(dataset=dataset, stage="data", status="succeeded")
    except OdpError:
        return ""
    for row in rows:
        known = str((row.get("summary") or {}).get("version") or "")
        if version and not known.startswith(version):
            continue
        return str(row.get("started_at") or "")
    logs.debug("数据版本 %s 找不到对应的 data 运行", label)
    return ""
