"""检测记录：单图入库、列表筛选、详情、CSV 导出。

一条记录就是一次点击的全部结论：图在哪、用的哪个模型、每类的阈值是多少、
检出了什么、在焊缝的第几段、判了哪个等级。数据库里存的是算好的结果，
所以列表和导出都不用再跑一遍推理。
"""

from __future__ import annotations

import csv
import io
import sqlite3
from pathlib import Path
from typing import Any

from odplatform.common import logs
from odplatform.common.errors import NotFoundError, UsageError
from odplatform.common.naming import now, run_id, stamp
from odplatform.data.core.image import load_rgb

from . import catalog, config, db, detector, storage
from .config import API_PREFIX, MEGABYTE, Settings

#: 存成 JSON 的列，读出来要还原成列表或字典。
JSON_COLUMNS = ("thresholds", "detections", "class_counts", "grade", "roi", "sections", "sides")

#: 列表里带出的列，够前端画表格就行。
SUMMARY_COLUMNS = (
    "id, created_at, batch, station, weld_no, width, height, model_name, "
    "class_counts, defect_count, area_ratio, grade, is_defect"
)


def add(
    conn: sqlite3.Connection,
    settings: Settings,
    *,
    data: bytes,
    filename: str,
    batch: str = "",
    station: str = "",
    weld_no: str = "",
) -> dict[str, Any]:
    """一张图从落盘到入库。

    Args:
        conn: 数据库连接。
        settings: 启动设置，用来核对单张大小上限。
        data: 图片原始字节。
        filename: 上传时的文件名，扩展名决定存成什么格式。
        batch: 批次号。
        station: 工位。
        weld_no: 焊缝编号。

    Returns:
        记录详情。

    Raises:
        UsageError: 文件类型不认识，或者超过单张大小上限。
        ConfigError: 还没有能用的模型。
        ImageError: 图打不开。
    """
    _check_size(settings, filename, len(data))
    suffix = storage.suffix_of(filename)
    record_id = run_id()
    original = storage.save_original(record_id, data, suffix=suffix)
    try:
        image = load_rgb(original)
        entry = catalog.require_ready_entry(conn)
        payload, rendered = detector.detect(image, ref=entry.card.ref, image_path=original)
    except BaseException:
        original.unlink(missing_ok=True)  # 检测没成功就别留一张没人认领的原图
        raise
    rendered_path = storage.save_rendered(record_id, rendered)
    conn.execute(
        "INSERT INTO records ("
        "id, created_at, batch, station, weld_no, image_path, rendered_path, width, height, "
        "model_ref, model_name, thresholds, detections, class_counts, defect_count, "
        "area_ratio, grade, is_defect, roi, sections, sides"
        ") VALUES (" + ", ".join("?" * 21) + ")",
        (
            record_id,
            stamp(),
            batch,
            station,
            weld_no,
            storage.relative(original),
            storage.relative(rendered_path),
            int(payload["width"]),
            int(payload["height"]),
            str(payload["model_ref"]),
            str(payload["model_name"]),
            db.json_dump(payload["thresholds"]),
            db.json_dump(payload["detections"]),
            db.json_dump(payload["class_counts"]),
            int(payload["defect_count"]),
            float(payload["area_ratio"]),
            db.json_dump(payload["grade"]),
            int(payload["is_defect"]),
            db.json_dump(payload["roi"]),
            db.json_dump(payload["sections"]),
            db.json_dump(payload["sides"]),
        ),
    )
    logs.info(
        "记录 %s：%d 处缺陷，等级 %s",
        record_id,
        int(payload["defect_count"]),
        str((payload["grade"] or {}).get("name") or ""),
    )
    return get(conn, record_id)


def get(conn: sqlite3.Connection, record_id: str) -> dict[str, Any]:
    """一条记录的详情。

    Raises:
        NotFoundError: 没有这个编号。
    """
    row = conn.execute("SELECT * FROM records WHERE id = ?", (record_id,)).fetchone()
    if row is None:
        raise NotFoundError(
            f"没有编号为 {record_id} 的记录",
            hint="GET /api/v1/records 看看最近的记录，编号是提交时返回的那个",
        )
    return _detail(row)


def list_records(
    conn: sqlite3.Connection,
    *,
    batch: str = "",
    station: str = "",
    cls: str = "",
    date_from: str = "",
    date_to: str = "",
    page: int = 1,
    size: int = 20,
) -> dict[str, Any]:
    """按条件翻历史。

    Args:
        conn: 数据库连接。
        batch: 批次号，精确匹配。
        station: 工位，精确匹配。
        cls: 只看含这一类的记录。
        date_from: 起始日期，``YYYY-MM-DD``。
        date_to: 截止日期，``YYYY-MM-DD``，含当天。
        page: 第几页，从 1 开始。
        size: 每页几条，最多 200。

    Returns:
        ``{"items", "total", "page", "size"}``。
    """
    where, params = _filters(batch=batch, station=station, cls=cls, date_from=date_from, date_to=date_to)
    page = max(1, int(page))
    size = min(200, max(1, int(size)))
    total = conn.execute(f"SELECT COUNT(*) AS n FROM records {where}", params).fetchone()["n"]
    rows = conn.execute(
        f"SELECT {SUMMARY_COLUMNS} FROM records {where} "
        "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
        (*params, size, (page - 1) * size),
    ).fetchall()
    return {
        "items": [_summary(row) for row in rows],
        "total": int(total),
        "page": page,
        "size": size,
    }


def select_rows(
    conn: sqlite3.Connection,
    *,
    batch: str = "",
    station: str = "",
    cls: str = "",
    date_from: str = "",
    date_to: str = "",
) -> list[sqlite3.Row]:
    """按条件取整行（不分页），统计和追溯用。"""
    where, params = _filters(batch=batch, station=station, cls=cls, date_from=date_from, date_to=date_to)
    return conn.execute(
        f"SELECT * FROM records {where} ORDER BY created_at DESC, id DESC", params
    ).fetchall()


def images_of(conn: sqlite3.Connection, record_id: str) -> tuple[Path, Path]:
    """一条记录的原图和画好框的图的路径。

    Raises:
        NotFoundError: 记录不存在，或者图片文件已经不在了。
    """
    row = conn.execute(
        "SELECT image_path, rendered_path FROM records WHERE id = ?", (record_id,)
    ).fetchone()
    if row is None:
        raise NotFoundError(
            f"没有编号为 {record_id} 的记录",
            hint="GET /api/v1/records 看看最近的记录",
        )
    original = storage.resolve(str(row["image_path"] or ""))
    rendered = storage.resolve(str(row["rendered_path"] or ""))
    for path, kind in ((original, "原图"), (rendered, "检测图")):
        if not path.is_file():
            raise NotFoundError(
                f"{kind}不在了：{path.name or '空路径'}",
                hint="var/api/images 被清理过；这张图重新检测一次就有了",
            )
    return original, rendered


def export_csv(
    conn: sqlite3.Connection,
    *,
    batch: str = "",
    station: str = "",
    cls: str = "",
    date_from: str = "",
    date_to: str = "",
) -> tuple[str, str]:
    """导出记录明细。

    Returns:
        （文件名，CSV 文本），文件名带日期，方便一天导好几次。
    """
    rows = select_rows(
        conn, batch=batch, station=station, cls=cls, date_from=date_from, date_to=date_to
    )
    classes = _classes(rows)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "id",
            "created_at",
            "batch",
            "station",
            "weld_no",
            "width",
            "height",
            "model_ref",
            "model_name",
            "defect_count",
            "area_ratio",
            "grade",
            "grade_text",
            "is_defect",
            *classes,
        ]
    )
    for row in rows:
        grade = db.json_load(row["grade"], {})
        counts = db.json_load(row["class_counts"], {})
        writer.writerow(
            [
                row["id"],
                row["created_at"],
                row["batch"],
                row["station"],
                row["weld_no"],
                row["width"],
                row["height"],
                row["model_ref"],
                row["model_name"],
                row["defect_count"],
                row["area_ratio"],
                str(grade.get("name") or ""),
                str(grade.get("text") or ""),
                int(row["is_defect"]),
                *[int(counts.get(name, 0)) for name in classes],
            ]
        )
    return f"records-{now().strftime('%Y%m%d')}.csv", "\ufeff" + buffer.getvalue()  # 带 BOM，Excel 打开不乱码


def _detail(row: sqlite3.Row) -> dict[str, Any]:
    """整行还原成接口要的样子。"""
    data = dict(row)
    for column in JSON_COLUMNS:
        data[column] = db.json_load(data.get(column), _empty(column))
    data["is_defect"] = bool(data.get("is_defect"))
    data["images"] = _images(str(row["id"]))
    return data


def _summary(row: sqlite3.Row) -> dict[str, Any]:
    """列表里的一条。"""
    data = dict(row)
    for column in ("class_counts", "grade"):
        data[column] = db.json_load(data.get(column), _empty(column))
    data["is_defect"] = bool(data.get("is_defect"))
    data["images"] = _images(str(row["id"]))
    return data


def _empty(column: str) -> Any:
    """空值该还原成什么。"""
    if column in ("detections", "sections"):
        return []
    return {}


def _images(record_id: str) -> dict[str, str]:
    """两张图的地址，前端直接拿去当 img 的 src。"""
    return {
        "original": f"{API_PREFIX}/images/{record_id}/original",
        "rendered": f"{API_PREFIX}/images/{record_id}/rendered",
    }


def _filters(
    *,
    batch: str = "",
    station: str = "",
    cls: str = "",
    date_from: str = "",
    date_to: str = "",
) -> tuple[str, list[Any]]:
    """拼 WHERE 子句，参数一律走占位符。"""
    clauses: list[str] = []
    params: list[Any] = []
    if batch:
        clauses.append("batch = ?")
        params.append(batch)
    if station:
        clauses.append("station = ?")
        params.append(station)
    if cls:
        # class_counts 是 JSON 列：只留这一类数量大于 0 的记录
        clauses.append("json_extract(class_counts, ?) > 0")
        params.append(f'$."{cls}"')
    if date_from:
        clauses.append("created_at >= ?")
        params.append(f"{date_from[:10]} 00:00:00")
    if date_to:
        clauses.append("created_at <= ?")
        params.append(f"{date_to[:10]} 23:59:59")
    return ("WHERE " + " AND ".join(clauses)) if clauses else "", params


def _classes(rows: list[sqlite3.Row]) -> list[str]:
    """导出用的类别列：配置里的类别在前，记录里出现过的额外类别补在后面。"""
    names = list(config.dataset_config().classes)
    for row in rows:
        for key in db.json_load(row["class_counts"], {}):
            if key != "total" and key not in names:
                names.append(key)
    return names


def _check_size(settings: Settings, filename: str, size: int) -> None:
    """单张大小上限。

    Raises:
        UsageError: 超过 max_file_mb。
    """
    limit = settings.max_file_mb * MEGABYTE
    if size > limit:
        raise UsageError(
            f"{filename} 有 {size / MEGABYTE:.1f} MB，超过单张上限 {settings.max_file_mb} MB",
            hint="压小一点再传，或者启动时用 --max-file-mb 放宽",
        )
