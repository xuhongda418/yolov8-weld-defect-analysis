"""复核队列与样本回流。

模型判不准的地方（置信度低于这一类阈值的）先进队列，人看一眼改过来。
改过的样本写成一份 YOLO 数据放在 ``data/raw/<数据集>-review/``，
下一次 prepare 就会带上它——这是模型越用越准的那条路。

阈值以模型**当前**的每类阈值为准：评估把阈值调高之后，原先勉强及格的框就会浮出来等人工确认；
模型不在了才退回记录里存的那份阈值。队列存在 ``reviews`` 表里，编号是“记录编号-第几个检出”，
所以同一处缺陷永远只有一条，改过、确认过、标成误报的条目不会被后来的登记覆盖。
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from typing import Any

from odplatform.common import fileio, logs, paths
from odplatform.common.errors import ConfigError, NotFoundError, OdpError, UsageError
from odplatform.common.naming import safe_filename, stamp
from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.image import read_image_info
from odplatform.models import catalog as model_catalog

from . import catalog, config, db, storage

#: 四种状态。
STATUS = ("pending", "confirmed", "fixed", "dropped")

#: 状态的中文说法，写进导出说明里。
STATUS_TEXT = {
    "pending": "待复核",
    "confirmed": "确认无误",
    "fixed": "已修正",
    "dropped": "标为误报",
}

#: 每次登记最多看多少条记录，够翻到最近的问题就行。
SCAN = 500


def sync(conn: sqlite3.Connection, *, scan: int = SCAN) -> int:
    """把置信度低于阈值的检出补登记进队列。返回这次新登记几条。"""
    rows = conn.execute(
        "SELECT id, model_ref, detections, thresholds FROM records WHERE is_defect = 1 "
        "ORDER BY created_at DESC LIMIT ?",
        (int(scan),),
    ).fetchall()
    cards: dict[str, dict[str, float]] = {}
    added = 0
    for row in rows:
        thresholds = _thresholds(str(row["model_ref"] or ""), row["thresholds"], cards)
        for index, det in enumerate(db.json_load(row["detections"], [])):
            cls = str(det.get("cls") or "")
            threshold = float(thresholds.get(cls, 0.0) or 0.0)
            conf = float(det.get("conf") or 0.0)
            if not threshold or conf >= threshold:
                continue
            item_id = f"{row['id']}-{index}"
            reason = f"置信度 {conf:.2f} 低于“{cls}”的阈值 {threshold:.2f}"
            cursor = conn.execute(
                "INSERT OR IGNORE INTO reviews ("
                "id, record_id, det_index, cls, conf, box, reason, status, "
                "cls_fixed, box_fixed, note, updated_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', '', '[]', '', ?)",
                (
                    item_id,
                    str(row["id"]),
                    index,
                    cls,
                    conf,
                    db.json_dump(det.get("box") or []),
                    reason,
                    stamp(),
                ),
            )
            added += 1 if cursor.rowcount else 0
    if added:
        logs.info("复核队列新登记 %d 条", added)
    return added


def _thresholds(ref: str, stored: str, cards: dict[str, dict[str, float]]) -> dict[str, float]:
    """这一条该按哪套阈值比：模型现在的，其次记录里存的那份。"""
    if ref not in cards:
        try:
            cards[ref] = dict(model_catalog.get(ref).card.thresholds) if ref else {}
        except OdpError:
            cards[ref] = {}
    return cards[ref] or db.json_load(stored, {})


def list_items(conn: sqlite3.Connection, *, status: str = "pending") -> dict[str, Any]:
    """复核队列。

    Args:
        conn: 数据库连接。
        status: 只看某个状态；不写就看全部。

    Returns:
        ``{"items", "stats"}``。

    Raises:
        UsageError: 状态名不认识。
    """
    if status and status not in STATUS:
        raise UsageError(
            f"没有名为“{status}”的状态",
            hint=f"可选的有：{'、'.join(STATUS)}；不写就是全部",
        )
    sync(conn)
    sql = "SELECT * FROM reviews"
    params: tuple[Any, ...] = ()
    if status:
        sql += " WHERE status = ?"
        params = (status,)
    rows = conn.execute(sql + " ORDER BY updated_at DESC, id", params).fetchall()
    return {"items": [_item(row) for row in rows], "stats": _stats(conn)}


def correct(
    conn: sqlite3.Connection,
    item_id: str,
    *,
    cls: str = "",
    box: list[float] | None = None,
    drop: bool = False,
    note: str = "",
) -> dict[str, Any]:
    """人工修正一条。

    Args:
        conn: 数据库连接。
        item_id: 队列编号，``记录编号-检出序号``。
        cls: 改成的类别。
        box: 改成的框，[x1, y1, x2, y2] 原图像素。
        drop: 标为误报。
        note: 备注。

    Returns:
        改完的这一条。

    Raises:
        NotFoundError: 队列里没有这个编号。
        UsageError: 一个都没改，或者框不是四个数。
        ConfigError: 类别不在类别表里。
    """
    row = conn.execute("SELECT * FROM reviews WHERE id = ?", (item_id,)).fetchone()
    if row is None:
        raise NotFoundError(
            f"复核队列里没有 {item_id}",
            hint="GET /api/v1/reviews 看现有编号",
        )
    settings = config.dataset_config(catalog.dataset_name(conn))
    if cls and cls not in settings.classes:
        raise ConfigError(
            f"类别“{cls}”不在类别表里",
            hint=f"可选的有：{'、'.join(settings.classes)}",
        )
    if box is not None and len(box) != 4:
        raise UsageError(
            "box 要写四个数：x1, y1, x2, y2",
            hint="坐标是原图像素，例如 [100, 120, 140, 150]",
        )
    if drop:
        status = "dropped"
    elif cls or box:
        status = "fixed"
    elif note:
        status = "confirmed"
    else:
        raise UsageError(
            "没有要改的东西",
            hint="写 cls 改类别、box 改框、drop=true 标为误报，或者用 note 只写备注",
        )
    conn.execute(
        "UPDATE reviews SET status = ?, cls_fixed = ?, box_fixed = ?, note = ?, updated_at = ? "
        "WHERE id = ?",
        (
            status,
            cls,
            db.json_dump([float(value) for value in box] if box else []),
            note or str(row["note"] or ""),
            stamp(),
            item_id,
        ),
    )
    updated = conn.execute("SELECT * FROM reviews WHERE id = ?", (item_id,)).fetchone()
    return _item(updated)


def export(conn: sqlite3.Connection) -> dict[str, Any]:
    """把处理过的条目写回原始数据目录，供下一次 prepare 使用。

    规则和 ``odplatform.weld.review.backflow`` 一致：已修正、确认无误的按最终类别和框写标注，
    标为误报的保留图片、不写框，作为负样本；图片找不到的跳过。

    Returns:
        ``{"images": 写了多少张, "dir": 目录}``。

    Raises:
        ConfigError: 队列里没有可回流的条目。
    """
    rows = conn.execute(
        "SELECT * FROM reviews WHERE status IN ('fixed', 'confirmed', 'dropped') "
        "ORDER BY updated_at"
    ).fetchall()
    if not rows:
        raise ConfigError(
            "复核队列里没有可回流的样本",
            hint="先用 POST /api/v1/reviews/{id}/correct 处理几条",
        )
    settings = config.dataset_config(catalog.dataset_name(conn))
    root = paths.raw_dir(f"{settings.name}-review")
    images = root / "images"
    labels = root / "labels"
    fileio.ensure_dir(images)
    fileio.ensure_dir(labels)
    fileio.atomic_write_text(root / "classes.txt", "\n".join(settings.classes) + "\n")
    written = 0
    missing = 0
    for row in rows:
        source = _source_image(conn, str(row["record_id"]))
        if source is None:
            missing += 1
            continue
        stem = safe_filename(f"{source.stem}-{row['id']}", fallback="review")
        target = images / f"{stem}{source.suffix.lower() or '.jpg'}"
        shutil.copyfile(source, target)
        fileio.atomic_write_text(labels / f"{target.stem}.txt", _label_text(row, target, settings))
        written += 1
    summary = {
        "dataset": f"{settings.name}-review",
        "dir": paths.display(root),
        "images": written,
        "missing": missing,
        "dropped": sum(1 for row in rows if str(row["status"]) == "dropped"),
        "fixed": sum(1 for row in rows if str(row["status"]) == "fixed"),
        "time": stamp(),
    }
    fileio.write_json(root / "review.json", summary)
    logs.info("复核回流：%d 张写到 %s", written, summary["dir"])
    return {"images": written, "dir": summary["dir"]}


def _source_image(conn: sqlite3.Connection, record_id: str) -> Path | None:
    """这条记录的原图；不在了返回 None。"""
    row = conn.execute("SELECT image_path FROM records WHERE id = ?", (record_id,)).fetchone()
    if row is None:
        return None
    path = storage.resolve(str(row["image_path"] or ""))
    return path if path.is_file() else None


def _label_text(row: sqlite3.Row, target: Path, settings: DatasetConfig) -> str:
    """一行 YOLO 标注；标为误报的写成空文件（负样本）。"""
    if str(row["status"]) == "dropped":
        return ""
    label = str(row["cls_fixed"] or row["cls"])
    box = db.json_load(row["box_fixed"], []) or db.json_load(row["box"], [])
    width, height = _image_size(target)
    if len(box) != 4 or not width or not height:
        return ""
    x1, y1, x2, y2 = (float(value) for value in box)
    cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
    bw, bh = (x2 - x1) / width, (y2 - y1) / height
    return f"{settings.class_index(label)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"


def _image_size(path: Path) -> tuple[int, int]:
    """图片尺寸；读不出来就当不知道（那张图不写框）。"""
    try:
        info = read_image_info(path)
    except Exception:  # noqa: BLE001 - 回流不该因为一张坏图整个失败
        return 0, 0
    return info.width, info.height


def _item(row: sqlite3.Row) -> dict[str, Any]:
    """一行还原成接口要的样子。"""
    data = dict(row)
    data["box"] = db.json_load(data.pop("box", "[]"), [])
    data["box_fixed"] = db.json_load(data.pop("box_fixed", "[]"), [])
    data["conf"] = float(data.get("conf") or 0.0)
    data["det_index"] = int(data.get("det_index") or 0)
    return data


def _stats(conn: sqlite3.Connection) -> dict[str, int]:
    """各状态各多少条。"""
    counts = {key: 0 for key in STATUS}
    for row in conn.execute("SELECT status, COUNT(*) AS n FROM reviews GROUP BY status"):
        counts[str(row["status"])] = int(row["n"])
    return counts
