"""SQLite 存储：连接、建表、版本升级、JSON 列。

数据库只有一份：``var/api/app.db``。每次连接都打开 ``PRAGMA foreign_keys``，
因为 SQLite 默认不校验外键，开了它 ``batch_items``/``reviews`` 的引用才有意义。

索引只建在 ``created_at``、``batch``、``station`` 上，理由很实际：
**按时间倒序翻历史是最频繁的查询**（首页、列表分页、导出全都带着 order by created_at），
另外只有批次和工位这两个筛选维度会把全表缩小到几十行，值得各给一个索引。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from odplatform.common import fileio, paths

DB_FILE = "app.db"

#: 库结构版本。加一条迁移就往上加一个版本号，旧数据原样保留。
MIGRATIONS: list[tuple[int, tuple[str, ...]]] = [
    (
        1,
        (
            """
            CREATE TABLE IF NOT EXISTS records (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT '',
                batch TEXT NOT NULL DEFAULT '',
                station TEXT NOT NULL DEFAULT '',
                weld_no TEXT NOT NULL DEFAULT '',
                image_path TEXT NOT NULL DEFAULT '',
                rendered_path TEXT NOT NULL DEFAULT '',
                width INTEGER NOT NULL DEFAULT 0,
                height INTEGER NOT NULL DEFAULT 0,
                model_ref TEXT NOT NULL DEFAULT '',
                model_name TEXT NOT NULL DEFAULT '',
                thresholds TEXT NOT NULL DEFAULT '{}',
                detections TEXT NOT NULL DEFAULT '[]',
                class_counts TEXT NOT NULL DEFAULT '{}',
                defect_count INTEGER NOT NULL DEFAULT 0,
                area_ratio REAL NOT NULL DEFAULT 0,
                grade TEXT NOT NULL DEFAULT '{}',
                is_defect INTEGER NOT NULL DEFAULT 0,
                roi TEXT NOT NULL DEFAULT '{}',
                sections TEXT NOT NULL DEFAULT '[]',
                sides TEXT NOT NULL DEFAULT '{}'
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS batches (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL DEFAULT '',
                batch TEXT NOT NULL DEFAULT '',
                station TEXT NOT NULL DEFAULT '',
                total INTEGER NOT NULL DEFAULT 0,
                done INTEGER NOT NULL DEFAULT 0,
                failed INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'queued'
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS batch_items (
                batch_id TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE,
                idx INTEGER NOT NULL,
                record_id TEXT NOT NULL DEFAULT '',
                error TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (batch_id, idx)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL DEFAULT ''
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS reviews (
                id TEXT PRIMARY KEY,
                record_id TEXT NOT NULL REFERENCES records(id) ON DELETE CASCADE,
                det_index INTEGER NOT NULL DEFAULT 0,
                cls TEXT NOT NULL DEFAULT '',
                conf REAL NOT NULL DEFAULT 0,
                box TEXT NOT NULL DEFAULT '[]',
                reason TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                cls_fixed TEXT NOT NULL DEFAULT '',
                box_fixed TEXT NOT NULL DEFAULT '[]',
                note TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT ''
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_records_created_at ON records(created_at)",
            "CREATE INDEX IF NOT EXISTS idx_records_batch ON records(batch)",
            "CREATE INDEX IF NOT EXISTS idx_records_station ON records(station)",
            "CREATE INDEX IF NOT EXISTS idx_reviews_status ON reviews(status)",
        ),
    ),
]


def db_path() -> Path:
    """数据库文件的位置。"""
    return paths.var_dir("api", DB_FILE)


def connect() -> sqlite3.Connection:
    """开一个连接：行按名字取、外键生效、写读能同时进行。"""
    path = db_path()
    fileio.ensure_dir(path.parent)
    conn = sqlite3.connect(path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")  # 后台批量线程写、页面上还在查
    return conn


@contextmanager
def session() -> Iterator[sqlite3.Connection]:
    """一次操作一个连接：成功提交，出错回滚，最后关掉。"""
    conn = connect()
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def init() -> None:
    """建表并把库结构升到最新版本。旧数据一行都不删。"""
    with session() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
        current = _current_version(conn)
        for version, statements in MIGRATIONS:
            if version <= current:
                continue
            for statement in statements:
                conn.execute(statement)
            _write_version(conn, version)


def _current_version(conn: sqlite3.Connection) -> int:
    """库里现在的结构版本；空库是 0。"""
    row = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
    if row is None:
        conn.execute("INSERT INTO schema_version (version) VALUES (0)")
        return 0
    return int(row["version"])


def _write_version(conn: sqlite3.Connection, version: int) -> None:
    """记下已经升到哪一版。"""
    conn.execute("UPDATE schema_version SET version = ?", (int(version),))


def json_load(text: str | None, default: Any) -> Any:
    """读一列 JSON；空值或者读坏了都退回默认值。"""
    if not text:
        return default
    try:
        return json.loads(text)
    except ValueError:
        return default


def json_dump(value: Any) -> str:
    """写一列 JSON，中文不转义，省得导出时全是转义码。"""
    return json.dumps(value, ensure_ascii=False)


def get_setting(conn: sqlite3.Connection, key: str, default: str = "") -> str:
    """读一项设置。"""
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return default if row is None else str(row["value"])


def set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    """写一项设置。"""
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, str(value)),
    )
