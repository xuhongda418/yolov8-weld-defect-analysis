"""文件哈希、指纹和缓存。

编号由内容算出来：编号一样，数据就一定一样。缓存只影响速度，删了不会算错。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from odplatform.common import paths

CHUNK = 1 << 20
PREFIX = "fp1:sha256:"


def sha256_bytes(data: bytes) -> str:
    """一段字节的 sha256。"""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """一段文字的 sha256（统一 UTF-8）。"""
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path, *, cached: bool = True) -> str:
    """一个文件的 sha256。大小和修改时间没变时直接用缓存。"""
    try:
        stat = path.stat()
    except OSError:
        return "0" * 64
    key = (path.as_posix(), stat.st_size, stat.st_mtime_ns)
    if cached:
        hit = _cache_get(key)
        if hit:
            return hit
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    value = digest.hexdigest()
    if cached:
        _cache_put(key, value)
    return value


def of_file(path: Path) -> str:
    """带前缀的文件指纹。"""
    return PREFIX + sha256_file(path)


def of_text(text: str) -> str:
    """带前缀的文字指纹。"""
    return PREFIX + sha256_text(text)


def of_data(data: Any) -> str:
    """带前缀的结构指纹。字段顺序不影响结果。"""
    return PREFIX + sha256_text(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str))


def digest_tree(files: Iterable[tuple[str, int, str]]) -> str:
    """把（相对路径，大小，哈希）汇总成一个哈希。"""
    digest = hashlib.sha256()
    for rel, size, sha in sorted(files):
        digest.update(f"{rel}\0{size}\0{sha}\n".encode())
    return digest.hexdigest()


def of_tree(root: Path, pattern: str = "**/*") -> str:
    """一个目录下全部文件的指纹。"""
    rows = []
    for path in sorted(root.glob(pattern)):
        if path.is_file():
            rows.append((path.relative_to(root).as_posix(), path.stat().st_size, sha256_file(path)))
    return PREFIX + digest_tree(rows)


def short(fingerprint: str, length: int = 12) -> str:
    """取指纹的前几位当编号。"""
    return fingerprint.replace(PREFIX, "")[:length]


def _db() -> sqlite3.Connection | None:
    """缓存库；工作区不存在或者不能写时返回 None（只变慢，不影响结果）。"""
    try:
        path = paths.area_dir("cache") / "fingerprints.sqlite"
    except Exception:  # noqa: BLE001 - 工作区还没有时不该因为缓存报错
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=10)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hashes (path TEXT, size INTEGER, mtime INTEGER, sha TEXT,"
            " PRIMARY KEY (path, size, mtime))"
        )
        return conn
    except (OSError, sqlite3.Error):
        return None


def _cache_get(key: tuple[str, int, int]) -> str | None:
    conn = _db()
    if conn is None:
        return None
    try:
        row = conn.execute(
            "SELECT sha FROM hashes WHERE path = ? AND size = ? AND mtime = ?", key
        ).fetchone()
        return row[0] if row else None
    except sqlite3.Error:
        return None
    finally:
        conn.close()


def _cache_put(key: tuple[str, int, int], value: str) -> None:
    conn = _db()
    if conn is None:
        return
    try:
        conn.execute("INSERT OR REPLACE INTO hashes VALUES (?, ?, ?, ?)", (*key, value))
        conn.commit()
    except sqlite3.Error:
        pass
    finally:
        conn.close()
