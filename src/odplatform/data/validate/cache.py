"""检查项结论的缓存。

只缓存“读过图才知道”的结论（能不能解码这类），键里带着文件大小和修改时间，
文件一改就自动失效。库打不开时什么都不缓存，检查照跑，只是慢一点。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from odplatform.common import paths
from odplatform.common.errors import OdpError

NAME = "checks.sqlite"
TABLE = (
    "CREATE TABLE IF NOT EXISTS checks ("
    "path TEXT, size INTEGER, mtime INTEGER, check_name TEXT, value TEXT,"
    " PRIMARY KEY (path, size, mtime, check_name))"
)


class CheckCache:
    """一张检查结论表；``usable`` 为假时读写都是空操作。"""

    def __init__(self, conn: sqlite3.Connection | None = None) -> None:
        self._conn = conn

    @property
    def usable(self) -> bool:
        """缓存能不能用。"""
        return self._conn is not None

    def get(self, check: str, path: Path) -> str | None:
        """取一条结论；没有缓存时返回 None。"""
        key = _key(path)
        if self._conn is None or key is None:
            return None
        try:
            row = self._conn.execute(
                "SELECT value FROM checks WHERE path = ? AND size = ? AND mtime = ?"
                " AND check_name = ?",
                (*key, check),
            ).fetchone()
        except sqlite3.Error:
            return None
        return None if row is None else str(row[0])

    def put(self, check: str, path: Path, value: str) -> None:
        """记一条结论；写不进去就算了。"""
        key = _key(path)
        if self._conn is None or key is None:
            return
        try:
            self._conn.execute(
                "INSERT OR REPLACE INTO checks VALUES (?, ?, ?, ?, ?)",
                (*key, check, value),
            )
            self._conn.commit()
        except sqlite3.Error:
            pass

    def close(self) -> None:
        """关掉库。"""
        if self._conn is not None:
            self._conn.close()
            self._conn = None


def open_cache(path: Path | None = None) -> CheckCache:
    """打开（或新建）缓存库，默认在 cache/checks.sqlite。

    Args:
        path: 想换个位置时给一个，测试里常用临时目录。

    Returns:
        缓存对象；打不开时返回的空壳，读写都不生效。
    """
    try:
        target = path or paths.area_dir("cache") / NAME
    except OdpError:
        return CheckCache()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(target, timeout=10)
        conn.execute(TABLE)
        return CheckCache(conn)
    except (OSError, sqlite3.Error):
        return CheckCache()


def _key(path: Path) -> tuple[str, int, int] | None:
    """缓存键里的前三个格子：路径、大小、修改时间。文件不在时不缓存。"""
    try:
        stat = path.stat()
    except OSError:
        return None
    return path.as_posix(), stat.st_size, stat.st_mtime_ns
