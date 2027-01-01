"""操作历史：谁、什么时候、动了什么。

写一行就够，但必须有——出了问题先看这里。
"""

from __future__ import annotations

import getpass

from odplatform.common import fileio, paths
from odplatform.common.naming import stamp

HISTORY = "history.jsonl"


def path():
    """历史文件的位置：.odp/history.jsonl。"""
    return paths.area_dir("odp") / HISTORY


def append(*, action: str, scope: str, result: str, **extra) -> dict:
    """记一行。"""
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - 取不到用户名不该影响清理
        user = ""
    row = {"time": stamp(), "user": user, "action": action, "scope": scope, "result": result, **extra}
    fileio.append_jsonl(path(), row)
    return row


def recent(limit: int = 20) -> list[dict]:
    """最近的几条，新的在前。"""
    file = path()
    if not file.is_file():
        return []
    rows = list(fileio.read_jsonl(file))
    return list(reversed(rows))[:limit]
