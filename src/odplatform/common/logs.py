"""日志：终端只留要点，run.log 最全。

格式统一成 ``2026-12-24 11:13:55 | 信息 | run.py:166 | 说明``，
这样 ``odp runs show`` 能把它和 run.json 对上。
"""

from __future__ import annotations

import logging
from pathlib import Path

LEVEL_TEXT = {
    "DEBUG": "调试",
    "INFO": "信息",
    "WARNING": "警告",
    "ERROR": "错误",
    "CRITICAL": "严重",
}

_FORMAT = "%(asctime)s | %(level_text)s | %(filename)s:%(lineno)-5d | %(message)s"
_DATE = "%Y-%m-%d %H:%M:%S"
_file_handler: logging.FileHandler | None = None


class _Formatter(logging.Formatter):
    """把级别名换成中文，保留文件名和行号。"""

    def format(self, record: logging.LogRecord) -> str:
        record.level_text = LEVEL_TEXT.get(record.levelname, record.levelname)
        return super().format(record)


def logger(name: str = "odplatform") -> logging.Logger:
    """取一个已经配好格式的 logger。"""
    log = logging.getLogger(name)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_Formatter(_FORMAT, datefmt=_DATE))
        log.addHandler(handler)
        log.propagate = False
    return log


def setup(*, verbose: bool = False, quiet: bool = False, log_file: Path | None = None) -> None:
    """按 -v / -q 设置终端输出，并按需挂上 run.log。"""
    log = logger()
    log.setLevel(logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO)
    attach(log_file)
    if quiet:
        for handler in log.handlers:
            handler.setLevel(logging.WARNING)


def attach(log_file: Path | None) -> None:
    """把 run.log 挂上去；换成新的运行时先摘掉旧的。"""
    global _file_handler
    log = logger()
    detach()
    if log_file is None:
        return
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_file, encoding="utf-8")
    handler.setFormatter(_Formatter(_FORMAT, datefmt=_DATE))
    handler.setLevel(logging.DEBUG)  # 文件里永远是最详细的
    log.addHandler(handler)
    _file_handler = handler


def detach() -> None:
    """摘掉 run.log。"""
    global _file_handler
    if _file_handler is not None:
        logger().removeHandler(_file_handler)
        _file_handler.close()
        _file_handler = None


def info(message: str, *args: object) -> None:
    """记一条信息。"""
    logger().info(message, *args)


def debug(message: str, *args: object) -> None:
    """记一条调试信息，只有 -v 和 run.log 里有。"""
    logger().debug(message, *args)


def warning(message: str, *args: object) -> None:
    """记一条警告。"""
    logger().warning(message, *args)


def error(message: str, *args: object) -> None:
    """记一条错误。"""
    logger().error(message, *args)
