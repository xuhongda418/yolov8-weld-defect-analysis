"""名称规则与编号。

三件事只在这里做：数据集名怎么算合法、一次运行的编号怎么起、引用怎么拆开。
编号一律由时间加随机后缀组成，同一秒内执行两次也不会撞。
"""

from __future__ import annotations

import re
import secrets
from datetime import datetime
from pathlib import Path

from odplatform.common.errors import ConfigError, UsageError

NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")  # 数据集、配方、模型别名
VERSION = re.compile(r"^[0-9a-f]{6,64}$")  # 数据集版本编号：指纹的前若干位
RUN_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")

STAGES = ("data", "train", "eval", "infer", "bench", "weld", "report", "compare", "review")


def validate_name(name: str, *, kind: str = "名称") -> str:
    """检查一个名字能不能当目录名或文件名。

    Raises:
        ConfigError: 名字为空、含大写或其他不允许的字符。
    """
    if not NAME.match(name or ""):
        raise ConfigError(
            f"{kind}“{name}”不合法",
            hint=f"{kind}只能用小写字母、数字、- 和 _，以字母或数字开头，例如 weld-batch01",
        )
    return name


def validate_version(version: str) -> str:
    """检查版本编号的写法（指纹的前 12 位）。

    Raises:
        ConfigError: 不是十六进制，或者长度不对。
    """
    if not VERSION.match(version or ""):
        raise ConfigError(
            f"版本编号“{version}”不合法",
            hint="版本编号是一串十六进制，用 odp data list 查，可以只写前几位",
        )
    return version


def now() -> datetime:
    """当前时间（带时区），全平台只用这一个取时间的地方。"""
    return datetime.now().astimezone()


def stamp(moment: datetime | None = None) -> str:
    """给人看的日期时间：2026-12-24 11:13:57。"""
    return (moment or now()).strftime("%Y-%m-%d %H:%M:%S")


def run_id(moment: datetime | None = None) -> str:
    """一次运行的编号：20261224-111423-a855。"""
    return f"{(moment or now()).strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


def is_run_id(text: str) -> bool:
    """像不像运行编号。"""
    return bool(RUN_ID.match(text))


def parse_ref(ref: str) -> tuple[str, str, str]:
    """把 helmet/train/20261224-111423-08cd 拆成（数据集，阶段，编号）。

    Raises:
        UsageError: 不是三段，或者阶段不认识。
    """
    parts = ref.strip().strip("/").split("/")
    if len(parts) != 3 or parts[1] not in STAGES:
        raise UsageError(
            f"运行引用“{ref}”写法不对",
            hint="写成 数据集/阶段/编号，例如 weld/infer/20261224-111430-a855",
        )
    return parts[0], parts[1], parts[2]


def short_ref(dataset: str, stage: str, run: str) -> str:
    """拼一个运行引用。"""
    return f"{dataset}/{stage}/{run}"


def safe_filename(text: str, *, fallback: str = "file") -> str:
    """把任意文字变成能当文件名的样子（保留中文）。"""
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "-", text).strip("-._")
    return cleaned[:80] or fallback


def rel(path: Path, root: Path) -> str:
    """相对工作区的路径，统一用斜杠，写进记录里。"""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
