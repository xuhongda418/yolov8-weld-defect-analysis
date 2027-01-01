"""Web 后端的启动设置：命令行参数、持久化、数据集配置。

启动方式：``uv run odp-api --web apps/web/dist --alarm-class crack``。
命令行给的值优先；没给的从 ``var/api/settings.json`` 里捡上次用过的（报警类别、当前模型），
这样服务重启之后界面上还是上次那套。
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from odplatform.common import fileio, paths
from odplatform.common.errors import ConfigError, WorkspaceError
from odplatform.data.core.config import DatasetConfig

#: 接口统一前缀，前端按它拼 URL。
API_PREFIX = "/api/v1"

#: 持久化文件名，落在 var/api/ 下。
SETTINGS = "settings.json"

#: 没有标记文件时用的数据集名，和 odp-workspace.yaml 里的默认值一致。
DEFAULT_DATASET = "weld"

MEGABYTE = 1024 * 1024


@dataclass
class Settings:
    """一次启动的全部设置。

    Attributes:
        host: 监听地址，默认只听本机。
        port: 监听端口。
        workspace: 工作区根目录；数据库、图片、设置都放在它的 var/api 下。
        web_dir: 前端构建产物目录；没有就只提供接口。
        alarm_class: 报警类别，出现就是缺陷的类别。
        max_batch_mb: 一批最多多少 MB，超了直接拒绝。
        max_file_mb: 单张图最多多少 MB。
        max_files: 一批最多几张图。
        model_ref: 上次用的模型引用，只用来兜底显示；当前模型以数据库为准。
    """

    host: str = "127.0.0.1"
    port: int = 8000
    workspace: Path | None = None
    web_dir: Path | None = None
    alarm_class: str = "crack"
    max_batch_mb: int = 1024
    max_file_mb: int = 10
    max_files: int = 500
    model_ref: str = ""


def _parser() -> argparse.ArgumentParser:
    """命令行参数。"""
    parser = argparse.ArgumentParser(
        prog="odp-api",
        description="焊缝缺陷检测系统的 Web 后端（FastAPI + SQLite）",
    )
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    parser.add_argument("--web", default="", help="前端构建产物目录，例如 apps/web/dist")
    parser.add_argument("--workspace", default="", help="工作区根目录；不写就自动往上找")
    parser.add_argument("--alarm-class", default="", help="报警类别，默认沿用上次的 crack")
    parser.add_argument("--max-batch-mb", type=int, default=1024, help="一批最多多少 MB")
    parser.add_argument("--max-file-mb", type=int, default=10, help="单张图最多多少 MB")
    parser.add_argument("--max-files", type=int, default=500, help="一批最多几个文件")
    return parser


def load(argv: Sequence[str] | None = None) -> Settings:
    """解析命令行，拼出这次启动的设置。

    Args:
        argv: 参数列表；不写就取 ``sys.argv[1:]``。

    Returns:
        设置，``workspace`` 一定是个存在的目录。

    Raises:
        WorkspaceError: 找不到工作区，或者 ``--workspace`` 指的不是工作区。
        ConfigError: 报警类别不在类别表里。
    """
    args = _parser().parse_args(list(argv) if argv is not None else None)
    workspace = _workspace(args.workspace)
    saved = read_settings()
    alarm = str(args.alarm_class or saved.get("alarm_class") or "crack").strip()
    settings = Settings(
        host=str(args.host),
        port=int(args.port),
        workspace=workspace,
        web_dir=Path(args.web).expanduser() if args.web else None,
        alarm_class=alarm,
        max_batch_mb=max(1, int(args.max_batch_mb)),
        max_file_mb=max(1, int(args.max_file_mb)),
        max_files=max(1, int(args.max_files)),
        model_ref=str(saved.get("model") or ""),
    )
    _check_alarm(settings)
    persist(alarm_class=settings.alarm_class)
    return settings


def _workspace(given: str) -> Path:
    """确定工作区根目录。写了 --workspace 就把它告诉整个平台。"""
    if given:
        root = Path(given).expanduser().resolve()
        os.environ["ODP_HOME"] = str(root)
        return paths.get_workspace()
    found = paths.workspace_root(required=False)
    if found is None:
        raise WorkspaceError(
            "找不到工作区",
            hint="在仓库根目录执行 odp init，或者用 --workspace 指向已有工作区",
        )
    return found


def _check_alarm(settings: Settings) -> None:
    """报警类别必须是类别表里的一员。

    Raises:
        ConfigError: 类别表里没有这个类别。
    """
    config = dataset_config()
    if config.classes and settings.alarm_class not in config.classes:
        raise ConfigError(
            f"报警类别“{settings.alarm_class}”不在类别表里",
            hint=f"数据集 {config.name} 只有：{'、'.join(config.classes)}",
        )


def settings_path() -> Path:
    """持久化设置文件的位置。"""
    return paths.var_dir("api", SETTINGS)


def read_settings() -> dict[str, Any]:
    """读持久化设置；文件不在或者读坏了都当成空字典。"""
    path = settings_path()
    if not path.is_file():
        return {}
    try:
        data = fileio.read_json(path)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def persist(**values: Any) -> Path:
    """把几项设置并进持久化文件（值为 None 的跳过）。"""
    data = read_settings()
    data.update({key: value for key, value in values.items() if value is not None})
    return fileio.write_json(settings_path(), data)


def dataset_config(name: str = "") -> DatasetConfig:
    """读数据集配置。

    配置文件不在（或者被清理了）时给一份最小的，让页面仍然能打开；
    这种情况下列名就是类别名，等级按默认四档走。

    Args:
        name: 数据集名；不写就用工作区标记里的默认数据集。
    """
    target = name or default_dataset()
    try:
        return DatasetConfig.load_by_name(target)
    except ConfigError:
        return DatasetConfig(name=target, classes=["porosity", "crack", "spatter"])


def default_dataset() -> str:
    """工作区标记里写的默认数据集名。"""
    marker = paths.get_workspace() / paths.MARKER
    try:
        data = fileio.read_yaml(marker)
    except OSError:
        return DEFAULT_DATASET
    return str(data.get("dataset") or DEFAULT_DATASET)
