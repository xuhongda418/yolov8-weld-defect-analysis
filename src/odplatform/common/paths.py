"""工作区、区域表和受保护目录。

判断一个目录能不能清理，只看一件事：删了能不能重新生成。
这个判断在这里做一次，reset、应用、测试都向这里问，别处不许自己拼路径。
"""

from __future__ import annotations

import os
from pathlib import Path

from odplatform.common.errors import WorkspaceError

MARKER = "odp-workspace.yaml"

#: 区域名 → 相对路径。新增生成目录时在这里加一行，清理功能自动认识它。
AREAS: dict[str, str] = {
    "configs": "configs",
    "raw": "data/raw",
    "processed": "data/processed",
    "runs": "runs",
    "cache": "cache",
    "pretrained": "models/pretrained",
    "mlflow": "mlflow",
    "var": "var",
    "odp": ".odp",
    "trash": ".odp/trash",
}

#: 受保护区域：清理永远不碰，没有开关可以绕过。
PROTECTED: tuple[str, ...] = ("configs", "raw", "pretrained", "var", "odp")

#: 可清理区域：删了能重新生成，只是慢一点。
CLEANABLE: tuple[str, ...] = ("processed", "runs", "cache", "mlflow")

#: 三类配置各自一个目录，init 时一并建好。
CONFIG_FOLDERS: tuple[str, ...] = ("datasets", "train", "infer")


def _marker_here(path: Path) -> bool:
    """这个目录是不是工作区根目录。"""
    return (path / MARKER).is_file()


def workspace_root(start: Path | None = None, *, required: bool = True) -> Path | None:
    """找到工作区根目录。

    顺序：环境变量 ODP_HOME，从 ``start``（默认当前目录）往上找标记文件，
    再从代码所在位置往上找（这样从别处调用也能找到仓库里的工作区）。

    Args:
        start: 从哪个目录开始往上找。
        required: 找不到时是报错还是返回 None。

    Raises:
        WorkspaceError: ``required`` 为真且找不到工作区。
    """
    home = os.environ.get("ODP_HOME")
    if home:
        path = Path(home).expanduser()
        if _marker_here(path):
            return path.resolve()
        if required:
            raise WorkspaceError(
                f"ODP_HOME 指向的目录不是工作区：{path}",
                hint=f"先执行 odp init \"{path}\"，或者清掉 ODP_HOME 用仓库里的工作区",
            )
        return None
    for first in (start or Path.cwd(), Path(__file__).resolve().parent):
        for path in (first.resolve(), *first.resolve().parents):
            if _marker_here(path):
                return path
    if required:
        raise WorkspaceError(
            "找不到工作区",
            hint="在仓库根目录执行 odp init，或者设置环境变量 ODP_HOME 指向已有工作区",
        )
    return None


def get_workspace() -> Path:
    """要工作区，找不到就报错。"""
    root = workspace_root()
    assert root is not None  # required=True 时必抛错
    return root


def area_dir(name: str) -> Path:
    """某个区域在工作区里的绝对路径。

    Raises:
        WorkspaceError: 区域名没有在 AREAS 里登记。
    """
    if name not in AREAS:
        raise WorkspaceError(
            f"没有名为“{name}”的区域",
            hint=f"可选的有：{'、'.join(AREAS)}；新增区域先在 paths.AREAS 里登记",
        )
    return get_workspace() / AREAS[name]


def area_path(name: str, *parts: str) -> Path:
    """区域下的一段路径。"""
    return area_dir(name).joinpath(*parts)


def runs_dir() -> Path:
    """全部运行记录。"""
    return area_dir("runs")


def run_dir(dataset: str, stage: str, run: str) -> Path:
    """一次运行的目录。"""
    return runs_dir() / dataset / stage / run


def configs_dir() -> Path:
    """三类配置所在目录。"""
    return area_dir("configs")


def raw_dir(dataset: str | None = None) -> Path:
    """原始数据目录，只读。"""
    root = area_dir("raw")
    return root / dataset if dataset else root


def processed_dir(dataset: str | None = None) -> Path:
    """数据集版本所在目录。"""
    root = area_dir("processed")
    return root / dataset if dataset else root


def var_dir(*parts: str) -> Path:
    """应用数据（数据库、图片、设置）。"""
    return area_dir("var").joinpath(*parts)


def is_protected(path: Path) -> bool:
    """这个路径是不是落在受保护区域里。"""
    root = get_workspace()
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return True  # 工作区外面的东西，一律当成不能动
    return any(rel == AREAS[a] or rel.startswith(AREAS[a] + "/") for a in PROTECTED)


def ensure_workspace(root: Path | None = None) -> list[Path]:
    """建好或补齐一个工作区，返回这次新建的目录。已有的东西一个字都不改。"""
    root = (root or Path.cwd()).resolve()
    created: list[Path] = []
    root.mkdir(parents=True, exist_ok=True)
    for name in AREAS:
        path = root / AREAS[name]
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)
    for folder in CONFIG_FOLDERS:
        path = root / AREAS["configs"] / folder
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)
    if not _marker_here(root):
        (root / MARKER).write_text(
            "platform: odplatform\nversion: 1\ndataset: weld\n", encoding="utf-8"
        )
        created.append(root / MARKER)
    for keep in (".gitkeep",):
        for name in CLEANABLE:
            placeholder = root / AREAS[name] / keep
            placeholder.parent.mkdir(parents=True, exist_ok=True)
            if not placeholder.exists():
                placeholder.write_text("", encoding="utf-8")
    return created


def display(path: Path) -> str:
    """路径的相对写法，给人看。工作区外的写全路径。"""
    root = workspace_root(required=False)
    if root is None:
        return path.as_posix()
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()
