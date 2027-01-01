"""清理计划：只算会动哪些东西，一个文件都不改。

范围靠拼字符串最容易出事，所以这里只认登记过的区域：
``--dataset`` 只碰这个数据集的处理结果和运行记录，``--all`` 碰全部可清理区域。
原始数据、配置、预训练权重、应用数据永远不在清单里。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from odplatform.common import paths
from odplatform.common.errors import UsageError


@dataclass
class PlanItem:
    """清单里的一项。

    Attributes:
        area: 区域名，例如 processed、runs。
        path: 要移走的目录。
        files: 多少个文件。
        size: 多少字节。
    """

    area: str
    path: Path
    files: int = 0
    size: int = 0

    def to_dict(self) -> dict:
        """写进回收区清单。"""
        return {
            "area": self.area,
            "path": paths.display(self.path),
            "files": self.files,
            "size": self.size,
        }


@dataclass
class Plan:
    """一次清理计划。"""

    label: str
    items: list[PlanItem] = field(default_factory=list)

    @property
    def files(self) -> int:
        """一共多少个文件。"""
        return sum(item.files for item in self.items)

    @property
    def size(self) -> int:
        """一共多少字节。"""
        return sum(item.size for item in self.items)

    @property
    def empty(self) -> bool:
        """有没有东西可清。"""
        return not self.items

    def lines(self) -> list[str]:
        """给人看的几行。"""
        if self.empty:
            return ["没有可清理的内容。"]
        rows = [f"dry-run（演练模式，没有改动任何文件），范围：{self.label}"]
        for item in self.items:
            rows.append(
                f"  {paths.display(item.path):<40} {item.files:>6} 个文件  {_size(item.size)}"
            )
        rows.append(f"共 {len(self.items)} 项，{self.files} 个文件，{_size(self.size)}。")
        rows.append("确认无误后加 --yes 执行：内容会移入回收区，可以用 odp trash restore 恢复。")
        return rows


def build(*, dataset: str | None = None, all: bool = False) -> Plan:
    """算清理计划。

    Args:
        dataset: 只清理这个数据集。
        all: 清理全部生成区。

    Raises:
        UsageError: 两个都没写，或者都写了。
    """
    if bool(dataset) == bool(all):
        raise UsageError(
            "请指定 --dataset 名称 或 --all，二者选一",
            hint="只想清一个数据集写 --dataset weld，想回到刚初始化的样子写 --all",
        )
    label = f"数据集 {dataset}" if dataset else "全部生成区"
    plan = Plan(label)
    targets: list[tuple[str, Path]] = []
    if all:
        for area in paths.CLEANABLE:
            targets.append((area, paths.area_dir(area)))
    else:
        assert dataset is not None
        targets.append(("processed", paths.processed_dir(dataset)))
        targets.append(("runs", paths.runs_dir() / dataset))
    for area, path in targets:
        if not path.exists() or paths.is_protected(path):
            continue
        files, size = _measure(path)
        if files or path.is_dir():
            plan.items.append(PlanItem(area, path, files, size))
    return plan


def _measure(path: Path) -> tuple[int, int]:
    """目录里有多少文件、多少字节。"""
    files, size = 0, 0
    for item in path.rglob("*"):
        if item.is_file():
            files += 1
            try:
                size += item.stat().st_size
            except OSError:
                continue
    return files, size


def _size(size: int) -> str:
    """字节写成人看的样子。"""
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"
