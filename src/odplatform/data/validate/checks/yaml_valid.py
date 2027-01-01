"""导出的 data.yaml 能不能直接用。

字段齐、names 和类别表一致、写进去的路径真的存在，训练框架才会一次跑通；
这几样错了，报错会出现在 ultralytics 的深处，很难对上账。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from odplatform.common import fileio, paths
from odplatform.data.validate.registry import DATA_YAML, Context, check
from odplatform.data.validate.report import Issue

REQUIRED = ("path", "train", "val", "names")


@check(
    "yaml_valid",
    description="导出的 data.yaml 能直接用",
    cost="light",
    gate="post",
    codes=("yaml_broken",),
)
class YamlValid:
    """核对训练框架读的那份 data.yaml。

    Args:
        path: data.yaml 的位置；不写就用调用方放进 ``ctx.cache["data_yaml"]`` 的那份。
            相对路径按工作区根目录算。
    """

    def __init__(self, /, path: str = "") -> None:
        self.path = path

    def run(self, ctx: Context) -> Iterator[Issue]:
        """整份核对一次。

        Args:
            ctx: 检查上下文。

        Yields:
            每一处不对各一条。
        """
        target = self._target(ctx)
        if target is None:
            return
        if not target.is_file():
            yield self._broken(f"找不到 {paths.display(target)}")
            return
        try:
            data = fileio.read_yaml(target)
        except (OSError, yaml.YAMLError) as exc:
            yield self._broken(f"data.yaml 读不懂：{exc}")
            return
        if not isinstance(data, dict):
            yield self._broken("data.yaml 里不是一个字典")
            return

        missing = [key for key in REQUIRED if not data.get(key)]
        if missing:
            yield self._broken(f"data.yaml 少了 {'、'.join(missing)}")
        names = _names(data.get("names"))
        if names and names != list(ctx.classes):
            yield self._broken(f"names 是 {'、'.join(names)}，类别表是 {'、'.join(ctx.classes)}")
        nc = data.get("nc")
        if nc is not None and names and int(nc) != len(names):
            yield self._broken(f"nc 写的是 {nc}，names 里有 {len(names)} 个")
        for key in ("path", "train", "val", "test"):
            for one in _paths(data.get(key)):
                candidate = Path(one)
                if not candidate.is_absolute():
                    candidate = target.parent / candidate
                if not candidate.exists():
                    yield self._broken(f"{key} 指向的 {one} 不存在")

    def _target(self, ctx: Context) -> Path | None:
        """data.yaml 在哪。"""
        if self.path:
            candidate = Path(self.path)
            if candidate.is_absolute():
                return candidate
            try:
                return paths.get_workspace() / candidate
            except Exception:  # noqa: BLE001 - 没有工作区时按当前目录算
                return candidate
        known = ctx.cache.get(DATA_YAML)
        return Path(known) if known else None

    @staticmethod
    def _broken(message: str) -> Issue:
        """一条 data.yaml 的问题。"""
        return Issue("yaml_valid", "yaml_broken", "error", message, None, None, "none")


def _names(value: Any) -> list[str]:
    """names 写成字典或列表都认。"""
    if isinstance(value, dict):
        return [str(value[key]) for key in sorted(value)]
    if isinstance(value, (list, tuple)):
        return [str(name) for name in value]
    return []


def _paths(value: Any) -> list[str]:
    """train、val 可以写一个路径，也可以写一列。"""
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(one) for one in value if one]
    return [str(value)]
