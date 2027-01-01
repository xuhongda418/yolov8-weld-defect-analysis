"""九张注册表共用的一套机制。

换实现只改一个名字：读取器、划分方法、检查项、训练器、预测器、导出器、帧源、输出、
以及焊缝专用的 ROI 策略与预处理都登记在这里。写错名字时会提示相近的写法，
参数名和默认值直接从函数签名里读，不在配置文件里抄一遍。
"""

from __future__ import annotations

import difflib
import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, TypeVar

from odplatform.common.errors import RegistryError

T = TypeVar("T")


@dataclass(frozen=True)
class Entry:
    """表里的一项。

    Attributes:
        name: 配置里写的名字。
        obj: 函数或类。
        description: 一句话说明，odp registry list 直接显示。
        meta: 额外的元信息，例如代价、关口、是否需要可选依赖。
    """

    name: str
    obj: Any
    description: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def params(self) -> dict[str, Any]:
        """参数名 → 默认值。必填参数的默认值记成 ``...``。"""
        signature = _signature(self.obj)
        return {
            name: (param.default if param.default is not inspect.Parameter.empty else ...)
            for name, param in signature.parameters.items()
            if param.kind
            in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        }

    @property
    def required(self) -> tuple[str, ...]:
        """必须写在配置里的参数名。"""
        return tuple(name for name, default in self.params.items() if default is ...)


def _signature(obj: Any) -> inspect.Signature:
    """取函数签名；类的取 __init__，去掉 self 和 cls。"""
    target = obj.__init__ if inspect.isclass(obj) else obj
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return inspect.Signature()
    if inspect.isclass(obj):
        keep = [p for name, p in signature.parameters.items() if name not in ("self", "cls")]
        signature = signature.replace(parameters=keep)
    return signature


class Registry:
    """一张注册表。

    Args:
        table: 表名，用在提示里，例如 readers。
        what: 这项东西叫什么，例如“读取器”。
    """

    def __init__(self, table: str, what: str) -> None:
        self.table = table
        self.what = what
        self._items: dict[str, Entry] = {}

    def register(self, name: str, *, description: str = "", **meta: Any) -> Callable[[T], T]:
        """把一项登记进表里。用法：``@READERS.register("voc", description="…")``。"""

        def wrap(obj: T) -> T:
            if name in self._items:
                raise RegistryError(
                    f"{self.what}“{name}”登记了两次",
                    hint="换一个名字，或者删掉重复的那份实现",
                )
            self._items[name] = Entry(name, obj, description, meta)
            return obj

        return wrap

    def entry(self, name: str) -> Entry:
        """取一项。

        Raises:
            RegistryError: 表里没有这个名字，提示里给出相近的写法。
        """
        if name not in self._items:
            close = self.suggest(name)
            options = "、".join(sorted(self._items)) or "（空表）"
            hint = f"是不是想写 {close}？" if close else f"可选的有：{options}"
            raise RegistryError(f"没有名为“{name}”的{self.what}", hint=hint)
        return self._items[name]

    def get(self, name: str) -> Any:
        """取一项的实现（函数或类）。"""
        return self.entry(name).obj

    def create(self, name: str, /, **kwargs: Any) -> Any:
        """按名字实例化一个类实现，参数逐个校验。"""
        self.check_params(name, kwargs)
        return self.get(name)(**kwargs)

    def suggest(self, name: str) -> str | None:
        """找到最像的那一个名字。"""
        matches = difflib.get_close_matches(name, list(self._items), n=1, cutoff=0.6)
        return matches[0] if matches else None

    def check_params(self, name: str, given: dict[str, Any]) -> None:
        """核对参数名，拼错的会提示相近写法。

        Raises:
            RegistryError: 有表里没有的参数，或者漏了必填参数。
        """
        entry = self.entry(name)
        known = entry.params
        for key in given:
            if key not in known:
                close = difflib.get_close_matches(key, list(known), n=1, cutoff=0.6)
                hint = f"是不是想写 {close[0]}？" if close else f"可选的有：{'、'.join(known) or '（无参数）'}"
                raise RegistryError(f"{self.what} {name} 没有参数 {key}", hint=hint)
        missing = [k for k in entry.required if k not in given]
        if missing:
            raise RegistryError(
                f"{self.what} {name} 缺少参数 {'、'.join(missing)}",
                hint="把它写进配置的 params 里",
            )

    def scaffold(self, name: str) -> str:
        """生成一段能直接贴进配置的写法。"""
        entry = self.entry(name)
        params = ", ".join(f'"{k}": {_literal(v)}' for k, v in entry.params.items() if v is not ...)
        body = f"{{{params}}}" if params else "{}"
        tags = "，".join(str(v) for v in entry.meta.values() if isinstance(v, str))
        note = f"  # {entry.description}" + (f"（{tags}）" if tags else "")
        return f"  {name}: {{params: {body}}}{note}"

    @property
    def names(self) -> tuple[str, ...]:
        """全部名字，按登记顺序。"""
        return tuple(self._items)

    def items(self) -> list[Entry]:
        """全部项，按名字排序。"""
        return [self._items[n] for n in sorted(self._items)]

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[Entry]:
        return iter(self.items())


def _literal(value: Any) -> str:
    """把默认值写成 JSON 里认的样子。"""
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


#: 全部表的索引，odp registry list 直接遍历它。
ALL: dict[str, Registry] = {}


def make(table: str, what: str) -> Registry:
    """建一张表，并登记进 ALL。"""
    registry = Registry(table, what)
    ALL[table] = registry
    return registry
