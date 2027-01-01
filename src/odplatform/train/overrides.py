"""命令行覆盖：``odp train run 配方 --set framework.epochs=50``。

把 ``a.b.c=3`` 的写法变成嵌套字典，盖在配方上；每改一处都记一条，
事后能从运行目录的 config.yaml 看出“这次到底和配方差在哪”。
配方本身一个字都不改——想固化成默认值，再手动写回配方文件。
"""

from __future__ import annotations

import copy
from collections.abc import MutableMapping, Sequence
from contextlib import suppress
from typing import Any

from odplatform.common.errors import UsageError

_TRUE = ("true", "yes", "on")
_FALSE = ("false", "no", "off")


def parse(pairs: Sequence[str]) -> dict[str, Any]:
    """把若干条 ``键=值`` 解析成嵌套字典。

    Args:
        pairs: 每一项形如 ``framework.epochs=50``、``arch=yolov8s``。

    Returns:
        嵌套字典；同一个键写两次时以最后一次为准。

    Raises:
        UsageError: 没有等号、键是空的、键里有点号连着的空段。
    """
    result: dict[str, Any] = {}
    for pair in pairs:
        text = str(pair or "").strip()
        if not text:
            raise UsageError("收到一个空的覆盖参数", hint="写成 键=值，例如 framework.epochs=50")
        key, sep, value = text.partition("=")
        if not sep:
            raise UsageError(f"“{text}”里没有等号", hint="写成 键=值，例如 framework.epochs=50")
        key = key.strip()
        parts = key.split(".")
        if not key or any(not part for part in parts):
            raise UsageError(
                f"“{text}”的键写法不对",
                hint="键用点分层，例如 framework.epochs；每一段都不能是空的",
            )
        node = result
        for part in parts[:-1]:
            child = node.get(part)
            if child is None:
                child = {}
                node[part] = child
            elif not isinstance(child, dict):
                raise UsageError(
                    f"“{text}”和前面的覆盖冲突",
                    hint=f"{part} 已经被当成一个值写过了，不能再往下分层",
                )
            node = child
        leaf = parts[-1]
        if isinstance(node.get(leaf), dict):
            raise UsageError(
                f"“{text}”和前面的覆盖冲突",
                hint=f"{key} 已经被当成一组键写过了，不能再当成一个值",
            )
        node[leaf] = value_of(value.strip())
    return result


def value_of(text: str) -> bool | int | float | str:
    """把一个值按字面意思转成 bool、int、float 或字符串。

    带引号的一律当字符串（``arch="1"`` 写的是字符串“1”）。
    """
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    lowered = text.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    with suppress(ValueError):
        return int(text)
    with suppress(ValueError):
        return float(text)
    return text


def apply(base: dict, overrides: dict) -> tuple[dict, list[dict]]:
    """把覆盖盖在基础上，深拷贝，不改动任何一边。

    Args:
        base: 基础配置，通常是一份配方的 ``to_dict()``。
        overrides: ``parse`` 的结果。

    Returns:
        （合并后的新字典，改动记录）。记录每项是 ``{"key", "from", "to"}``，
        ``from`` 在原来没有这个键时是 None；按键名排序，和写入顺序无关。
    """
    merged = copy.deepcopy(base)
    records: list[dict] = []
    for key in sorted(_flatten(overrides)):
        before = _get(merged, key)
        value = copy.deepcopy(_get(overrides, key))
        _set(merged, key, value)
        records.append({"key": key, "from": before, "to": value})
    return merged, records


def _flatten(data: dict, prefix: str = "") -> list[str]:
    """展开成点分键：``{"a": {"b": 1}}`` → ``["a.b"]``。空字典本身也算一个键。"""
    keys: list[str] = []
    for key, value in data.items():
        full = f"{prefix}{key}"
        if isinstance(value, MutableMapping) and value:
            keys.extend(_flatten(value, full + "."))
        else:
            keys.append(full)
    return keys


def _get(data: dict, key: str) -> Any:
    """按点分键取值；中间缺了就返回 None。"""
    node: Any = data
    for part in key.split("."):
        if not isinstance(node, MutableMapping) or part not in node:
            return None
        node = node[part]
    return node


def _set(data: dict, key: str, value: Any) -> None:
    """按点分键写值，中间缺的字典自动建出来。"""
    parts = key.split(".")
    node = data
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value
