"""划分比例与稳定抽样。

比例只在 ``check`` 里核对一次，之后处处用同一个结果；抽样只认 sha256，
所以同一份数据在别人的机器上也能划出一模一样的三份。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from odplatform.common.errors import ConfigError
from odplatform.data.core.model import PARTS

#: 取哈希的前 8 个十六进制位换算成小数，百万张图也撞不上。
BITS = 8
SCALE = float(16**BITS)
TOLERANCE = 1e-6


def check(ratios: Sequence[float]) -> tuple[float, float, float]:
    """核对三个比例。

    Args:
        ratios: 依次是 train、val、test 的比例。

    Returns:
        三个浮点比例，顺序与 ``PARTS`` 一致。

    Raises:
        ConfigError: 不是三个数、有负数、或者加起来不等于 1。
    """
    values = [float(value) for value in ratios]
    if len(values) != 3:
        raise ConfigError(
            f"划分比例要三个数，现在写的是 {list(ratios)}",
            hint="依次是 train、val、test，例如 [0.7, 0.15, 0.15]",
        )
    if any(value < 0 for value in values):
        raise ConfigError(
            f"划分比例不能是负数，现在写的是 {list(ratios)}",
            hint="改成 0 到 1 之间的数",
        )
    if abs(sum(values) - 1.0) > TOLERANCE:
        raise ConfigError(
            f"划分比例加起来要等于 1，现在是 {sum(values):.6f}",
            hint="例如 [0.7, 0.15, 0.15]",
        )
    return values[0], values[1], values[2]


def unit(key: str, salt: str = "") -> float:
    """把一个字符串稳定地映射到 [0, 1)。

    Args:
        key: 任意字符串，划分时用样本身份。
        salt: 加在后面的扰动，换一个值整批重划。

    Returns:
        一个不小于 0 且小于 1 的小数；同样的写法永远得到同样的数。
    """
    digest = hashlib.sha256(f"{key}{salt}".encode()).hexdigest()
    return int(digest[:BITS], 16) / SCALE


def pick(value: float, ratios: Sequence[float]) -> str:
    """按比例落位：[0, r0) 是 train，[r0, r0+r1) 是 val，其余是 test。

    Args:
        value: ``unit`` 给出的 [0, 1) 小数。
        ratios: 三个比例。

    Returns:
        份名（train、val、test 之一）。
    """
    first = float(ratios[0])
    second = first + float(ratios[1])
    if value < first:
        return PARTS[0]
    if value < second:
        return PARTS[1]
    return PARTS[2]
