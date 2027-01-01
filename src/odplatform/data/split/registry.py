"""划分方法注册表。

一种方法一个文件，都登记到这张表里。``odp registry list splitters`` 直接读它。
方法文件只在第一次用到时导入，没装齐也不影响别的指令。
"""

from __future__ import annotations

from odplatform.common.registry import make

SPLITTERS = make("splitters", "划分方法")

_loaded = False


def load() -> None:
    """导入全部划分方法（导入即登记）。"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from odplatform.data.split import methods  # noqa: F401
