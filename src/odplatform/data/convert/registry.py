"""读取器与写出器的注册表。

一种标注格式一个读取器，一种输出格式一个写出器，都登记到这两张表里。
实现文件只在第一次用到时导入，没装齐依赖也不影响别的指令。
"""

from __future__ import annotations

from odplatform.common.registry import make

#: 读取器：把一种标注格式读成统一表示。
READERS = make("readers", "读取器")

#: 写出器：把统一表示写成一种标注格式。
WRITERS = make("writers", "写出器")

_loaded = False


def load() -> None:
    """导入全部读取器与写出器（导入即登记）。"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from odplatform.data.convert import readers, writers  # noqa: F401
