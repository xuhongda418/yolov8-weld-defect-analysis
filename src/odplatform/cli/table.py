"""终端表格（命令行专用入口）。

实现放在 ``common.table``，评估和推理也会用它拼几行文字；这里只做转出，
所以 ``odp`` 的各个子指令照旧 ``from odplatform.cli.table import format_table``。
"""

from __future__ import annotations

from odplatform.common.table import format_bytes, format_seconds, format_table, pad, width

__all__ = ["format_bytes", "format_seconds", "format_table", "pad", "width"]
