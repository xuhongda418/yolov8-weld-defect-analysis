"""焊缝专用的两张注册表：ROI 策略与预处理步骤。

换一种工件（角焊缝改成对接焊缝）只改配置里的名字，或者多写一个文件登记进来。
"""

from __future__ import annotations

from odplatform.common.registry import make

#: ROI 策略：怎么从整张焊缝图里裁出焊缝带。
ROI_STRATEGIES = make("roi", "ROI 策略")

#: 预处理：对比度增强、去噪、锐化等，按配置顺序串起来。
TRANSFORMS = make("transforms", "预处理")

_loaded = False


def load() -> None:
    """导入全部 ROI 策略与预处理实现（导入即登记）。"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from odplatform.weld import roi, transforms  # noqa: F401
