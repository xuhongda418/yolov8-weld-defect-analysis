"""八个检查项，导入即登记。"""

from __future__ import annotations

from odplatform.data.validate.checks import (  # noqa: F401
    boxes,
    classes,
    coverage,
    duplicates,
    labels,
    readable,
    weld_roi,
    yaml_valid,
)

__all__ = [
    "boxes",
    "classes",
    "coverage",
    "duplicates",
    "labels",
    "readable",
    "weld_roi",
    "yaml_valid",
]
