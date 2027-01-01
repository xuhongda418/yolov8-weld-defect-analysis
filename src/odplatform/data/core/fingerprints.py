"""四层指纹：原始数据、处理设置、处理逻辑，最后合成数据集版本编号。

三样里任何一样变了，编号就变；只改显示名（display_names）不算变，因为图里的目标没变。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from odplatform.common import fingerprint

#: 处理逻辑的版本号。改了换算、清洗、导出的算法就加一，老版本的编号跟着变。
PIPELINE_VERSION = 2


def raw_fingerprint(raw_dir: Path) -> str:
    """原始数据的指纹：每个文件的路径、大小、内容哈希。"""
    return fingerprint.of_tree(raw_dir)


def settings_fingerprint(settings: dict[str, Any]) -> str:
    """处理设置的指纹。显示名不影响结果，不参与。"""
    keep = {
        key: settings.get(key)
        for key in (
            "format",
            "task",
            "classes",
            "source",
            "split",
            "clean",
            "checks",
            "detect",
            "weld",
        )
    }
    return fingerprint.of_data(keep)


def processing_fingerprint() -> str:
    """处理逻辑的指纹。"""
    return fingerprint.of_data({"pipeline": PIPELINE_VERSION})


def dataset_fingerprint(raw: str, settings: str, processing: str) -> str:
    """三样合起来算版本编号。"""
    return fingerprint.of_data({"raw": raw, "settings": settings, "processing": processing})


def short(fingerprint_text: str, length: int = 12) -> str:
    """12 位版本编号。"""
    return fingerprint.short(fingerprint_text, length)
