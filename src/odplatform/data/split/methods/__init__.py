"""五种划分方法，导入即登记。"""

from __future__ import annotations

from odplatform.data.split.methods import group, hash, preset, random, stratified  # noqa: F401

__all__ = ["group", "hash", "preset", "random", "stratified"]
