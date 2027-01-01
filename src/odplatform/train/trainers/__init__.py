"""训练器实现。导入即登记进 ``train.TRAINERS``。"""

from __future__ import annotations

from odplatform.train.trainers import demo, yolo  # noqa: F401

__all__ = ["demo", "yolo"]
