"""数据部分自己的错误。"""

from __future__ import annotations

from odplatform.common.errors import AnnotationError, ConfigError, DataError


class ImageError(DataError):
    """图片读不开、解不了码。"""


class VersionError(DataError):
    """数据集版本不存在，或者被改动过。"""


class SplitError(DataError):
    """划分做不出来：比例不对、组太少、类别缺份。"""


__all__ = ["AnnotationError", "ConfigError", "DataError", "ImageError", "SplitError", "VersionError"]
