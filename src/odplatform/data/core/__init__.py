"""数据部分的公共底座：统一表示、配置、指纹、版本、清单。

转换、划分、质检三个子包都只依赖这里，彼此不依赖。
"""

from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.manifest import read_manifest, read_split, write_manifest, write_split
from odplatform.data.core.model import (
    PARTS,
    STATUS_LABELED,
    STATUS_NO_OBJECTS,
    STATUS_UNLABELED,
    STATUS_TEXT,
    Box,
    Obj,
    Sample,
    SourceData,
    Split,
)
from odplatform.data.core.version import (
    DatasetVersion,
    create_version,
    find_version,
    list_versions,
    verify,
)

__all__ = [
    "PARTS",
    "STATUS_LABELED",
    "STATUS_NO_OBJECTS",
    "STATUS_TEXT",
    "STATUS_UNLABELED",
    "Box",
    "DatasetConfig",
    "DatasetVersion",
    "Obj",
    "Sample",
    "SourceData",
    "Split",
    "create_version",
    "find_version",
    "list_versions",
    "read_manifest",
    "read_split",
    "verify",
    "write_manifest",
    "write_split",
]
