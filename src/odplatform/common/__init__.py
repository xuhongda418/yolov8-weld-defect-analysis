"""底层工具：工作区、运行记录、日志、计时、注册表、指纹、绘制。"""

from odplatform.common.errors import (
    EXIT_ERROR,
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
    AnnotationError,
    ConfigError,
    DataError,
    NotFoundError,
    OdpError,
    RegistryError,
    UsageError,
    WorkspaceError,
    fail,
)

__all__ = [
    "EXIT_ERROR",
    "EXIT_INTERRUPTED",
    "EXIT_OK",
    "EXIT_USAGE",
    "AnnotationError",
    "ConfigError",
    "DataError",
    "NotFoundError",
    "OdpError",
    "RegistryError",
    "UsageError",
    "WorkspaceError",
    "fail",
]
