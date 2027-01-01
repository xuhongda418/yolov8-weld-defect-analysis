"""统一错误与退出码。

整个平台只抛两种东西：能自己处理的 ``OdpError``（打印“错误 / 提示”两行，退出码 1），
以及编程错误（照常抛堆栈，说明是平台自己坏了）。命令写法不对由 click 负责，退出码 2。
"""

from __future__ import annotations

from typing import NoReturn

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130


class OdpError(Exception):
    """平台能自己处理的错误。

    Args:
        message: 发生了什么，一句话说清。
        hint: 怎么改，一到两句，能直接照着做。
    """

    exit_code = EXIT_ERROR

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        return self.message


class UsageError(OdpError):
    """参数写法不对：两个都写了、一个都没写、格式不认。"""

    exit_code = EXIT_USAGE


class WorkspaceError(OdpError):
    """找不到工作区，或者工作区缺东西。"""


class ConfigError(OdpError):
    """配置写错了：名字、参数、类别表对不上。"""


class DataError(OdpError):
    """数据本身有问题：读不进来、版本不存在、被动过。"""


class AnnotationError(DataError):
    """标注文件读不懂，或者和图片对不上。"""


class NotFoundError(OdpError):
    """要找的东西不存在：运行、模型、版本、批次。"""


class RegistryError(OdpError):
    """注册表里没有这个名字，或者实现缺依赖。"""


def fail(message: str, hint: str = "") -> NoReturn:
    """抛一个平台能自己处理的错误。"""
    raise OdpError(message, hint)
