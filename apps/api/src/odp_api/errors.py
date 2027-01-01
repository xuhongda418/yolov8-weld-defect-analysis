"""把平台错误转成 HTTP 响应。

平台自己抛的 ``OdpError`` 带着“发生了什么”和“怎么改”，这里原样带出去，
前端只要读 ``message`` 和 ``hint`` 就能提示用户，不用再猜状态码。
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from odplatform.common.errors import (
    ConfigError,
    DataError,
    NotFoundError,
    OdpError,
    RegistryError,
    UsageError,
    WorkspaceError,
)

#: 错误类型 → 状态码。找不到就按 400 处理。
STATUS: dict[type[OdpError], int] = {
    NotFoundError: 404,
    UsageError: 400,
    ConfigError: 409,
    DataError: 422,
    RegistryError: 501,
    WorkspaceError: 503,
}


def status_of(exc: OdpError) -> int:
    """这个错误该回什么状态码。"""
    for kind, code in STATUS.items():
        if isinstance(exc, kind):
            return code
    return 400


def payload(exc: OdpError) -> dict[str, str]:
    """错误响应体。"""
    return {"message": exc.message, "hint": exc.hint}


def install(app: FastAPI) -> None:
    """挂上两个处理器：平台错误和参数校验错误，格式统一成 message/hint。"""

    @app.exception_handler(OdpError)
    async def _odp_error(_request: Any, exc: OdpError) -> JSONResponse:
        return JSONResponse(status_code=status_of(exc), content=payload(exc))

    @app.exception_handler(RequestValidationError)
    async def _invalid(_request: Any, exc: RequestValidationError) -> JSONResponse:
        details = exc.errors()[:3]
        hint = "；".join(
            f"{'.'.join(str(part) for part in item.get('loc') or ())}：{item.get('msg')}"
            for item in details
        )
        return JSONResponse(
            status_code=422,
            content={"message": "请求参数不合法", "hint": hint or "照着接口文档检查字段名和类型"},
        )
