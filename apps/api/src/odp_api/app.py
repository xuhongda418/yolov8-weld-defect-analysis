"""Web 入口：``create_app`` 造应用，``main`` 起 uvicorn。

启动方式：``uv run odp-api --web apps/web/dist --alarm-class crack``。
fastapi / uvicorn / python-multipart 是可选依赖（``uv sync --extra web``）：
缺了不会甩一堆堆栈出来，只打印“错误 / 提示”两行，告诉人怎么装。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from odplatform import __version__
from odplatform.common import logs
from odplatform.common.errors import NotFoundError, OdpError

from . import config, db
from .config import API_PREFIX, Settings

#: 缺依赖时给的那一句提示。
WEB_HINT = "uv sync --extra web"

#: 前端还没构建时的回复。
NO_WEB = {
    "message": "前端还没构建",
    "hint": "在 apps/web 里执行 npm run build，然后用 --web apps/web/dist 启动",
}


def create_app(settings: Settings) -> Any:
    """造一个 FastAPI 应用。

    Args:
        settings: 启动设置。

    Returns:
        可以直接交给 uvicorn 的应用。

    Raises:
        OdpError: 缺少 Web 可选依赖。
    """
    try:
        from fastapi import FastAPI
    except ImportError as exc:
        raise OdpError(f"缺少 Web 依赖：{exc.name or 'fastapi'}", hint=WEB_HINT) from None
    try:
        from . import errors, routes
    except ImportError as exc:
        raise OdpError(f"缺少 Web 依赖：{exc.name or 'fastapi'}", hint=WEB_HINT) from None
    db.init()
    app = FastAPI(title="焊缝缺陷检测 Web 后端", version=__version__)
    errors.install(app)
    app.include_router(routes.build(settings))
    _mount_front(app, settings)
    return app


def main(argv: list[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表；不写就取 ``sys.argv[1:]``。

    Returns:
        退出码：0 正常，1 起不来。
    """
    logs.setup()
    try:
        settings = config.load(argv)
        app = create_app(settings)
    except OdpError as exc:
        _fail(exc)
        return 1
    try:
        import uvicorn
    except ImportError:
        _fail(OdpError("缺少 Web 依赖：uvicorn", hint=WEB_HINT))
        return 1
    logs.info(
        "服务启动：http://%s:%d%s（前端：%s）",
        settings.host,
        settings.port,
        API_PREFIX,
        settings.web_dir or "未挂载",
    )
    uvicorn.run(app, host=settings.host, port=settings.port)
    return 0


def _mount_front(app: Any, settings: Settings) -> None:
    """挂上前端构建产物；目录不在就只提供接口，并在首页说清楚怎么构建。"""
    from fastapi.responses import FileResponse, JSONResponse

    folder = Path(settings.web_dir) if settings.web_dir else None
    if folder is None or not folder.is_dir():
        @app.get("/", include_in_schema=False)
        def no_front() -> Any:
            return NO_WEB

        return
    index = folder / "index.html"
    assets = folder / "assets"
    if assets.is_dir():
        from fastapi.staticfiles import StaticFiles

        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/", include_in_schema=False)
    def home() -> Any:
        if index.is_file():
            return FileResponse(index)
        return JSONResponse(NO_WEB, status_code=404)

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> Any:
        """单页应用的回退：认不出的一律交给 index.html 自己路由。"""
        parts = Path(path).parts
        if path.startswith("api/") or ".." in parts:
            raise NotFoundError(
                f"没有这个接口：/{path}",
                hint=f"接口都在 {API_PREFIX} 下，GET /docs 看全部接口",
            )
        candidate = folder / path
        if path and candidate.is_file():
            return FileResponse(candidate)
        if index.is_file():
            return FileResponse(index)
        return JSONResponse(NO_WEB, status_code=404)


def _fail(exc: OdpError) -> None:
    """按平台的写法打印两行：错误说发生了什么，提示说怎么改。"""
    print(f"错误：{exc.message}", file=sys.stderr)
    if exc.hint:
        print(f"提示：{exc.hint}", file=sys.stderr)
