"""输出：把一帧的结果写出去。

约定只有三条：

* ``__init__(self, folder: Path, **params)``：folder 是这次运行的目录，params 是配置里的 params；
* ``write(frame, detections, rendered)``：每帧调一次，rendered 是画好框的图（没人要画时是 None）；
* ``close()``：收尾，关文件、写完视频、关窗口都在这里。

写文件、开窗口、编码视频都是输出自己的事，流水线只管按配置的顺序叫它们。
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from odplatform.common import logs
from odplatform.common.errors import ConfigError
from odplatform.common.registry import make

#: 输出注册表：配置里写 type，这里找实现。
OUTPUTS = make("outputs", "输出")

_loaded = False


def build_outputs(folder: Path, specs: Iterable[dict[str, Any]]) -> list[Any]:
    """按配置造一出批输出。

    Args:
        folder: 这次运行的目录，所有输出都写在它下面。
        specs: 每项是 ``{"type": ..., "params": {...}}``，按顺序生效。

    Returns:
        造好的输出对象，调用方用完要挨个 ``close()``。

    Raises:
        ConfigError: 某一项没写 type。
        RegistryError: 这个名字没有实现，或者参数名写错。
    """
    load()
    built: list[Any] = []
    for item in specs or ():
        spec = dict(item or {})
        kind = str(spec.pop("type", "") or "").strip()
        if not kind:
            raise ConfigError(
                "输出没有写 type",
                hint=f"可选的有：{'、'.join(OUTPUTS.names) or '（空表）'}",
            )
        params = dict(spec.pop("params", None) or spec)
        OUTPUTS.check_params(kind, {"folder": folder, **params})
        built.append(OUTPUTS.get(kind)(folder, **params))
    return built


def close_all(outputs: Iterable[Any]) -> None:
    """挨个收尾；中途出错只记日志，不影响别的输出。"""
    for sink in outputs:
        try:
            sink.close()
        except OSError as exc:
            logs.warning("输出 %s 收尾时出错：%s", type(sink).__name__, exc)


def load() -> None:
    """导入全部输出实现（导入即登记）。"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from odplatform.infer import outputs  # noqa: F401
