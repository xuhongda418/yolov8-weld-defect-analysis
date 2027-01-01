"""模型列表与切换。

列表只读 ``model.json``，不加载权重，几十个模型也很快；
“当前模型”存在数据库的 settings 表里，另在 ``var/api/settings.json`` 留一份，
这样服务重启、甚至库被删掉，界面上还是上次选的那个。
"""

from __future__ import annotations

import sqlite3
from typing import Any

from odplatform.common import logs
from odplatform.common.errors import NotFoundError
from odplatform.models import catalog as model_catalog
from odplatform.models.catalog import ModelEntry

from . import config, db, detector

#: settings 表里存当前模型的键名。
MODEL_KEY = "model"


def list_models(conn: sqlite3.Connection) -> dict[str, Any]:
    """全部模型，加上现在用的是哪个。"""
    entries = model_catalog.list_models()
    current = current_ref(conn) or _newest_ready(entries)
    items = [
        {
            "ref": entry.card.ref,
            "display_name": entry.card.display_name,
            "arch": entry.card.arch,
            "classes": list(entry.card.classes),
            "display_names": dict(entry.card.display_names),
            "dataset": entry.card.dataset,
            "metrics": dict(entry.card.metrics),
            "thresholds": dict(entry.card.thresholds),
            "ready": bool(entry.card.ready),
            "current": entry.card.ref == current,
        }
        for entry in entries
    ]
    return {"items": items, "current": current}


def current_ref(conn: sqlite3.Connection) -> str:
    """数据库里记的当前模型；没选过就是空字符串。"""
    return db.get_setting(conn, MODEL_KEY, "")


def set_current(conn: sqlite3.Connection, ref: str) -> dict[str, str]:
    """切换当前模型。

    Args:
        conn: 数据库连接。
        ref: 模型引用、别名或显示名，能唯一对上就行。

    Raises:
        NotFoundError: 找不到这个模型，或者对上了好几个。

    Returns:
        ``{"current": 训练运行引用}``。
    """
    entry = model_catalog.find_model(ref)
    db.set_setting(conn, MODEL_KEY, entry.card.ref)
    config.persist(model=entry.card.ref)
    detector.forget(entry.card.ref)  # 换模型之后按新的阈值和类别重新读一遍
    logs.info("当前模型切换成 %s（%s）", entry.card.display_name, entry.card.ref)
    return {"current": entry.card.ref}


def entry_of(conn: sqlite3.Connection) -> ModelEntry | None:
    """现在该用哪个模型：库里记着的那个，对上就用；没选过就用最新的可用模型。"""
    ref = current_ref(conn)
    if ref:
        try:
            return model_catalog.find_model(ref)
        except NotFoundError:
            logs.warning("记着的模型 %s 不在了，改用最新的可用模型", ref)
    entries = model_catalog.list_models()
    ready = [entry for entry in entries if entry.card.ready]
    if ready:
        return ready[0]
    return entries[0] if entries else None


def require_entry(conn: sqlite3.Connection) -> ModelEntry:
    """要一个模型，没有就说清楚怎么弄一个。

    Raises:
        NotFoundError: 一个模型都没有。
    """
    entry = entry_of(conn)
    if entry is None:
        raise NotFoundError(
            "还没有任何模型",
            hint="先 odp train run 配方训练一个，再 GET /api/v1/models 看看能不能用",
        )
    return entry


def require_ready_entry(conn: sqlite3.Connection) -> ModelEntry:
    """要一个能直接推理的模型（每类阈值齐全）。

    Raises:
        NotFoundError: 一个模型都没有。
        ConfigError: 模型没有完整的每类阈值。
    """
    entry = require_entry(conn)
    model_catalog.require_ready(entry)
    return entry


def dataset_name(conn: sqlite3.Connection) -> str:
    """当前模型训练用的数据集名；没有模型就用工作区默认数据集。"""
    entry = entry_of(conn)
    if entry is None or not entry.card.dataset_name:
        return config.default_dataset()
    return entry.card.dataset_name


def _newest_ready(entries: list[ModelEntry]) -> str:
    """最新的、阈值齐全的那个模型的引用。"""
    for entry in entries:
        if entry.card.ready:
            return entry.card.ref
    return entries[0].card.ref if entries else ""
