"""模型目录：列出、查找、起别名、核对权重。

只读 model.json，不加载权重，几十个模型也很快。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from odplatform.common import fileio, paths, runs
from odplatform.common.errors import ConfigError, NotFoundError
from odplatform.common.naming import validate_name
from odplatform.models.card import CARD, ModelCard


@dataclass
class ModelEntry:
    """目录里的一项。"""

    card: ModelCard
    path: Path
    run: dict[str, Any]

    @property
    def ref(self) -> str:
        """训练运行引用。"""
        return self.card.ref

    @property
    def dir(self) -> Path:
        """训练运行目录。"""
        return self.path.parent

    @property
    def aliases(self) -> list[str]:
        """别名列表。"""
        return list(self.card.aliases)


def list_models(dataset: str | None = None) -> list[ModelEntry]:
    """列出全部模型，新的在前。可以只看某个数据集（也能写 名称@版本）。"""
    root = paths.runs_dir()
    if not root.is_dir():
        return []
    entries: list[ModelEntry] = []
    for path in root.glob("*/*/*/model.json"):
        try:
            card = ModelCard.load(path)
        except (OSError, ValueError):
            continue
        if dataset:
            want = dataset.strip()
            have = card.dataset
            if want != have and want != card.dataset_name and not have.startswith(want + "@"):
                continue
        run_file = path.parent / "run.json"
        run = fileio.read_json(run_file) if run_file.is_file() else {}
        entries.append(ModelEntry(card, path, run))
    entries.sort(key=lambda e: e.card.created_at, reverse=True)
    return entries


def get(ref: str) -> ModelEntry:
    """按训练引用取一个模型。

    Raises:
        NotFoundError: 那个运行里没有 model.json。
    """
    directory = paths.get_workspace() / "runs" / ref
    card_path = directory / CARD
    if not card_path.is_file():
        raise NotFoundError(
            f"{ref} 里没有 model.json",
            hint="这次运行没有训练成功，或者训练器没有写模型说明",
        )
    run_file = directory / "run.json"
    run = fileio.read_json(run_file) if run_file.is_file() else {}
    return ModelEntry(ModelCard.load(card_path), card_path, run)


def find_model(name: str) -> ModelEntry:
    """按别名、引用、显示名或编号找模型。

    顺序：别名 → 完整引用 → 显示名 → 运行编号前缀。

    Raises:
        NotFoundError: 找不到，或者对上了好几个。
    """
    text = name.strip().strip("/")
    entries = list_models()
    if not entries:
        raise NotFoundError("还没有任何模型", hint="先执行 odp train run 配方")
    for entry in entries:
        if text in entry.aliases:
            return entry
    for entry in entries:
        if entry.card.ref == text or entry.card.ref.endswith("/" + text):
            return entry
    exact = [e for e in entries if e.card.display_name == text]
    if len(exact) == 1:
        return exact[0]
    prefix = [e for e in entries if e.card.display_name.startswith(text) or e.ref.split("/")[-1].startswith(text)]
    if len(prefix) == 1:
        return prefix[0]
    if prefix:
        raise NotFoundError(
            f"“{name}”对上了 {len(prefix)} 个模型",
            hint="多写几位，或者用别名：odp model alias 训练编号 别名",
        )
    raise NotFoundError(
        f"找不到模型“{name}”",
        hint="用 odp model list 查；别名要先 odp model alias 起一个",
    )


def add_alias(target: str, alias: str) -> str:
    """给模型起别名。一个别名只指向一个模型，会自动从原来那个上摘下来。"""
    validate_name(alias, kind="别名")
    entry = find_model(target)
    for other in list_models():
        if alias in other.card.aliases and other.ref != entry.ref:
            other.card.aliases = [a for a in other.card.aliases if a != alias]
            other.card.save(other.path)
    if alias not in entry.card.aliases:
        entry.card.aliases.append(alias)
        entry.card.save(entry.path)
    return entry.ref


def remove_alias(alias: str) -> str:
    """摘掉一个别名。"""
    entry = find_model(alias)
    entry.card.aliases = [a for a in entry.card.aliases if a != alias]
    entry.card.save(entry.path)
    return entry.ref


def save_card(card: ModelCard) -> Path:
    """写回模型说明。任何改动都走这里，保证只有一处写 model.json。"""
    return card.save()


def weights_status(entry: ModelEntry) -> tuple[bool, str]:
    """核对权重有没有被换过。返回（一致，说明）。"""
    path = entry.card.weight_path()
    expected = str(entry.card.weights.get("md5") or "")
    if not path.is_file():
        return False, f"权重文件不在了：{paths.display(path)}"
    if not expected:
        return True, "模型说明里没有记 md5，跳过核对"
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if digest != expected:
        return False, f"权重文件的 md5 是 {digest[:12]}…，权重被替换过"
    return True, "md5 一致"


def sort_models(entries: list[ModelEntry], metric: str = "mAP50-95") -> list[ModelEntry]:
    """按指标从高到低排。"""

    def key(entry: ModelEntry) -> float:
        value = entry.card.metrics.get(metric)
        return float(value) if isinstance(value, (int, float)) else -1.0

    return sorted(entries, key=key, reverse=True)


def require_ready(entry: ModelEntry) -> ModelCard:
    """要求这个模型能直接用（有全部类别的推理阈值）。

    Raises:
        ConfigError: 还没选阈值。
    """
    if not entry.card.ready:
        raise ConfigError(
            f"模型 {entry.card.display_name} 还没有完整的推理阈值",
            hint="先 odp eval run 模型 --part val，再 odp eval errors 评估编号 --apply-thresholds",
        )
    return entry.card


def dataset_versions(dataset: str) -> list[str]:
    """这个数据集有哪些版本（只看 run.json，避免依赖数据模块）。"""
    seen: list[str] = []
    for row in runs.list_runs(dataset=dataset, stage="data", status="succeeded"):
        version = str((row.get("summary") or {}).get("version") or "")
        if version and version not in seen:
            seen.append(version)
    return seen
