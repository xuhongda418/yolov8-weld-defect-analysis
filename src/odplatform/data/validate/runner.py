"""跑检查项：只跑这一关需要的几项，一项出错不拖垮整份报告。

顺序按名字排，同一个名字的检查项每次跑出来的顺序都一样，报告能逐字比对。
每项都计时，慢的项一眼就能看见。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from odplatform.common import paths
from odplatform.common.errors import ConfigError, OdpError
from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.model import Sample
from odplatform.data.core.version import list_versions
from odplatform.data.validate import cache as check_cache
from odplatform.data.validate.registry import (
    ASSIGNMENT,
    CHECK_CACHE,
    CHECKS,
    DATA_YAML,
    ORIENTATION,
    Context,
    load,
)
from odplatform.data.validate.report import Issue, Report

SEVERITY_ORDER = {"error": 0, "warning": 1, "note": 2}
DISABLED = "disabled"
FAILED = "check_failed"


def run(
    samples: list[Sample],
    config: DatasetConfig,
    *,
    gate: str = "pre",
    light: bool = False,
    assignment: dict[str, str] | None = None,
) -> Report:
    """跑一遍检查项。

    Args:
        samples: 要检查的样本。
        config: 数据集配置，检查项的参数和类别表都从这里读。
        gate: pre 在重建数据时跑的检查，post 在版本写出来之后跑的检查。
        light: 只跑轻量检查（不读图），适合在命令行里随手看一眼。
        assignment: 划分结果，喂给 duplicates 和 coverage。

    Returns:
        排好序的报告。

    Raises:
        ConfigError: 停用的检查项没写原因。
        RegistryError: 检查项参数名写错，或者漏了必填参数。
    """
    load()
    report = Report(light=light)
    ctx = Context(samples=list(samples), classes=list(config.classes), root=_root(config), light=light)
    ctx.cache[ORIENTATION] = config.orientation
    ctx.cache[ASSIGNMENT] = dict(assignment or {})
    ctx.cache[DATA_YAML] = _data_yaml(config)
    store = check_cache.open_cache()
    ctx.cache[CHECK_CACHE] = store
    try:
        for entry in CHECKS.items():
            name = entry.name
            if not _in_gate(entry.meta.get("gate"), gate):
                continue
            if light and entry.meta.get("cost") != "light":
                continue
            settings = config.checks.get(name) or {}
            if not isinstance(settings, dict):
                settings = {}
            if settings.get("enabled") is False:
                report.issues.append(_disabled_issue(name, settings))
                continue
            params = dict(settings.get("params") or {})
            CHECKS.check_params(name, params)
            begin = time.perf_counter()
            try:
                report.issues.extend(_collect(CHECKS.create(name, **params), ctx))
            except Exception as exc:  # noqa: BLE001 - 一项坏了不该拖垮整份报告
                report.issues.append(
                    Issue(name, FAILED, "note", f"检查项 {name} 出错：{exc}")
                )
            finally:
                report.timings[name] = round(time.perf_counter() - begin, 6)
    finally:
        store.close()
    report.issues.sort(key=_order)
    return report


def disabled(config: DatasetConfig) -> list[str]:
    """配置里停用的检查项。

    Args:
        config: 数据集配置。

    Returns:
        停用的检查项名字，按配置里的顺序。
    """
    return [
        name
        for name, settings in (config.checks or {}).items()
        if isinstance(settings, dict) and settings.get("enabled") is False
    ]


def _collect(instance: Any, ctx: Context) -> list[Issue]:
    """跑一个检查项：能整批跑就用 run，否则逐样本 visit。"""
    whole = getattr(instance, "run", None)
    if callable(whole):
        return list(whole(ctx))
    issues: list[Issue] = []
    for sample in ctx.samples:
        issues.extend(instance.visit(sample, ctx))
    return issues


def _in_gate(gate: Any, wanted: str) -> bool:
    """这一关要不要跑这项检查。"""
    if isinstance(gate, str):
        return gate == wanted
    return wanted in tuple(gate or ())


def _disabled_issue(name: str, settings: dict[str, Any]) -> Issue:
    """停用一项检查，必须在配置里写清原因。"""
    reason = str(settings.get("reason") or "").strip()
    if not reason:
        raise ConfigError(
            f"检查项 {name} 停用了，但没写 reason",
            hint=f"停用必须写原因：在配置的 checks.{name} 里补一行 reason: 为什么停用",
        )
    return Issue(name, DISABLED, "note", f"检查项 {name} 已停用：{reason}")


def _order(issue: Issue) -> tuple[int, str, str, int]:
    """先按严重程度，再按检查项、样本、目标序号。"""
    return (
        SEVERITY_ORDER.get(issue.severity, len(SEVERITY_ORDER)),
        issue.check,
        issue.sample or "",
        -1 if issue.object_index is None else issue.object_index,
    )


def _root(config: DatasetConfig) -> Path:
    """原始数据目录：data/raw/<source.dir 或数据集名>。"""
    directory = str(config.source.get("dir") or config.name)
    candidate = Path(directory)
    if candidate.is_absolute():
        return candidate
    try:
        return paths.raw_dir() / directory
    except OdpError:
        return candidate


def _data_yaml(config: DatasetConfig) -> Path | None:
    """最新版本导出的那份 data.yaml；还没有版本时返回 None。"""
    try:
        versions = list_versions(config.name)
    except OdpError:
        return None
    if not versions:
        return None
    target = versions[0].data_yaml()
    return target if target.is_file() else None
