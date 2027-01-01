"""实验记录（MLflow）。

配方里写 ``tracking: {mlflow: true}`` 才记，记在本机工作区的 ``mlflow/`` 目录里，不联网。
整条链路都能降级：没装 mlflow、目录写不进去、MLflow 版本接口变了，
都只记一条警告然后照常训练——训练本身不该被记录工具拖死。
"""

from __future__ import annotations

from typing import Any

from odplatform.common import logs, paths
from odplatform.train.registry import TrainContext


def start(ctx: TrainContext) -> str:
    """按配方开一次实验记录。

    Args:
        ctx: 训练上下文。

    Returns:
        MLflow 的 run id；没开成（没要求记、没装 mlflow、本机目录不可用）时返回空字符串。
    """
    settings: dict[str, Any] = dict(ctx.recipe.tracking or {})
    if not settings.get("mlflow"):
        return ""
    try:
        import mlflow
    except ImportError:
        logs.warning("配方要求记 MLflow，但环境里没有 mlflow；这次不记录（uv sync --extra train）")
        return ""
    try:
        mlflow.set_tracking_uri(f"file:{paths.area_dir('mlflow').as_posix()}")
        mlflow.set_experiment(str(settings.get("experiment") or ctx.recipe.name))
        active = mlflow.start_run(run_name=str(ctx.run.run if ctx.run else ctx.recipe.name))
        handle = str(active.info.run_id)
        mlflow.end_run()
        logs.info("实验记录已开：mlflow run %s", handle)
        return handle
    except Exception as exc:  # noqa: BLE001 - 记录工具的任何毛病都不该中断训练
        logs.warning("MLflow 不可用（%s），这次不记录", exc)
        return ""


def log(handle: str, row: dict) -> None:
    """把 metrics.csv 的一行记进去；handle 为空时什么都不做。"""
    if not handle:
        return
    numbers = {
        key: float(value)
        for key, value in row.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and key != "epoch"
    }
    if not numbers:
        return
    step = int(row.get("epoch") or 0)
    try:
        import mlflow

        with mlflow.start_run(run_id=handle):
            mlflow.log_metrics(numbers, step=step)
    except Exception as exc:  # noqa: BLE001 - 同上，只变少几行记录
        logs.debug("这一轮没能写进 MLflow（%s）", exc)


def finish(handle: str) -> None:
    """收尾。记不成也照常返回，训练已经成功了。"""
    if not handle:
        return
    try:
        import mlflow

        mlflow.end_run()
    except Exception as exc:  # noqa: BLE001 - 同上
        logs.debug("MLflow 收尾失败（%s）", exc)
