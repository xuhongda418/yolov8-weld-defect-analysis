"""odp train：预检、训练、复现，以及本地 MLflow。"""

from __future__ import annotations

import click

from odplatform.common import paths
from odplatform.common.errors import ConfigError
from odplatform.train import service


@click.group("train")
def train_group() -> None:
    """训练：管“怎么来的”。"""


def _overrides(pairs: tuple[str, ...]) -> list[str]:
    """把 --set 收成列表。"""
    return list(pairs)


@train_group.command("check")
@click.argument("recipe")
@click.option("--set", "sets", multiple=True, help="临时覆盖配方里的一项，可以写多次。")
def train_check(recipe: str, sets: tuple[str, ...]) -> None:
    """只预检，不训练，不留记录。改完配方先跑它，直到通过。"""
    result = service.preflight(recipe, overrides=_overrides(sets))
    if result.problems:
        for index, problem in enumerate(result.problems, start=1):
            click.echo(f"  {index}. {problem}")
        raise ConfigError(
            f"预检发现 {len(result.problems)} 个问题，训练没有开始",
            hint="按每一条的提示修改配方或环境，改完先预检，再训练",
        )
    click.echo("预检通过")
    if result.version is not None:
        click.echo(f"  数据集：{result.version.label}（{result.version.counts.get('train', 0)} 训练 / {result.version.counts.get('val', 0)} 验证）")
    if result.data_yaml is not None:
        click.echo(f"  data.yaml：{paths.display(result.data_yaml)}")
    click.echo(f"  训练器：{result.recipe.trainer}，架构：{result.recipe.arch}，输入：{result.recipe.imgsz}")
    click.echo(f"  框架参数：{result.framework}")


@train_group.command("run")
@click.argument("recipe")
@click.option("--set", "sets", multiple=True, help="临时覆盖配方里的一项，例如 framework.epochs=3。")
def train_run(recipe: str, sets: tuple[str, ...]) -> None:
    """预检通过后开始训练。"""
    result = service.train(recipe, overrides=_overrides(sets))
    click.echo(f"训练完成：{result['ref']}")
    metrics = result.get("metrics") or {}
    click.echo(
        "  指标（最好的一轮）："
        + "，".join(
            f"{name} {metrics[key]:.3f}"
            for name, key in (
                ("precision", "precision"),
                ("recall", "recall"),
                ("mAP50", "mAP50"),
                ("mAP50-95", "mAP50-95"),
            )
            if isinstance(metrics.get(key), (int, float))
        )
    )
    click.echo(f"  权重：{paths.display(paths.Path(result['weights']))}")
    click.echo(f"  每轮指标：{paths.display(paths.runs_dir() / result['ref'] / 'metrics.csv')}")


@train_group.command("rerun")
@click.argument("ref")
def train_rerun(ref: str) -> None:
    """照着某次训练当时实际生效的配置再训一遍，数据集锁定在当时的版本。"""
    result = service.rerun(ref)
    click.echo(f"复现完成：{result['ref']}（复现的是 {result.get('of') or result.get('rerun_of') or ref}）")
    click.echo(f"  数据集：{result['dataset']}")
    metrics = result.get("metrics") or {}
    if metrics:
        click.echo(
            "  指标（最好的一轮）："
            + "，".join(f"{k} {v:.3f}" for k, v in metrics.items() if isinstance(v, (int, float)))
        )


@train_group.command("ui")
@click.option("--port", default=5000, show_default=True, help="本地 MLflow 的端口。")
def train_ui(port: int) -> None:
    """打开本地 MLflow，对比各次训练的曲线。按 Ctrl+C 结束。"""
    try:
        import mlflow  # noqa: F401
    except ImportError:
        raise ConfigError(
            "没有安装 mlflow，打不开本地界面",
            hint="uv sync --extra train",
        ) from None
    import subprocess
    import sys

    track = paths.area_dir("mlflow")
    track.mkdir(parents=True, exist_ok=True)
    click.echo(f"MLflow：http://127.0.0.1:{port}（数据在 {paths.display(track)}）")
    subprocess.run(
        [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", str(track), "--port", str(port)],
        check=False,
    )


__all__ = ["train_group"]
