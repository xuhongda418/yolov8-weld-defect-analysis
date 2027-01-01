"""odp model：列出、看说明、起别名、导出、测速。"""

from __future__ import annotations

from pathlib import Path

import click

from odplatform.common import paths
from odplatform.common.errors import ConfigError
from odplatform.cli.table import format_bytes, format_table
from odplatform.data.core import version as versions
from odplatform.models import bench, catalog
from odplatform.models.exporters import exporter


@click.group("model")
def model_group() -> None:
    """模型：归档、别名、导出与测速。"""


@model_group.command("list")
@click.option("--dataset", help="只看这个数据集，也能写 名称@版本编号。")
@click.option("--sort", "sort_by", default="", help="按这个指标从高到低，例如 mAP50-95。")
def model_list(dataset: str | None, sort_by: str) -> None:
    """列出全部模型。只读说明，不加载权重。"""
    entries = catalog.list_models(dataset)
    if sort_by:
        entries = catalog.sort_models(entries, sort_by)
    if not entries:
        click.echo("还没有模型：先 odp train run 配方")
        return
    rows = [
        [
            entry.card.display_name,
            "、".join(entry.aliases) or "—",
            entry.card.dataset,
            f"{entry.card.metrics.get('mAP50', 0):.3f}",
            f"{entry.card.metrics.get('mAP50-95', 0):.3f}",
            entry.ref,
        ]
        for entry in entries
    ]
    for line in format_table(["显示名", "别名", "数据集", "mAP50", "mAP50-95", "引用"], rows, right=(3, 4)):
        click.echo(line)


@model_group.command("show")
@click.argument("model")
def model_show(model: str) -> None:
    """看一个模型的全部信息，顺带核对权重有没有被换过。"""
    entry = catalog.find_model(model)
    card = entry.card
    click.echo(f"{card.display_name}（{card.ref}）")
    if card.aliases:
        click.echo(f"  别名：{'、'.join(card.aliases)}")
    click.echo(f"  架构：{card.arch}（{card.task}），输入尺寸 {card.imgsz}")
    click.echo(f"  类别：{'、'.join(card.classes)}")
    click.echo(f"  数据集：{card.dataset}（{card.dataset_fp[:24]}…）")
    if card.metrics:
        click.echo("  指标：" + "，".join(f"{k} {v:.3f}" for k, v in card.metrics.items() if isinstance(v, (int, float))))
    click.echo(f"  权重：{paths.display(card.weight_path())}")
    if card.thresholds:
        click.echo("  推理阈值：" + "，".join(f"{k} {v:.4f}" for k, v in card.thresholds.items()) + f"（来自 {card.thresholds_from}）")
    else:
        click.echo("  推理阈值：—（先评 val，再 eval errors --apply-thresholds）")
    ok, why = catalog.weights_status(entry)
    click.echo(f"  权重核对：{why}")
    if card.exports:
        click.echo(f"  导出：{len(card.exports)} 次，最近一次 {card.exports[-1].get('format')} → {Path(str(card.exports[-1].get('path'))).name}")


@model_group.command("alias")
@click.argument("target")
@click.argument("alias")
def model_alias(target: str, alias: str) -> None:
    """给模型起个好记的名字，之后评估、推理都用它。"""
    ref = catalog.add_alias(target, alias)
    click.echo(f"别名 {alias} → {ref}")


@model_group.command("export")
@click.argument("model")
@click.option("--format", "fmt", default="onnx", show_default=True, help="onnx 或 tensorrt。")
@click.option("--imgsz", type=int, default=0, help="导出用的输入尺寸，不写就用训练时的。")
@click.option("--opset", type=int, default=17, show_default=True, help="ONNX 算子集版本。")
@click.option("--dynamic", is_flag=True, help="输入尺寸可变。")
@click.option("--check-images", type=int, default=20, show_default=True, help="用几张图核对，写 0 不核对。")
def model_export(model: str, fmt: str, imgsz: int, opset: int, dynamic: bool, check_images: int) -> None:
    """导出模型，并自动用测试集的图和原模型核对一遍。"""
    entry = catalog.find_model(model)
    result = exporter.export(
        entry.card,
        fmt,
        imgsz=imgsz or None,
        opset=opset,
        dynamic=dynamic,
        check_images=check_images,
    )
    click.echo(f"导出完成：{paths.display(Path(result['path']))}（{format_bytes(result['size'])}）")
    check = result.get("check") or {}
    if check:
        click.echo(
            f"  核对（{check.get('images', 0)} 张图）：原模型 {check.get('before', 0)} 个框，"
            f"导出后 {check.get('after', 0)} 个，配上 {check.get('matched', 0)} 个"
            + (f"（{check.get('ratio', 0):.0%}）" if check.get("ratio") is not None else "")
        )
    click.echo(f"  md5：{result['md5']}")
    click.echo(f"  精度要重新评估才算数：odp eval run {entry.card.ref} --predictor {fmt}")


@model_group.command("bench")
@click.argument("model")
@click.option("--backends", default="", help="测哪些后端，逗号分隔；默认用模型自己的。")
@click.option("--images", type=int, default=10, show_default=True, help="轮流用测试集的几张图。")
@click.option("--repeat", type=int, default=20, show_default=True, help="每个后端测几次。")
@click.option("--warmup", type=int, default=3, show_default=True, help="先预热几次。")
def model_bench(model: str, backends: str, images: int, repeat: int, warmup: int) -> None:
    """比较各个后端处理一张图要多久。"""
    entry = catalog.find_model(model)
    names = [name.strip() for name in backends.split(",") if name.strip()] or [entry.card.predictor]
    sample = test_images(entry, images)
    if not sample:
        raise ConfigError(
            "测试集里没有可用的图片，没法测速",
            hint="先 odp data prepare，或者用 --backends 换一个能跑的模型",
        )
    result = bench.bench_backends(entry, names, sample, repeat=repeat, warmup=warmup)
    click.echo(f"{entry.card.display_name}：单张图的耗时（预热 {warmup} 次，测 {repeat} 次，轮流用 {len(sample)} 张图）")
    rows = []
    for name, data in result.items():
        if "error" in data:
            rows.append([name, "—", "—", "—", "—", data["error"]])
        else:
            rows.append(
                [
                    name,
                    f"{data['mean_s'] * 1000:.1f} ms",
                    f"{data['median_s'] * 1000:.1f} ms",
                    f"{data['p95_s'] * 1000:.1f} ms",
                    f"{data.get('fps', 0):.1f}",
                    "",
                ]
            )
    for line in format_table(["后端", "平均", "中位数", "P95", "每秒张数", "说明"], rows, right=(1, 2, 3, 4)):
        click.echo(line)


def test_images(entry, limit: int = 10) -> list[Path]:
    """从模型训练时那一版数据的测试集里挑几张图。"""
    try:
        version = versions.find_version(entry.card.dataset_name, entry.card.dataset_version or None)
    except Exception:  # noqa: BLE001 - 数据版本被清理了也不该挡住测速
        return []
    samples = {sample.id: sample for sample in version.samples()}
    chosen = []
    for sample_id in version.split().ids("test"):
        sample = samples.get(sample_id)
        if sample and Path(sample.path).is_file():
            chosen.append(Path(sample.path))
        if len(chosen) >= limit:
            break
    return chosen
