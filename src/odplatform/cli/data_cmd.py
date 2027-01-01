"""odp data：生成配置初稿、换格式、质检、划分与版本。"""

from __future__ import annotations

from pathlib import Path

import click

from odplatform.common import paths
from odplatform.common.errors import OdpError
from odplatform.common.naming import validate_name
from odplatform.cli.table import format_table
from odplatform.data import pipeline
from odplatform.data.core import version as versions
from odplatform.data.convert import service as convert


@click.group("data")
def data_group() -> None:
    """数据：从原始数据到一个能拿去训练的版本。"""


@data_group.command("new")
@click.argument("dataset")
@click.option("--format", "fmt", required=True, help="voc、coco、yolo、labelme 或 csv。")
@click.option("--source", help="原始数据在 data/raw/ 下的哪个目录，不写就和数据集同名。")
def data_new(dataset: str, fmt: str, source: str | None) -> None:
    """读一遍原始数据，生成配置初稿：统计类别，认出数据自带的划分。"""
    validate_name(dataset, kind="数据集名")
    config, found = convert.new_dataset(dataset, fmt, source=source)
    click.echo(f"已生成配置初稿：{paths.display(config.path)}")
    click.echo(f"  {found.describe()}")
    click.echo(f"  从原始数据统计出 {len(config.classes)} 个类别：{'、'.join(config.classes)}（顺序就是编号，请确认）")
    if found.preset:
        click.echo(f"  数据自带划分：{found.preset and ', '.join(f'{k} {v} 张' for k, v in _counts(found.preset).items())}，已写进配置的 split")
    if not config.classes:
        click.echo("提示：还没有统计出类别：把数据放进 data/raw/ 之后删掉这份初稿，再执行一次")


def _counts(preset: dict[str, str]) -> dict[str, int]:
    """自带划分每份多少张。"""
    result: dict[str, int] = {}
    for part in preset.values():
        result[part] = result.get(part, 0) + 1
    return result


@data_group.command("convert")
@click.argument("dataset")
@click.option("--to", "to", required=True, help="yolo、coco 或 voc。")
def data_convert(dataset: str, to: str) -> None:
    """换成另一种格式，顺便确认数据读得对不对。"""
    result = pipeline.convert(dataset, to)
    click.echo(f"已转换数据集 {dataset}：{result['from']} → {result['to']}")
    click.echo(f"  样本 {result['images']} 张，目标 {result['objects']} 个")
    classes = result.get("classes") or {}
    if classes:
        click.echo("  目标 " + "，".join(f"{k} {v}" for k, v in classes.items()))
    click.echo(f"  输出目录：{paths.display(Path(result['out'])) if result.get('out') else '—'}")


@data_group.command("check")
@click.argument("dataset")
@click.option("--light", is_flag=True, help="只跑轻检查，不读图片内容。")
def data_check(dataset: str, light: bool) -> None:
    """只做质检，不生成版本。改了配置或数据，先用它看一眼。"""
    result = pipeline.check(dataset, light=light)
    report = result["report"]
    if report.issues:
        rows = [
            [
                issue.severity,
                issue.check,
                issue.sample or "—",
                issue.message,
                ("会执行" if issue.executed else "—"),
            ]
            for issue in report.issues
        ]
        for line in format_table(["级别", "检查项", "样本", "说明", "处理"], rows):
            click.echo(line)
    for line in result["lines"]:
        click.echo(line)
    click.echo(f"报告：{(paths.runs_dir() / result['ref'] / 'report.json').relative_to(paths.get_workspace()).as_posix()}")


@data_group.command("prepare")
@click.argument("dataset")
def data_prepare(dataset: str) -> None:
    """生成一个可以拿去训练的版本。所有选择都写在配置里。"""
    result = pipeline.prepare(dataset)
    for line in result["lines"]:
        click.echo(line)


@data_group.command("list")
@click.argument("dataset")
def data_list(dataset: str) -> None:
    """列出全部版本，新的在前。"""
    rows = versions.list_versions(dataset)
    if not rows:
        click.echo(f"数据集 {dataset} 还没有版本：先执行 odp data prepare {dataset}")
        return
    table = [
        [v.version, v.created_at[:19].replace("T", " "), v.split().method, v.counts.get("train", 0), v.counts.get("val", 0), v.counts.get("test", 0), (v.info.get("run") or "—")]
        for v in rows
    ]
    for line in format_table(["版本", "生成时间", "划分", "train", "val", "test", "生成它的运行"], table, right=(3, 4, 5)):
        click.echo(line)


@data_group.command("verify")
@click.argument("dataset")
@click.argument("version", required=False)
@click.option("--deep", is_flag=True, help="逐个文件重算，连原始数据一起查。")
def data_verify(dataset: str, version: str | None, deep: bool) -> None:
    """核对一个版本后来有没有被动过。没问题退出码是 0，有改动是 1。"""
    found = versions.find_version(dataset, version)
    problems = versions.verify(found, deep=deep)
    if problems:
        for item in problems:
            click.echo(f"  - {item}")
        raise OdpError(
            f"版本 {found.label} 有问题：共 {len(problems)} 处",
            hint="这个版本不要再用，重新执行 odp data prepare",
        )
    click.echo(f"核对数据集 {dataset} 的版本 {found.version}{'（逐个文件）' if deep else ''}：没有发现问题")


@data_group.command("report")
@click.argument("dataset")
@click.argument("version", required=False)
def data_report(dataset: str, version: str | None) -> None:
    """把版本的分析与质检写成一份能打开的网页。"""
    from odplatform.cli.data_report import build

    click.echo(f"报告：{build(dataset, version)}")
