"""odp：平台的命令行入口。

十条子指令对应讲义的十个阶段。退出码：0 成功、1 出错、2 写法不对、130 按了 Ctrl+C。
出错只打印两行——“错误”说发生了什么，“提示”说怎么改。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import click

from odplatform import __version__
from odplatform.common import logs, paths, runs
from odplatform.common.errors import EXIT_INTERRUPTED, EXIT_USAGE, OdpError
from odplatform.cli.table import format_bytes, format_seconds, format_table
from odplatform.cli import data_cmd, eval_cmd, infer_cmd, model_cmd, train_cmd, weld_cmd

STATUS_TEXT = {"running": "运行中", "succeeded": "成功", "failed": "失败", "interrupted": "中断"}


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="odp")
@click.option("-v", "--verbose", is_flag=True, help="显示详细过程。")
@click.option("-q", "--quiet", is_flag=True, help="只显示警告和错误。")
def cli(verbose: bool, quiet: bool) -> None:
    """焊缝缺陷检测平台：从一批图片到一套能交付的检测系统。"""
    verbose = verbose or bool(os.environ.get("ODP_VERBOSE"))
    logs.setup(verbose=verbose, quiet=quiet)
    root = paths.workspace_root(required=False)
    if root is not None and verbose:
        click.echo(f"工作区：{root}")


# ---------------------------------------------------------------- init

@cli.command("init")
@click.argument("directory", required=False, type=click.Path(path_type=Path))
def init_cmd(directory: Path | None) -> None:
    """建好或补齐一个工作区。已经有的东西一个字都不改。"""
    target = directory or Path(os.environ.get("ODP_HOME") or Path.cwd())
    created = paths.ensure_workspace(target)
    if created:
        click.echo(f"工作区：{target}")
        for path in created:
            click.echo(f"  新建 {paths.display(path)}")
    else:
        click.echo(f"工作区已完整：{target}")
    found = paths.workspace_root(required=False)
    if found is None or found.resolve() != target.resolve():
        click.echo(f"提示：平台不会自动找到这个工作区，请设置环境变量 ODP_HOME={target}")


# ---------------------------------------------------------------- runs

@cli.group("runs")
def runs_group() -> None:
    """查询运行记录：只读，不改文件。"""


@runs_group.command("list")
@click.option("--dataset", help="只看这个数据集。")
@click.option("--stage", help="只看这个阶段：data、train、eval、infer、bench、weld。")
@click.option("--status", help="只看这个状态：succeeded、failed、running、interrupted。")
@click.option("--json", "as_json", is_flag=True, help="输出 JSON，给脚本用。")
def runs_list(dataset: str | None, stage: str | None, status: str | None, as_json: bool) -> None:
    """列出每一次运行，新的在前。"""
    rows = runs.list_runs(dataset=dataset, stage=stage, status=status)
    if as_json:
        click.echo(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if not rows:
        click.echo("还没有运行记录。")
        return
    table = [
        [row.get("ref"), STATUS_TEXT.get(row.get("status"), row.get("status")), row.get("started_at"), format_seconds(row.get("duration_s") or 0)]
        for row in rows
    ]
    for line in format_table(["运行引用", "状态", "开始时间", "耗时"], table):
        click.echo(line)


@runs_group.command("show")
@click.argument("ref")
@click.option("--json", "as_json", is_flag=True, help="输出完整的 run.json。")
@click.option("--lineage", is_flag=True, help="往上追到数据版本和原始数据。")
def runs_show(ref: str, as_json: bool, lineage: bool) -> None:
    """看一次运行的详情。编号只写前几位也行。"""
    record = runs.find_run(ref)
    if as_json:
        click.echo(json.dumps(record, ensure_ascii=False, indent=2))
        return
    for line in show_lines(record):
        click.echo(line)
    if lineage:
        click.echo("")
        for line in runs.render_lineage(runs.lineage(record)):
            click.echo(line)


def show_lines(record: dict) -> list[str]:
    """一次运行的摘要。"""
    lines = [
        f"   {record.get('ref')}",
        f"命令    {record.get('command')}",
        f"状态    {STATUS_TEXT.get(record.get('status'), record.get('status'))}",
        f"开始    {record.get('started_at')}",
        f"耗时    {format_seconds(float(record.get('duration_s') or 0))}",
        f"代码    {(record.get('code') or {}).get('commit') or '—'}"
        f"{'，有未提交的改动' if (record.get('code') or {}).get('dirty') else ''}",
        f"环境    Python {(record.get('environment') or {}).get('python')}，{(record.get('environment') or {}).get('platform')}",
        f"目录    {paths.display(Path(record.get('_dir') or ''))}",
    ]
    if record.get("inputs"):
        lines.append(f"输入    {json.dumps(record['inputs'], ensure_ascii=False)}")
    if record.get("summary"):
        summary = {k: v for k, v in record["summary"].items() if k != "perf"}
        lines.append(f"摘要    {json.dumps(summary, ensure_ascii=False)}")
    perf = (record.get("summary") or {}).get("perf") or []
    if perf:
        lines.append("耗时明细（从多到少）")
        rows = [[row["name"], row["count"], format_seconds(row["total_s"]), format_seconds(row["mean_s"])] for row in perf]
        lines.extend(format_table(["名称", "次数", "一共", "平均"], rows, right=(1, 2, 3), indent="  "))
    error = record.get("error")
    if error:
        lines.append(f"错误    {error.get('message')}")
        if error.get("hint"):
            lines.append(f"提示    {error.get('hint')}")
    return lines


@runs_group.command("latest")
@click.argument("dataset")
@click.option("--stage", required=True, help="哪个阶段，例如 train。")
def runs_latest(dataset: str, stage: str) -> None:
    """给出某个阶段最近一次成功的运行，只输出一行引用。"""
    record = runs.latest_run(dataset, stage)
    click.echo(record["ref"])


# ---------------------------------------------------------------- registry

@cli.group("registry")
def registry_group() -> None:
    """看平台里有哪些可以换的东西。"""


def _registry_tables() -> dict:
    """把全部注册表导入一遍。"""
    from odplatform.data.convert import registry as readers
    from odplatform.data.split import registry as splitters
    from odplatform.data.validate import registry as checks
    from odplatform.infer import frames, output
    from odplatform.models import exporters, predictors
    from odplatform.train import registry as trainers
    from odplatform.weld import registry as weld

    readers.load()
    splitters.load()
    checks.load()
    trainers.load()
    weld.load()
    for module in (predictors, exporters, frames, output):
        load = getattr(module, "load", None)
        if callable(load):
            load()
    from odplatform.common.registry import ALL

    return ALL


@registry_group.command("list")
@click.argument("table", required=False)
def registry_list(table: str | None) -> None:
    """看有哪几张表，或者某张表里有哪些项。"""
    tables = _registry_tables()
    if not table:
        for line in format_table(
            ["表", "项数", "登记的是"],
            [[name, len(reg), reg.what] for name, reg in sorted(tables.items())],
            right=(1,),
        ):
            click.echo(line)
        return
    if table not in tables:
        raise OdpError(f"没有名为 {table} 的表", hint=f"可选的有：{'、'.join(sorted(tables))}")
    reg = tables[table]
    rows = []
    for entry in reg:
        params = ", ".join(entry.params) or "—"
        rows.append([entry.name, entry.description, params])
    for line in format_table(["名字", "说明", "参数"], rows):
        click.echo(line)


@registry_group.command("check")
@click.argument("dataset")
def registry_check(dataset: str) -> None:
    """核对配置里的名字和参数对不对，一次列全。"""
    from odplatform.data.core.config import DatasetConfig
    from odplatform.data.validate import registry as checks

    problems: list[str] = []
    config = DatasetConfig.load_by_name(dataset)
    tables = _registry_tables()
    for name, spec in (config.checks or {}).items():
        if name not in tables["checks"]:
            close = tables["checks"].suggest(name)
            problems.append(f"  - 没有名为“{name}”的检查项" + (f"（是不是想写 {close}？）" if close else ""))
            continue
        params = dict((spec or {}).get("params") or {})
        try:
            tables["checks"].check_params(name, params)
        except OdpError as exc:
            problems.append(f"  - {exc.message}")
    for step, (kind, values) in enumerate(config.preprocess(), start=1):
        try:
            tables["transforms"].check_params(kind, values)
        except OdpError as exc:
            problems.append(f"  - weld.preprocess 第 {step} 步：{exc.message}")
    strategy, params = config.roi()
    try:
        tables["roi"].check_params(strategy, params)
    except OdpError as exc:
        problems.append(f"  - weld.roi：{exc.message}")
    method = str(config.split.get("method") or "hash")
    if method in tables["splitters"]:
        try:
            tables["splitters"].check_params(
                method, {"ratios": config.split.get("ratios") or [0.7, 0.15, 0.15], "seed": config.split.get("seed", 0), **dict(config.split.get("params") or {})}
            )
        except OdpError as exc:
            problems.append(f"  - split：{exc.message}")
    enabled = set((config.checks or {}).keys())
    for entry in tables["checks"]:
        if entry.name not in enabled:
            logs.debug("检查项 %s 没有写在配置里，按默认参数启用", entry.name)
    if problems:
        for line in problems:
            click.echo(line)
        click.echo(f"错误：configs/datasets/{dataset}.yaml 与代码对不上，共 {len(problems)} 处")
        click.echo("提示：按上面每一条的提示修改配置")
        sys.exit(EXIT_USAGE)
    click.echo(f"configs/datasets/{dataset}.yaml 与代码一致")


@registry_group.command("scaffold")
@click.argument("table")
def registry_scaffold(table: str) -> None:
    """生成一段能直接贴进配置的写法，参数和默认值取自代码。"""
    tables = _registry_tables()
    if table not in tables:
        raise OdpError(f"没有名为 {table} 的表", hint=f"可选的有：{'、'.join(sorted(tables))}")
    reg = tables[table]
    click.echo(f"# 由 odp registry scaffold {table} 生成：参数和默认值取自代码里的函数签名")
    click.echo(f"{table}:")
    for entry in reg:
        click.echo(reg.scaffold(entry.name))


# ---------------------------------------------------------------- reset / trash

@cli.command("reset")
@click.option("--dataset", help="只清理这个数据集的处理结果和运行记录。")
@click.option("--all", "all_", is_flag=True, help="清理全部生成区，回到刚初始化的样子。")
@click.option("--yes", is_flag=True, help="确认执行。不写就是演练。")
def reset_cmd(dataset: str | None, all_: bool, yes: bool) -> None:
    """清理生成物。先不加 --yes 看清单，确认了再加。"""
    from odplatform.reset import service

    result = service.run(dataset=dataset, all=all_, yes=yes)
    plan_ = result["plan"]
    for line in plan_.lines():
        click.echo(line)
    if result.get("dry_run") and plan_.empty:
        return
    if result.get("dry_run"):
        return
    record = result["record"]
    click.echo(f"已移入回收区：{record['id']}（{record['files']} 个文件，{format_bytes(record['size'])}）")
    click.echo(f"恢复：odp trash restore {record['id']}")


@cli.group("trash")
def trash_group() -> None:
    """回收区：放回原处，或者永久删除。"""


@trash_group.command("list")
def trash_list() -> None:
    """看回收区里有哪几批。"""
    from odplatform.reset import service

    rows = service.list_trash()
    if not rows:
        click.echo("回收区是空的。")
        return
    table = [
        [row.get("id"), row.get("created_at"), row.get("range"), len(row.get("items") or []), row.get("files"), format_bytes(int(row.get("size") or 0)), row.get("status")]
        for row in rows
    ]
    for line in format_table(["编号", "时间", "范围", "项数", "文件数", "大小", "状态"], table, right=(3, 4, 5)):
        click.echo(line)


@trash_group.command("restore")
@click.argument("batch")
def trash_restore(batch: str) -> None:
    """把一批放回原处。编号可以只写前几位。"""
    from odplatform.reset import service

    result = service.restore(batch)
    for item in result["restored"]:
        click.echo(f"放回 {item}")
    for item in result["skipped"]:
        click.echo(f"跳过 {item}（原位置已经有东西了）")
    click.echo(f"已从回收区恢复 {result['id']}：{len(result['restored'])} 项")


@trash_group.command("empty")
@click.option("--older-than", "days", default=30, show_default=True, help="只删这么多天以前的。")
@click.option("--yes", is_flag=True, help="确认执行，删完不能恢复。")
def trash_empty(days: int, yes: bool) -> None:
    """永久删除较早的批次。整个平台只有这一条指令会真正删除内容。"""
    from odplatform.reset import service

    result = service.empty(days=days, yes=yes)
    if not result["batches"]:
        click.echo("没有符合条件的批次。")
        return
    if result["dry_run"]:
        click.echo(f"dry-run（演练模式，没有删除任何文件）：以下 {len(result['batches'])} 批将被永久删除")
        for row in result["batches"]:
            click.echo(f"  {row.get('id')}  {row.get('created_at')}  {row.get('range')}  {row.get('files')} 个文件")
        click.echo(f"共 {format_bytes(result['size'])}。确认无误后加 --yes 执行；永久删除之后不能恢复。")
        return
    click.echo(f"已永久删除 {result['deleted']} 批，释放 {format_bytes(result['size'])}")


# ---------------------------------------------------------------- 子指令集合

cli.add_command(data_cmd.data_group)
cli.add_command(train_cmd.train_group)
cli.add_command(model_cmd.model_group)
cli.add_command(eval_cmd.eval_group)
cli.add_command(infer_cmd.infer_group)
cli.add_command(weld_cmd.weld_group)


def main() -> None:
    """命令行入口：把平台错误变成两行输出和统一退出码。"""
    try:
        cli.main(standalone_mode=False, obj={})
    except OdpError as exc:
        click.echo(f"错误：{exc.message}", err=True)
        if exc.hint:
            click.echo(f"提示：{exc.hint}", err=True)
        sys.exit(exc.exit_code)
    except click.exceptions.UsageError as exc:
        click.echo(f"错误：{exc.format_message()}", err=True)
        sys.exit(EXIT_USAGE)
    except click.exceptions.Abort:
        click.echo("已中断", err=True)
        sys.exit(EXIT_INTERRUPTED)
    except KeyboardInterrupt:
        click.echo("已中断", err=True)
        sys.exit(EXIT_INTERRUPTED)


if __name__ == "__main__":
    main()
