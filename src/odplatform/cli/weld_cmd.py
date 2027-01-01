"""odp weld：展开定位、区段统计、热力图、质量统计、复核回流。"""

from __future__ import annotations

from pathlib import Path

import click

from odplatform.cli.table import format_table
from odplatform.common import paths
from odplatform.weld import review, service


@click.group("weld")
def weld_group() -> None:
    """焊缝：把框变成位置、区段和质量结论。"""


@weld_group.command("analyze")
@click.argument("ref")
@click.option("--batch", default="", help="批次号；不写就用数据集配置里的 source.batch。")
@click.option("--station", default="", help="工位；不写就用数据集配置里的 source.station。")
@click.option("--roi", default="", help="手动指定焊缝区域，写成 x,y,w,h（像素）。")
def weld_analyze(ref: str, batch: str, station: str, roi: str) -> None:
    """分析一次推理的结果：缺陷在第几段、偏左还是偏右。"""
    result = service.analyze(ref, batch=batch, station=station, roi=roi)
    if not result["records"]:
        click.echo("这次推理没有结果可分析。")
        return
    rows = []
    for record in result["records"]:
        counts = record["counts"]
        rows.append(
            [
                record["weld_id"],
                counts.get("total", 0),
                " · ".join(f"{k} {v}" for k, v in counts.items() if k != "total" and v),
                f"{record['area_ratio']:.3%}",
                f"{record['grade'].get('name')}（{record['grade'].get('text')}）",
                "、".join(f"#{hot['index']}" for hot in record.get("hot") or []) or "—",
            ]
        )
    for line in format_table(["焊缝", "缺陷数", "分类", "缺陷面积率", "等级", "高发区段"], rows, right=(1, 3)):
        click.echo(line)
    click.echo(
        f"共 {result['totals']['welds']} 条焊缝、{result['totals']['defects']} 处缺陷；"
        f"运行：{result['run']}"
    )
    click.echo(f"展开图：{paths.display(paths.runs_dir() / result['run'] / 'unfold')}")


@weld_group.command("sections")
@click.option("--dataset", default="weld", show_default=True, help="数据集名。")
@click.option("--by", "by", default="batch", show_default=True, help="按 batch 或 station 分组。")
@click.option("--batch", default="", help="只看这个批次。")
@click.option("--station", default="", help="只看这个工位。")
@click.option("--top", default=3, show_default=True, help="高发区段最多给几段。")
def weld_sections(dataset: str, by: str, batch: str, station: str, top: int) -> None:
    """各区段的缺陷数量与密度，自动找出高发区段。"""
    result = service.sections_report(dataset=dataset, by=by, batch=batch, station=station, top=top)
    rows = [
        [
            section["index"],
            section["count"],
            " · ".join(f"{k} {v}" for k, v in section["classes"].items() if v) or "—",
            f"{section['density']:.2f}",
            f"{section['area_mm2']:.1f}",
        ]
        for section in result["overall"]["sections"]
    ]
    for line in format_table(["区段", "缺陷数", "分类", "密度（处/米）", "面积/毫米²"], rows, right=(1, 3, 4)):
        click.echo(line)
    hot = "、".join(f"第 {item['index']} 段（{item['count']} 处）" for item in result["hot"])
    click.echo(f"高发区段：{hot or '没有明显的高发区段'}")
    click.echo(f"左右分布：左侧 {result['sides'].get('left', 0)}，中部 {result['sides'].get('middle', 0)}，右侧 {result['sides'].get('right', 0)}")
    for name, group in (result.get("groups") or {}).items():
        click.echo(f"  {name}：{group['totals']['count']} 处缺陷，{group['totals']['welds']} 条焊缝")
    click.echo(f"统计：{paths.display(paths.runs_dir() / result['run'] / 'sections.json')}")


@weld_group.command("heatmap")
@click.option("--dataset", default="weld", show_default=True, help="数据集名。")
@click.option("--row", "row_key", default="batch", show_default=True, help="行按 batch、station 或 class 分。")
@click.option("--batch", default="", help="只看这个批次。")
@click.option("--station", default="", help="只看这个工位。")
def weld_heatmap(dataset: str, row_key: str, batch: str, station: str) -> None:
    """生成缺陷区段分布热力图。"""
    result = service.heat_report(dataset=dataset, row_key=row_key, batch=batch, station=station)
    click.echo(f"热力图：{paths.display(paths.runs_dir() / result['run'] / 'heatmap.html')}")
    click.echo(f"  行 {len(result['grid']['rows'])} 个，区段 {len(result['grid']['cols'])} 段，单格最多 {result['grid']['max']} 处")


@weld_group.command("quality")
@click.option("--dataset", default="weld", show_default=True, help="数据集名。")
@click.option("--batch", default="", help="只看这个批次。")
@click.option("--station", default="", help="只看这个工位。")
def weld_quality(dataset: str, batch: str, station: str) -> None:
    """焊缝缺陷率、等级分布与帕累托。"""
    result = service.quality_report(dataset=dataset, batch=batch, station=station)
    click.echo(
        f"焊缝 {result['welds']} 条，含缺陷 {result['defective']} 条，缺陷率 {result['defect_rate']:.1%}，"
        f"缺陷 {result['defects']} 处，缺陷面积率 {result['areas']['ratio']:.3%}"
    )
    rows = [[row["name"], row.get("text", ""), row["welds"], f"{row['share']:.1%}"] for row in result["grades"]]
    for line in format_table(["等级", "说明", "焊缝数", "占比"], rows, right=(2, 3)):
        click.echo(line)
    click.echo("缺陷类型帕累托：")
    rows = [
        [row["name"], row["count"], f"{row['share']:.1%}", f"{row['cumulative']:.1%}", f"{row['area_mm2']:.1f}"]
        for row in result["pareto"]
    ]
    for line in format_table(["类别", "数量", "占比", "累计", "面积/毫米²"], rows, right=(1, 2, 3, 4)):
        click.echo(line)
    click.echo(f"帕累托图：{paths.display(paths.runs_dir() / result['run'] / 'pareto.svg')}")


@weld_group.command("report")
@click.option("--dataset", default="weld", show_default=True, help="数据集名。")
@click.option("--by", "by", default="batch", show_default=True, help="热力图按 batch 或 station 分。")
def weld_report(dataset: str, by: str) -> None:
    """生成一份完整的焊缝质量报告，浏览器打开，可打印成 PDF。"""
    result = service.report(dataset=dataset, by=by)
    hot_text = "、".join(f"第 {item['index']} 段" for item in result["hot"]) or "无"
    click.echo(f"报告：{paths.display(paths.runs_dir() / result['run'] / 'report.html')}")
    click.echo(
        f"  焊缝 {result['quality']['welds']} 条，缺陷率 {result['quality']['defect_rate']:.1%}，"
        f"高发区段：{hot_text}"
    )


@weld_group.command("review")
@click.option("--collect", is_flag=True, help="把置信度低的检测放进复核队列。")
@click.option("--run", "run_ref", default="", help="从哪次推理运行里收；不写用最近一次。")
@click.option("--threshold", type=float, default=0.4, show_default=True, help="置信度低于它的进队列。")
@click.option("--limit", type=int, default=0, help="最多收几条。")
@click.option("--list", "show_list", is_flag=True, help="列出队列。")
@click.option("--fix", "fix_id", default="", help="修正哪一条（队列编号）。")
@click.option("--cls", default="", help="改成的类别。")
@click.option("--box", default="", help="改成的框，写成 x1,y1,x2,y2。")
@click.option("--drop", is_flag=True, help="标为误报（负样本回流）。")
@click.option("--note", default="", help="复核备注；只写备注表示确认无误。")
@click.option("--backflow", is_flag=True, help="把处理过的样本写成 data/raw/<数据集>-review/。")
def weld_review(
    collect: bool,
    run_ref: str,
    threshold: float,
    limit: int,
    show_list: bool,
    fix_id: str,
    cls: str,
    box: str,
    drop: bool,
    note: str,
    backflow: bool,
) -> None:
    """人工复核低置信度样本，改完回流给下一次训练。"""
    if collect:
        found = review.collect(run_ref=run_ref, threshold=threshold, limit=limit)
        click.echo(f"收进复核队列 {len(found)} 条（阈值 {threshold}）")
    if fix_id:
        values = [float(v) for v in box.replace("，", ",").split(",")] if box else []
        item = review.correct(fix_id, cls=cls, box=values or None, drop=drop, note=note)
        click.echo(f"{item.id} → {review.STATUS_TEXT.get(item.status, item.status)}")
    if backflow:
        summary = review.backflow()
        click.echo(
            f"已回流 {summary['images']} 张到 {paths.display(Path(summary['dir']))}"
            f"（修正 {summary['fixed']}，误报 {summary['dropped']}，缺图 {summary['missing']}）"
        )
    if show_list or collect or fix_id:
        items = review.load_queue()
        stats = review.stats(items)
        click.echo(
            "队列："
            + "，".join(f"{review.STATUS_TEXT[k]} {v}" for k, v in stats.items())
            + f"，共 {len(items)} 条"
        )
        if items:
            rows = review.as_rows(items[-20:])
            for line in format_table(["编号", "状态", "类别", "置信度", "原因", "处理时间"], rows):
                click.echo(line)
        if not backflow:
            click.echo("回流：odp weld review --backflow")


__all__ = ["weld_group"]
