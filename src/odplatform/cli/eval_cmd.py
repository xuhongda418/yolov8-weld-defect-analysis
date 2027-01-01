"""odp eval：评估、错误分析、对比。"""

from __future__ import annotations

import click

from odplatform.cli.table import format_table
from odplatform.eval import compare as comparer
from odplatform.eval import errors as error_report
from odplatform.eval import service


@click.group("eval")
def eval_group() -> None:
    """评估：在对的数据上评，只和能比的比。"""


@eval_group.command("run")
@click.argument("model")
@click.option("--part", default="test", show_default=True, help="哪一份：test、val、train。")
@click.option("--predictor", default="", help="换后端，例如 onnx。")
@click.option("--data", default="", help="用别的数据，写成 名称@版本。")
@click.option("--allow-other-data", is_flag=True, help="明确允许用不是训练时那一版的数据。")
@click.option("--conf", type=float, default=0.001, show_default=True, help="评估用的置信度下限。")
@click.option("--iou", type=float, default=0.45, show_default=True, help="NMS 的 IoU 下限。")
@click.option("--imgsz", type=int, default=0, help="输入尺寸；改了就不能和以前的结果比。")
@click.option("--batch", type=int, default=8, show_default=True, help="一次预测几张。")
def eval_run(
    model: str,
    part: str,
    predictor: str,
    data: str,
    allow_other_data: bool,
    conf: float,
    iou: float,
    imgsz: int,
    batch: int,
) -> None:
    """评估一个模型。默认用训练时那个数据版本的测试集。"""
    result = service.run(
        model,
        part=part,
        predictor=predictor,
        data=data,
        allow_other_data=allow_other_data,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        batch=batch,
    )
    for line in result["lines"]:
        click.echo(line)


@eval_group.command("errors")
@click.argument("ref")
@click.option("--apply-thresholds", is_flag=True, help="把选出的阈值写进 model.json。只接受验证集上的评估。")
@click.option("--min-recall", type=float, default=0.9, show_default=True, help="召回率至少要到多少。")
@click.option("--conf", type=float, default=0.25, show_default=True, help="只看分数不低于它的框。")
@click.option("--samples", type=int, default=4, show_default=True, help="每种错误画几张。")
def eval_errors(ref: str, apply_thresholds: bool, min_recall: float, conf: float, samples: int) -> None:
    """统计五类错误，画出样例图，并给每个类别选一个推理阈值。"""
    result = error_report.run(
        ref,
        apply_thresholds=apply_thresholds,
        min_recall=min_recall,
        conf=conf,
        samples=samples,
    )
    totals = result["totals"]
    click.echo(
        "        " + "  ".join(f"{label}" for label in ("漏检", "重复框", "类别错", "定位不准", "背景误报"))
    )
    click.echo(
        "全部    "
        + "  ".join(
            str(totals.get(key, 0))
            for key in ("missed", "duplicate", "wrong_class", "bad_location", "background")
        )
    )
    rows = [[cls, *(str(value) for value in counts.values())] for cls, counts in (result.get("per_class") or {}).items()]
    if rows:
        for line in format_table(["类别", "漏检", "重复框", "类别错", "定位不准", "背景误报"], rows, right=(1, 2, 3, 4, 5)):
            click.echo(line)
    pairs = result.get("wrong_pairs") or []
    if pairs:
        click.echo("类别错（真实 → 预测）：" + "，".join(f"{p['truth']} → {p['pred']} {p['count']} 次" for p in pairs[:6]))
    click.echo(f"样例图与统计：{result['samples_dir']}")
    thresholds = result.get("thresholds") or {}
    if thresholds:
        click.echo(f"每类推理阈值（召回率不低于 {min_recall} 时精确率最高）：")
        rows = [
            [cls, f"{data['threshold']:.3f}", f"{data['precision']:.3f}", f"{data['recall']:.3f}", "是" if data.get("meets") else "否（取 F1 最高）"]
            for cls, data in thresholds.items()
        ]
        for line in format_table(["类别", "阈值", "精确率", "召回率", "召回率达标"], rows, right=(1, 2, 3)):
            click.echo(line)
    if apply_thresholds:
        click.echo(f"已写进模型说明：{result.get('applied')}")


@eval_group.command("compare")
@click.option("--dataset", help="只看这个数据集的评估。")
@click.option("--all-groups", is_flag=True, help="把条件不同的也分组列出来。")
def eval_compare(dataset: str | None, all_groups: bool) -> None:
    """把能比的评估放进一张表。条件不同的不会混进来。"""
    result = comparer.compare(dataset, all_groups=all_groups)
    if not result["rows"]:
        click.echo("还没有可比较的评估：先 odp eval run 模型")
        return
    click.echo(f"可比较指纹 {result['key']}")
    rows = [
        [row["model"], row["predictor"], f"{row['mAP50']:.3f}", f"{row['mAP50-95']:.3f}", row["ref"]]
        for row in result["rows"]
    ]
    for line in format_table(["模型", "预测器", "mAP50", "mAP50-95", "评估"], rows, right=(2, 3)):
        click.echo(line)
    if result.get("others") and not all_groups:
        click.echo(f"另有 {result['others']} 次评估因条件不同未列入（加 --all-groups 分组查看）")
    for group in result.get("groups") or []:
        click.echo(f"[{group['key']}] {len(group['rows'])} 次")
