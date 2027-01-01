"""演示训练器：几秒产出和真实训练一样结构的产物，不用显卡、不用框架。

它写出来的 metrics.csv、framework/weights/best.pt、framework/args.json 和真实训练一模一样，
所以评估、推理、两个应用都能照常跑通整条链路。

**这些指标是编出来的：不是任何一次真实实验的结果，不能写进论文、不能当实验结论，
也不能用它比较不同配方的好坏。**真实训练请用训练器 ``ultralytics``。
"""

from __future__ import annotations

import random
from typing import Any

from odplatform.common import fileio, fingerprint, logs, paths
from odplatform.common.errors import OdpError
from odplatform.train import metrics
from odplatform.train.registry import TRAINERS, TrainContext

#: 虚构曲线的起点，只是为了让四张曲线看起来像在收敛。
START = {"precision": 0.55, "recall": 0.48, "mAP50": 0.22, "mAP50-95": 0.16}

#: 虚构曲线能到的高度。
SPAN = {"precision": 0.35, "recall": 0.34, "mAP50": 0.62, "mAP50-95": 0.56}

#: 每轮抖动的幅度，由种子决定方向，所以两次跑出来的数一样。
JITTER = 0.01


@TRAINERS.register("demo", description="演示训练器：几秒产出同样结构的产物，不用显卡")
class DemoTrainer:
    """演示训练器。三个方法的语义见 ``odplatform.train.registry`` 的模块说明。"""

    @staticmethod
    def defaults() -> dict:
        """演示训练只要几秒，轮数给小一点。"""
        return {"epochs": 20, "batch": 8, "imgsz": 640}

    @staticmethod
    def preflight(ctx: TrainContext) -> list[str]:
        """查数据版本、data.yaml、类别表、train 份有没有图。"""
        problems: list[str] = []
        if not ctx.version.dir.is_dir():
            problems.append(
                f"数据版本 {ctx.version.label} 的目录不在了"
                f"（重新执行 odp data prepare {ctx.version.dataset}）"
            )
        if not ctx.data_yaml.is_file():
            problems.append(
                f"缺少 {paths.display(ctx.data_yaml)}"
                f"（重新执行 odp data prepare {ctx.version.dataset}）"
            )
        if not ctx.classes:
            problems.append("类别表是空的（在 configs/datasets 里补上 classes，顺序就是类别编号）")
        if not (ctx.images or ctx.version.counts).get("train"):
            problems.append(f"数据版本 {ctx.version.label} 的 train 一张图都没有（检查划分比例）")
        return problems

    @staticmethod
    def train(ctx: TrainContext) -> dict:
        """生成一条“看起来在变好”的确定性曲线，写出和真实训练同构的产物。"""
        if ctx.run is None or ctx.out is None:
            raise OdpError(
                "演示训练器没有运行目录",
                hint="这是平台内部调用顺序的问题，把 run.log 的最后几行留下",
            )
        framework = dict(ctx.framework)
        epochs = max(1, int(framework.get("epochs") or 20))
        lr0 = float(framework.get("lr0") or 0.01)
        seed = _seed(ctx)
        rng = random.Random(seed)

        rows: list[dict] = []
        for epoch in range(1, epochs + 1):
            ease = 1 - (1 - epoch / epochs) ** 2  # 先快后慢，像真的收敛
            row: dict[str, Any] = {
                "epoch": epoch,
                "time": round(epoch * 0.12, 3),
                "box_loss": round(1.55 * (1 - ease) + 0.42 + _wobble(rng), 4),
                "cls_loss": round(2.30 * (1 - ease) + 0.55 + _wobble(rng), 4),
                "dfl_loss": round(1.85 * (1 - ease) + 0.78 + _wobble(rng), 4),
                "lr": round(max(0.0001, lr0 * (1 - epoch / (epochs + 1))), 6),
            }
            for key in ("precision", "recall", "mAP50", "mAP50-95"):
                value = START[key] + SPAN[key] * ease + _wobble(rng)
                row[key] = round(min(0.99, max(0.0, value)), 4)
            row["mAP50"] = max(row["mAP50"], row["mAP50-95"])  # 50 的门槛更松，不该更低
            rows.append(row)

        table = ctx.run.dir / metrics.METRICS
        metrics.start(table)
        for row in rows:
            metrics.append(table, row)
        picked = metrics.best(rows) or rows[-1]

        weights = fileio.ensure_dir(ctx.out / "weights") / "best.pt"
        fileio.atomic_write_text(weights, _placeholder(ctx, picked))
        fileio.write_json(
            ctx.out / "args.json",
            {
                "trainer": "demo",
                "note": "指标由演示训练器编造，只用于走通流程，不能当实验结论",
                "framework": framework,
                "imgsz": int(ctx.recipe.imgsz),
                "classes": list(ctx.classes),
                "images": dict(ctx.images),
                "seed": seed,
                "data": ctx.data_yaml.as_posix(),
                "metrics_file": table.as_posix(),
                "best_epoch": int(picked.get("epoch") or 0),
            },
        )
        logs.info(
            "演示训练器跑完 %d 轮：mAP50-95=%.4f（编的指标，只用于走通流程）",
            epochs,
            float(picked.get("mAP50-95") or 0.0),
        )
        return {
            "weights": weights,
            "metrics": {
                "epoch": int(picked.get("epoch") or 0),
                "precision": float(picked.get("precision") or 0.0),
                "recall": float(picked.get("recall") or 0.0),
                "mAP50": float(picked.get("mAP50") or 0.0),
                "mAP50-95": float(picked.get("mAP50-95") or 0.0),
                "box_loss": float(picked.get("box_loss") or 0.0),
                "cls_loss": float(picked.get("cls_loss") or 0.0),
                "dfl_loss": float(picked.get("dfl_loss") or 0.0),
            },
            "framework": framework,
            "epochs": epochs,
            "metrics_file": table,
        }


def _seed(ctx: TrainContext) -> int:
    """种子：数据版本编号 + 生效参数，同一次训练跑两遍结果完全一样。"""
    digest = fingerprint.of_data(
        {
            "version": ctx.version.version,
            "framework": dict(ctx.framework),
            "classes": list(ctx.classes),
            "imgsz": int(ctx.recipe.imgsz),
        }
    )
    return int(fingerprint.short(digest, 16), 16)


def _wobble(rng: random.Random) -> float:
    """±JITTER 的随机扰动，不是随机数表，所以复现得出来。"""
    return rng.uniform(-JITTER, JITTER)


def _placeholder(ctx: TrainContext, picked: dict) -> str:
    """占位权重的正文：一眼能看出这是演示产物，也满足“至少 64 字节”。"""
    return (
        "# 这是演示训练器写下的占位权重，不是训练出来的模型。\n"
        "# 它不能推理、不能评估，指标也不能写进论文。\n"
        f"# 数据集版本：{ctx.version.label}\n"
        f"# 类别：{'、'.join(ctx.classes)}\n"
        f"# 记录在案的最好一轮：epoch={picked.get('epoch')} "
        f"mAP50-95={picked.get('mAP50-95')}\n"
        "# 想要真的模型：把配方里的 trainer 改成 ultralytics，再 odp train run 一次。\n"
    )
