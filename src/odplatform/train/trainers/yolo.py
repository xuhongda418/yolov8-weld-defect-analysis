"""Ultralytics YOLOv8 训练器：真的训练。

几处容易踩的地方在这里一次处理好：

- 数据从数据版本目录里的 ``data.yaml`` 读，划分不重算，两次训练的成绩才能放在一起比；
- 预训练权重只从 ``models/pretrained/`` 取，不联网自动下载，缺了就是一条预检问题；
- Windows 上多进程 DataLoader 容易卡死，``workers`` 的默认值按平台给；
- 框架写的 ``results.csv`` 列名和我们的 ``metrics.csv`` 不一样，这里做映射，两边格式统一。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from odplatform.common import fileio, logs, paths
from odplatform.common.errors import ConfigError, OdpError, RegistryError
from odplatform.train import metrics
from odplatform.train.recipe import Recipe
from odplatform.train.registry import TRAINERS, TrainContext

#: 我们的列名 → results.csv 里可能的列名（小写），按顺序找第一个有的。
CANDIDATES: dict[str, tuple[str, ...]] = {
    "epoch": ("epoch",),
    "time": ("time",),
    "box_loss": ("train/box_loss", "box_loss"),
    "cls_loss": ("train/cls_loss", "cls_loss"),
    "dfl_loss": ("train/dfl_loss", "dfl_loss"),
    "precision": ("metrics/precision(b)", "precision"),
    "recall": ("metrics/recall(b)", "recall"),
    "mAP50": ("metrics/map50(b)", "map50"),
    "mAP50-95": ("metrics/map50-95(b)", "map50-95"),
    "lr": ("lr/pg0", "lr"),
}

#: 由本训练器自己决定的参数，配方里写同名项也不生效。
RESERVED = ("data", "project", "name", "exist_ok")


@TRAINERS.register("ultralytics", description="Ultralytics YOLOv8：真实训练", requires="ultralytics")
class YoloTrainer:
    """Ultralytics YOLOv8 训练器。三个方法的语义见 ``odplatform.train.registry`` 的模块说明。"""

    @staticmethod
    def defaults() -> dict:
        """框架参数的默认值。Windows 上 workers 默认 0，先保证不卡死。"""
        return {
            "epochs": 100,
            "batch": 16,
            "imgsz": 640,
            "patience": 30,
            "workers": 0 if sys.platform.startswith("win") else 4,
            "device": "",
        }

    @staticmethod
    def preflight(ctx: TrainContext) -> list[str]:
        """查 ultralytics、预训练权重、数据版本的份数与类别。"""
        problems: list[str] = []
        if importlib.util.find_spec("ultralytics") is None:
            problems.append("没有安装 ultralytics，这次没法真实训练（uv sync --extra train）")
        if not ctx.classes:
            problems.append("类别表是空的（在 configs/datasets 里补上 classes，顺序就是类别编号）")
        if not ctx.data_yaml.is_file():
            problems.append(
                f"缺少 {paths.display(ctx.data_yaml)}"
                f"（重新执行 odp data prepare {ctx.version.dataset}）"
            )
        counts = ctx.images or ctx.version.counts
        if not counts.get("train"):
            problems.append(f"数据版本 {ctx.version.label} 的 train 一张图都没有（检查划分比例）")
        if not counts.get("val"):
            problems.append("val 一张图都没有，训练过程没法验证（调 split.ratios，或者换划分方法）")
        weight = pretrained_of(ctx.recipe)
        if weight is None:
            problems.append(
                "配方没写 pretrained：把权重文件名写进配方，例如 pretrained: yolov8n.pt"
                "（文件放在 models/pretrained/ 下）"
            )
        elif not weight.is_file():
            problems.append(
                f"找不到预训练权重 {paths.display(weight)}"
                f"（把 {weight.name} 放进 models/pretrained/，或从 ultralytics 的 release 下载后放进去）"
            )
        return problems

    @staticmethod
    def train(ctx: TrainContext) -> dict:
        """调 ultralytics 训练，再把它的产物理成我们的样子。"""
        if ctx.run is None or ctx.out is None:
            raise OdpError(
                "训练器没有运行目录",
                hint="这是平台内部调用顺序的问题，把 run.log 的最后几行留下",
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RegistryError(
                "没有安装 ultralytics，不能真实训练",
                hint="uv sync --extra train",
            ) from exc

        weight = pretrained_of(ctx.recipe)
        if weight is None or not weight.is_file():
            raise ConfigError(
                f"预训练权重不可用：{ctx.recipe.pretrained or '（没写）'}",
                hint="把权重放进 models/pretrained/，并在配方里写 pretrained: 文件名",
            )

        args = framework_args(ctx)
        logs.info("开始 Ultralytics 训练：%s → %s", paths.display(weight), paths.display(ctx.out))
        try:
            model = YOLO(str(weight))
            model.train(
                data=str(ctx.data_yaml),
                project=str(ctx.out),
                name="run",
                exist_ok=True,
                **args,
            )
        except OdpError:
            raise
        except Exception as exc:  # noqa: BLE001 - 框架抛什么都要变成一条能照做的错误
            raise OdpError(
                f"Ultralytics 训练失败：{exc}",
                hint="先看 run.log 的最后几十行；显存不够就调小 batch 或 imgsz，卡住就调小 workers",
            ) from exc

        produced = ctx.out / "run"
        best = produced / "weights" / "best.pt"
        if not best.is_file():
            raise OdpError(
                "训练结束了但没有产出 best.pt",
                hint=f"这次很可能一轮都没跑完；看 {paths.display(produced)} 里的日志",
            )
        target = ctx.out / "weights" / "best.pt"
        fileio.copy_atomic(best, target)

        table = ctx.run.dir / metrics.METRICS
        rows = convert_results(produced / "results.csv", table)
        picked = metrics.best(rows) or (rows[-1] if rows else {})
        fileio.write_json(
            ctx.out / "args.json",
            {
                "trainer": "ultralytics",
                "framework": args,
                "imgsz": int(ctx.recipe.imgsz),
                "classes": list(ctx.classes),
                "images": dict(ctx.images),
                "data": ctx.data_yaml.as_posix(),
                "pretrained": weight.as_posix(),
                "produced": paths.display(produced),
                "metrics_file": table.as_posix(),
                "best_epoch": int(picked.get("epoch") or 0),
            },
        )
        logs.info(
            "Ultralytics 训练完成 %d 轮：mAP50-95=%s，权重 %s",
            len(rows),
            picked.get("mAP50-95"),
            paths.display(target),
        )
        return {
            "weights": target,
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
            "framework": args,
            "epochs": len(rows),
            "metrics_file": table,
        }


def pretrained_of(recipe: Recipe) -> Path | None:
    """配方里的预训练权重落在哪儿；没写就是 None。

    绝对路径原样用，相对路径按 ``models/pretrained/`` 拼——权重必须能在本机找到，不联网下载。
    """
    name = str(recipe.pretrained or "").strip()
    if not name:
        return None
    path = Path(name)
    return path if path.is_absolute() else paths.area_dir("pretrained") / path


def framework_args(ctx: TrainContext) -> dict:
    """真正交给 ultralytics 的参数：配方的 framework 去掉空值和保留项，imgsz 用配方的。"""
    args = {
        key: value
        for key, value in ctx.framework.items()
        if key not in RESERVED and value not in ("", None)
    }
    args["imgsz"] = int(ctx.recipe.imgsz)
    return args


def convert_results(source: Path, target: Path) -> list[dict]:
    """把 ultralytics 的 results.csv 转成我们的 metrics.csv，返回逐轮的行。"""
    if not source.is_file():
        logs.warning("训练框架没有留下 results.csv：%s", paths.display(source))
        metrics.start(target)
        return []
    raw = fileio.read_csv(source)
    rows: list[dict] = []
    for line in raw:
        found = {(key or "").strip().lower(): value for key, value in line.items() if key}
        row: dict = {}
        for key, guesses in CANDIDATES.items():
            text = next((found[guess] for guess in guesses if guess in found), "")
            value = _number(text, integer=key == "epoch")
            if value is not None:
                row[key] = value
        if row:
            rows.append(row)
    metrics.start(target)
    for row in rows:
        metrics.append(target, row)
    return rows


def _number(text: str | None, *, integer: bool = False) -> float | int | None:
    """一列的取值：空格、NaN 一律当成没有。"""
    raw = str(text or "").strip()
    if not raw or raw.lower() == "nan":
        return None
    try:
        return int(float(raw)) if integer else float(raw)
    except ValueError:
        return None
