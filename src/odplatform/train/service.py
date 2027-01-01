"""训练服务：预检、训练、重跑。

顺序是定死的：先读配方、盖好命令行覆盖、锁住数据版本，再预检，全过了才开运行、才训练。
预检不过就抛错，**不留运行记录**——运行目录里出现的每一次训练，都是真的开跑过的。

``model.json`` 是训练成功的最后一步才写：所以“运行目录里有 model.json”就等于“这次训练成了”，
模型目录、评估、推理都靠这一条判断，不用再看 run.json 的 status。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from odplatform.common import fileio, fingerprint, logs, naming, paths, perf, runs
from odplatform.common.errors import (
    ConfigError,
    NotFoundError,
    OdpError,
    RegistryError,
    UsageError,
)
from odplatform.common.run import Run, start_run
from odplatform.data.core import version as version_mod
from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.version import DatasetVersion
from odplatform.models.card import CARD, ModelCard
from odplatform.train import metrics, tracking
from odplatform.train import overrides as overrides_mod
from odplatform.train import recipe as recipe_mod
from odplatform.train import registry as train_registry
from odplatform.train.recipe import Recipe
from odplatform.train.registry import TrainContext


@dataclass
class Preflight:
    """一次预检的全部结果。

    Attributes:
        problems: 问题清单，每条都带怎么做，空列表表示可以开训。
        recipe: 生效的配方（已经盖好命令行覆盖）。
        version: 锁定下来的数据版本；查不到时是 None。
        config: 数据集配置；读不出来时是 None。
        data_yaml: 这个版本的 data.yaml；不存在时是 None。
        framework: 真正交给框架的参数：训练器默认值 + 配方里的 framework。
        records: 命令行覆盖的改动记录，``[{"key", "from", "to"}]``。
    """

    problems: list[str]
    recipe: Recipe
    version: DatasetVersion | None
    config: DatasetConfig | None
    data_yaml: Path | None
    framework: dict
    records: list[dict]

    @property
    def ok(self) -> bool:
        """预检过没过。"""
        return not self.problems

    @property
    def classes(self) -> list[str]:
        """类别表：优先用数据集配置里的，顺序就是类别编号。"""
        if self.config is not None and self.config.classes:
            return list(self.config.classes)
        return list(self.version.classes) if self.version is not None else []

    def context(self, *, run: Run | None = None, out: Path | None = None) -> TrainContext:
        """组装训练上下文。

        Raises:
            OdpError: 预检没走到能开训练的地步。
        """
        if self.version is None or self.config is None or self.data_yaml is None:
            raise OdpError(
                "预检没走完，不能开训练",
                hint="先执行预检并把问题清掉，再训练",
            )
        return TrainContext(
            recipe=self.recipe,
            config=self.config,
            version=self.version,
            data_yaml=self.data_yaml,
            classes=self.classes,
            framework=dict(self.framework),
            images=dict(self.version.counts),
            run=run,
            out=out,
        )


def preflight(name: str, *, overrides: Sequence[str] = ()) -> Preflight:
    """只检查，不训练，不留运行记录。

    Args:
        name: 配方名，``configs/train/<名字>.yaml``。
        overrides: ``--set 键=值`` 的原始写法，这些条目也一起检查。

    Returns:
        问题清单、锁定的数据版本、生效的框架参数和覆盖记录。
    """
    recipe = recipe_mod.load(name)
    effective, records = _apply(recipe, overrides)
    return _inspect(effective, records)


def train(name: str, *, overrides: Sequence[str] = ()) -> dict:
    """按配方训练一次。

    Args:
        name: 配方名。
        overrides: ``--set 键=值`` 的原始写法。

    Returns:
        这次训练的摘要：``{"ref", "recipe", "trainer", "display_name", "model",
        "weights", "metrics", "epochs", "dataset"}``。

    Raises:
        OdpError: 预检没过（列出全部问题，不留运行记录），或者训练本身失败。
    """
    return _execute(preflight(name, overrides=overrides))


def rerun(run_ref: str) -> dict:
    """拿老运行记下的配方与数据版本，再训一遍。

    数据版本锁死成当时那一个：换了数据集也不影响，两次成绩才能放在一起比。

    Args:
        run_ref: 运行引用，例如 ``weld/train/20261224-111423-08cd``，也可以只写编号。

    Returns:
        和 ``train`` 一样的摘要，另外在运行输入里记下 ``rerun_of``。

    Raises:
        UsageError: 引用的不是一次训练运行。
        NotFoundError: 老运行里没有记下配方或数据版本。
    """
    old = runs.find_run(run_ref)
    if old.get("stage") != "train":
        raise UsageError(
            f"{old.get('ref')} 不是一次训练运行",
            hint="写成 数据集/train/编号，例如 weld/train/20261224-111423-08cd",
        )
    directory = Path(str(old.get("_dir") or ""))
    config_file = directory / "config.yaml"
    payload = fileio.read_yaml(config_file) if config_file.is_file() else {}
    section = payload.get("recipe")
    if not isinstance(section, dict):
        raise NotFoundError(
            f"{old.get('ref')} 里没有记下配方",
            hint="这次运行没有走到训练这一步；直接用 odp train run 配方名 重训",
        )
    recipe = Recipe.from_dict(section)
    recipe.validate()
    locked = _locked_version(payload, old)
    if not locked:
        raise NotFoundError(
            f"{old.get('ref')} 没记下用的是哪个数据版本",
            hint="这条记录太旧了；直接用 odp train run 配方名 重训",
        )
    recipe.dataset_version = locked
    dataset = payload.get("dataset")
    if isinstance(dataset, dict) and dataset.get("name"):
        recipe.dataset = str(dataset["name"])
    return _execute(_inspect(recipe, []), rerun_of=str(old.get("ref") or ""))


def _locked_version(payload: dict, old: dict) -> str:
    """老运行锁定的数据版本编号：先看 config.yaml，再看 run.json 的输入。"""
    dataset = payload.get("dataset")
    if isinstance(dataset, dict) and dataset.get("version"):
        return str(dataset["version"]).strip()
    recipe = payload.get("recipe")
    if isinstance(recipe, dict) and recipe.get("dataset_version"):
        return str(recipe["dataset_version"]).strip()
    label = str((old.get("inputs") or {}).get("dataset") or "")
    return label.partition("@")[2].strip()


def _apply(recipe: Recipe, overrides: Sequence[str]) -> tuple[Recipe, list[dict]]:
    """把命令行覆盖盖在配方上，返回生效的配方与改动记录；没写覆盖就原样返回。"""
    if not overrides:
        return recipe, []
    try:
        merged, records = overrides_mod.apply(recipe.to_dict(), overrides_mod.parse(overrides))
        effective = Recipe.from_dict(merged)
    except (TypeError, ValueError) as exc:
        raise ConfigError(
            f"覆盖之后配方读不懂（{exc}）",
            hint="检查 --set 的值写法，例如 framework.epochs=50",
        ) from None
    effective.path = recipe.path
    effective.validate()
    return effective, records


def _inspect(recipe: Recipe, records: list[dict]) -> Preflight:
    """逐项检查，把所有问题一次列全，不在第一条就停。"""
    problems: list[str] = []
    config: DatasetConfig | None = None
    version: DatasetVersion | None = None
    data_yaml: Path | None = None
    framework: dict = {}

    try:
        config = DatasetConfig.load_by_name(recipe.dataset)
    except OdpError as exc:
        problems.append(_line(exc))

    try:
        version = version_mod.find_version(recipe.dataset, recipe.dataset_version or None)
    except OdpError as exc:
        problems.append(_line(exc))

    if version is not None:
        candidate = version.data_yaml()
        if candidate.is_file():
            data_yaml = candidate
            for note in _verify(version):
                problems.append(f"数据版本 {version.label} 有问题：{note}")
        else:
            problems.append(
                f"数据版本 {version.label} 里没有 export/yolo/data.yaml"
                f"（重新执行 odp data prepare {version.dataset}）"
            )

    classes = list(config.classes) if config is not None and config.classes else []
    if not classes and version is not None:
        classes = list(version.classes)
    if not classes:
        problems.append("类别表是空的（在 configs/datasets 里补上 classes，顺序就是类别编号）")

    train_registry.load()
    try:
        entry = train_registry.TRAINERS.entry(recipe.trainer)
    except RegistryError as exc:
        entry = None
        problems.append(_line(exc))

    if entry is not None:
        try:
            framework = {**dict(entry.obj.defaults()), **dict(recipe.framework)}
        except (AttributeError, TypeError) as exc:
            problems.append(f"训练器 {recipe.trainer} 的默认参数读不出来（{exc}）")
        if config is not None and version is not None and data_yaml is not None:
            ctx = TrainContext(
                recipe=recipe,
                config=config,
                version=version,
                data_yaml=data_yaml,
                classes=classes,
                framework=framework,
                images=dict(version.counts),
            )
            try:
                problems.extend(str(item) for item in entry.obj.preflight(ctx) or ())
            except OdpError as exc:
                problems.append(_line(exc))

    return Preflight(
        problems=problems,
        recipe=recipe,
        version=version,
        config=config,
        data_yaml=data_yaml,
        framework=framework,
        records=records,
    )


def _verify(version: DatasetVersion) -> list[str]:
    """版本有没有被动过。读不懂版本时只报一句，不往外抛。"""
    try:
        return version_mod.verify(version)
    except OdpError as exc:
        return [_line(exc)]


def _execute(pre: Preflight, *, rerun_of: str = "") -> dict:
    """预检过了就开运行、训练、写模型说明。"""
    if pre.problems:
        body = "\n".join(f"- {item}" for item in pre.problems)
        raise OdpError(
            f"预检没通过，共 {len(pre.problems)} 条：\n{body}",
            hint="按每一条的提示修改配方或环境，改完先预检，再训练",
        )
    version = pre.version
    if version is None:
        raise OdpError("预检没走完，不能开训练", hint="先执行预检并把问题清掉，再训练")

    with start_run("train", version.dataset) as run:
        out = run.path("framework")
        ctx = pre.context(run=run, out=out)
        run.add_input("dataset", version.label)
        run.add_input("recipe_fp", fingerprint.of_data(pre.recipe.to_dict()))
        if rerun_of:
            run.add_input("rerun_of", rerun_of)
        run.copy_config(
            {
                "recipe": pre.recipe.to_dict(),
                "framework": dict(ctx.framework),
                "overrides": pre.records,
                "dataset": {
                    "name": version.dataset,
                    "version": version.version,
                    "label": version.label,
                    "data_yaml": paths.display(pre.data_yaml) if pre.data_yaml else "",
                },
                "classes": list(ctx.classes),
            }
        )
        logs.info("开训：%s", ctx.describe())

        handle = tracking.start(ctx)
        try:
            with perf.timer("train"):
                result = train_registry.TRAINERS.get(pre.recipe.trainer).train(ctx)
        except BaseException:
            tracking.finish(handle)
            raise
        for row in metrics.read(run.dir / metrics.METRICS):
            tracking.log(handle, row)
        tracking.finish(handle)

        card = _model_card(ctx, result, version, pre.config)
        run.note(
            version=version.label,
            metrics=card.metrics,
            weights=str(card.weights.get("path") or ""),
            epochs=int(result.get("epochs") or 0),
        )
        target = card.save(run.dir / CARD)
        run.note(model=naming.rel(target, paths.get_workspace()))
        logs.info("模型说明已写：%s（%s）", paths.display(target), card.display_name)
        return {
            "ref": run.ref,
            "recipe": pre.recipe.name,
            "trainer": pre.recipe.trainer,
            "display_name": card.display_name,
            "model": naming.rel(target, paths.get_workspace()),
            "weights": str(card.weights.get("path") or ""),
            "metrics": card.metrics,
            "epochs": int(result.get("epochs") or 0),
            "dataset": version.label,
        }


def _model_card(
    ctx: TrainContext,
    result: dict,
    version: DatasetVersion,
    config: DatasetConfig | None,
) -> ModelCard:
    """按训练结果写模型说明。权重不在时直接报错，不写半份 model.json。"""
    run = ctx.run
    if run is None:
        raise OdpError("训练上下文里没有运行记录", hint="这是平台内部调用顺序的问题，把 run.log 留下")
    weights = Path(str(result.get("weights") or ""))
    if not weights.is_file():
        raise OdpError(
            f"训练器给的权重不在：{weights.as_posix()}",
            hint="训练器要把最好一轮的权重放到 framework/weights/best.pt",
        )
    return ModelCard(
        ref=run.ref,
        display_name=f"{ctx.recipe.arch}-{naming.now():%Y%m%d-%H%M%S}",
        arch=ctx.recipe.arch,
        classes=list(ctx.classes),
        dataset=version.label,
        dataset_fp=_dataset_fp(version),
        data_run=_data_run(version),
        imgsz=int(ctx.recipe.imgsz),
        predictor="demo" if ctx.recipe.trainer == "demo" else "yolo",
        metrics=_numbers(result.get("metrics")),
        weights={
            "path": naming.rel(weights, paths.get_workspace()),
            "md5": _md5(weights),
            "size": weights.stat().st_size,
        },
        recipe=ctx.recipe.to_dict(),
        framework=dict(result.get("framework") or ctx.framework),
        display_names=dict(config.display_names) if config is not None else {},
        created_at=naming.stamp(),
    )


def _dataset_fp(version: DatasetVersion) -> str:
    """数据版本的指纹：优先用生成时记下的数据集指纹，退而用导出目录的。"""
    prints = dict(version.info.get("fingerprints") or {})
    return str(prints.get("dataset") or prints.get("export") or "")


def _data_run(version: DatasetVersion) -> str:
    """生成这个版本的那次 data 运行引用；找不到就留空。"""
    for row in runs.list_runs(dataset=version.dataset, stage="data", status="succeeded"):
        recorded = str((row.get("summary") or {}).get("version") or "")
        if recorded and (recorded == version.version or version.version.startswith(recorded)):
            return str(row.get("ref") or "")
    return ""


def _numbers(values: Any) -> dict[str, float]:
    """指标只留数字，写进 model.json 对谁都好读。"""
    result: dict[str, float] = {}
    for key, value in dict(values or {}).items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            result[str(key)] = round(float(value), 6)
    return result


def _md5(path: Path) -> str:
    """权重的 md5，分块算，大文件也不吃内存。"""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _line(exc: OdpError) -> str:
    """把一条错误写成“发生了什么（怎么做）”。"""
    return f"{exc.message}（{exc.hint}）" if exc.hint else exc.message
