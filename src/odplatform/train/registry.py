"""训练器注册表与一次训练需要的上下文。

训练器只做三件事，名字和语义都固定：

- ``defaults() -> dict``：这个训练器认得的框架参数和默认值，配方里的 ``framework`` 盖在它上面。
- ``preflight(ctx) -> list[str]``：开跑之前把所有能查的都查一遍，返回问题清单，空列表表示通过。
  预检只读，不建目录、不写运行记录。
- ``train(ctx) -> dict``：真的训练，返回
  ``{"weights": Path, "metrics": dict, "framework": dict, "epochs": int}``。
  权重、指标表、框架参数文件都写在 ``ctx.out``（运行目录的 framework/）下。

数据版本在训练开始就锁定（``ctx.version`` 指向具体版本目录），排行榜和追溯都靠这一条。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from odplatform.common.registry import make
from odplatform.common.run import Run
from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.version import DatasetVersion
from odplatform.train.recipe import Recipe

#: 训练器：换实现只改配方里的 trainer 一个名字。
TRAINERS = make("trainers", "训练器")

_loaded = False


def load() -> None:
    """导入全部训练器（导入即登记）。"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from odplatform.train import trainers  # noqa: F401


def defaults(name: str) -> dict:
    """某个训练器的默认框架参数。

    Raises:
        RegistryError: 表里没有这个训练器。
    """
    load()
    return dict(TRAINERS.get(name).defaults())


@dataclass
class TrainContext:
    """一次训练要用到的全部东西。

    Attributes:
        recipe: 生效的配方（已经盖好命令行覆盖）。
        config: 数据集配置。
        version: 锁定下来的数据版本。
        data_yaml: 这个版本的 ``export/yolo/data.yaml``。
        classes: 类别表，顺序就是类别编号，必须和 data.yaml 一致。
        framework: 真正交给框架的参数：训练器默认值 + 配方里的 framework。
        images: 每一份多少张图，例如 ``{"train": 65, "val": 14, "test": 14}``。
        run: 运行句柄；预检阶段没有运行，是 None。
        out: 训练框架产物目录（运行目录的 framework/），预检阶段是 None。
    """

    recipe: Recipe
    config: DatasetConfig
    version: DatasetVersion
    data_yaml: Path
    classes: list[str]
    framework: dict = field(default_factory=dict)
    images: dict[str, int] = field(default_factory=dict)
    run: Run | None = None
    out: Path | None = None

    def describe(self) -> str:
        """两三行说明这次训的是什么，写进日志和预检结果。"""
        images = "、".join(
            f"{part} {count} 张" for part, count in self.images.items() if count
        ) or "没有图"
        recipe = self.recipe
        lines = [
            f"配方 {recipe.name} → 训练器 {recipe.trainer}，架构 {recipe.arch}，输入 {recipe.imgsz}",
            f"数据 {self.version.label}：{images}；类别 {'、'.join(self.classes) or '（空）'}",
            f"框架参数 {_brief(self.framework)}",
        ]
        if self.out is not None:
            lines.append(f"产物目录 {self.out.as_posix()}")
        return "\n".join(lines)


def _brief(values: dict, limit: int = 6) -> str:
    """把参数写成“epochs=100，batch=16”这个样子，太长就截断。"""
    parts = [f"{key}={value}" for key, value in values.items() if value not in ("", None)]
    if len(parts) > limit:
        parts = [*parts[:limit], "…"]
    return "，".join(parts) or "（空）"
