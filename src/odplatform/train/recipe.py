"""训练配方：一份 YAML 说清“用哪批数据、哪个架构、交给谁训”。

配方只管训练本身，数据怎么来写在 ``configs/datasets/`` 里。
``load`` 读它、``save`` 写它，训练服务只认 ``Recipe`` 这一个结构。

配方的写法（字段与默认值一一对应）::

    name: weld-yolov8
    dataset: weld
    dataset_version: ""          # 空 = 用最新版本；也可写 3c92046fb42e
    trainer: ultralytics
    arch: yolov8n
    pretrained: yolov8n.pt       # models/pretrained/ 下的文件名
    imgsz: 640
    params: {}                   # 平台自己的参数
    framework: {epochs: 100, batch: 16, lr0: 0.01, patience: 30}   # 原样交给框架
    tracking: {mlflow: true, experiment: weld}

文件必须放在 ``configs/train/<名字>.yaml``，且 ``name`` 与文件名一致——
名字就是配方的身份，训练记录里记的也是它。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from odplatform.common import fileio, paths
from odplatform.common.errors import ConfigError
from odplatform.common.naming import validate_name, validate_version

FOLDER = "train"


@dataclass
class Recipe:
    """一份训练配方。

    Attributes:
        name: 配方名，与文件名一致。
        dataset: 数据集名，对应 ``configs/datasets/<名字>.yaml``。
        dataset_version: 数据版本编号；空字符串表示用最新版本，训练开始时定的版本才写进记录。
        trainer: 训练器名字，训练器注册表里的一项。
        arch: 架构名，写进模型说明，例如 yolov8n。
        pretrained: 预训练权重文件名，在 ``models/pretrained/`` 下找。
        imgsz: 训练输入尺寸。
        params: 平台自己的参数，训练器可以读。
        framework: 原样交给训练框架的参数，例如 epochs、batch。
        tracking: 实验记录设置，例如 ``{mlflow: true, experiment: weld}``。
        path: 这份配方从哪个文件读出来的；新写的配方为 None。
    """

    name: str
    dataset: str
    dataset_version: str = ""
    trainer: str = "demo"
    arch: str = "demo-n"
    pretrained: str = ""
    imgsz: int = 640
    params: dict[str, Any] = field(default_factory=dict)
    framework: dict[str, Any] = field(default_factory=dict)
    tracking: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """按固定顺序写成配方文件的样子（不含 path）。"""
        return {
            "name": self.name,
            "dataset": self.dataset,
            "dataset_version": self.dataset_version,
            "trainer": self.trainer,
            "arch": self.arch,
            "pretrained": self.pretrained,
            "imgsz": self.imgsz,
            "params": self.params,
            "framework": self.framework,
            "tracking": self.tracking,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Recipe:
        """从字典建一份配方，缺失的字段按默认值补齐。"""
        return cls(
            name=str(data.get("name") or ""),
            dataset=str(data.get("dataset") or ""),
            dataset_version=str(data.get("dataset_version") or ""),
            trainer=str(data.get("trainer") or "demo"),
            arch=str(data.get("arch") or "demo-n"),
            pretrained=str(data.get("pretrained") or ""),
            imgsz=int(data.get("imgsz") or 640),
            params=dict(data.get("params") or {}),
            framework=dict(data.get("framework") or {}),
            tracking=dict(data.get("tracking") or {}),
        )

    def validate(self) -> None:
        """核对配方自身写得对不对。

        Raises:
            ConfigError: 名字不合法、输入尺寸不是正数、版本编号不像版本编号。
        """
        validate_name(self.name, kind="配方名")
        validate_name(self.dataset, kind="数据集名")
        if not self.trainer.strip():
            raise ConfigError(
                f"配方 {self.name} 没写 trainer",
                hint="写 demo 先走通流程，或者在注册表里挑一个训练器（odp registry list trainers）",
            )
        if int(self.imgsz) < 32:
            raise ConfigError(
                f"配方 {self.name} 的 imgsz 是 {self.imgsz}，太小了",
                hint="常见的写法是 640，最小的检测尺寸也建议不小于 320",
            )
        if self.dataset_version and self.dataset_version.lower() != "latest":
            validate_version(self.dataset_version)


def folder() -> Path:
    """配方所在目录：configs/train。"""
    return paths.configs_dir() / FOLDER


def load(name_or_path: str) -> Recipe:
    """按名字或路径读一份配方。

    Args:
        name_or_path: 配方名（``configs/train/<名字>.yaml``），或者直接给 yaml 路径。

    Returns:
        读进来并校验过的配方，``path`` 指向源文件。

    Raises:
        ConfigError: 文件不存在、不是一份配置、name 与文件名不一致、字段写错。
    """
    text = str(name_or_path or "").strip()
    if not text:
        raise ConfigError("没有给配方名", hint="配方放在 configs/train/ 下，例如 odp train run weld-yolov8")
    looks_path = text.endswith((".yaml", ".yml")) or "/" in text or "\\" in text
    path = Path(text) if looks_path else folder() / f"{text}.yaml"
    if not path.is_file():
        hint = (
            f"配方放在 {paths.display(folder())}/<名字>.yaml，文件名和 name 字段写成一样"
            if looks_path
            else "照 configs/train/weld-yolov8.yaml 的样子写一份，文件名就是配方名"
        )
        raise ConfigError(f"找不到配方：{paths.display(path)}", hint=hint)
    data = fileio.read_yaml(path)
    if not isinstance(data, dict):
        raise ConfigError(
            f"{path.name} 不是一份配方",
            hint="照 configs/train/weld-yolov8.yaml 的样子写：name、dataset、trainer 三项必须有",
        )
    recipe = Recipe.from_dict(data)
    recipe.path = path
    if recipe.name != path.stem:
        raise ConfigError(
            f"配方里的 name“{recipe.name}”与文件名“{path.stem}”不一致",
            hint="复制配方之后忘了改 name；两处写成一样",
        )
    recipe.validate()
    return recipe


def save(recipe: Recipe) -> Path:
    """把配方写回 ``configs/train/<名字>.yaml``。

    Returns:
        写好的文件路径。
    """
    recipe.validate()
    target = folder() / f"{recipe.name}.yaml"
    fileio.write_yaml(target, recipe.to_dict())
    recipe.path = target
    return target
