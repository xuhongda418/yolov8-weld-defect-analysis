"""模型说明 model.json。

一个模型就是一次成功的训练：权重留在原地，和配置、日志、数据版本待在一起。
起名字用别名，不用复制文件。谁往里写了什么，都在这里说清楚。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from odplatform.common import fileio, paths
from odplatform.common.naming import stamp

CARD = "model.json"


@dataclass
class ModelCard:
    """模型的身份证。

    Attributes:
        ref: 数据集/阶段/编号，例如 weld/train/20261224-111423-08cd。
        display_name: 显示名，由架构、输入尺寸和时间组成。
        arch: 架构，例如 yolov8n。
        classes: 类别表，顺序必须和训练时一致。
        dataset: 训练用的数据版本，weld@3c92046fb42e。
        imgsz: 训练和推理的输入尺寸。
        predictor: 默认用哪个预测器跑它。
        metrics: 最好那一轮的 precision、recall、mAP50、mAP50-95。
        weights: 权重的路径、md5、大小。
        thresholds: 每类推理阈值，由评估在验证集上选出来。
        exports: 每次导出一条记录。
    """

    ref: str
    display_name: str
    arch: str
    classes: list[str]
    dataset: str
    dataset_fp: str = ""
    data_run: str = ""
    task: str = "detect"
    imgsz: int = 640
    predictor: str = "demo"
    metrics: dict[str, float] = field(default_factory=dict)
    weights: dict[str, Any] = field(default_factory=dict)
    recipe: dict[str, Any] = field(default_factory=dict)
    framework: dict[str, Any] = field(default_factory=dict)
    aliases: list[str] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=dict)
    thresholds_from: str = ""
    exports: list[dict[str, Any]] = field(default_factory=list)
    display_names: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    created_at: str = ""

    @property
    def dataset_name(self) -> str:
        """数据集名（去掉版本）。"""
        return self.dataset.partition("@")[0]

    @property
    def dataset_version(self) -> str:
        """数据版本编号。"""
        return self.dataset.partition("@")[2]

    def weight_path(self) -> Path:
        """权重文件的绝对路径。"""
        raw = str(self.weights.get("path") or "")
        if not raw:
            return paths.get_workspace() / "runs" / self.ref / "framework/weights/best.pt"
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else paths.get_workspace() / candidate

    def threshold(self, cls: str, default: float = 0.25) -> float:
        """某一类的推理阈值。"""
        return float(self.thresholds.get(cls, default))

    @property
    def ready(self) -> bool:
        """有没有推理阈值。没有就不能进推理和两个应用的模型列表。"""
        return bool(self.thresholds) and all(c in self.thresholds for c in self.classes)

    def display_of(self, cls: str) -> str:
        """画在图上的名字。"""
        return self.display_names.get(cls, cls)

    def to_dict(self) -> dict[str, Any]:
        """写进 model.json。"""
        return {
            "ref": self.ref,
            "display_name": self.display_name,
            "arch": self.arch,
            "task": self.task,
            "imgsz": self.imgsz,
            "classes": self.classes,
            "display_names": self.display_names,
            "dataset": self.dataset,
            "dataset_fp": self.dataset_fp,
            "data_run": self.data_run,
            "metrics": self.metrics,
            "weights": self.weights,
            "recipe": self.recipe,
            "framework": self.framework,
            "predictor": self.predictor,
            "aliases": self.aliases,
            "thresholds": self.thresholds,
            "thresholds_from": self.thresholds_from,
            "exports": self.exports,
            "notes": self.notes,
            "created_at": self.created_at or stamp(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelCard":
        """从 model.json 读回来。"""
        known = {
            name: data[name]
            for name in cls.__dataclass_fields__
            if name in data and data[name] is not None
        }
        return cls(**known)

    def save(self, path: Path | None = None) -> Path:
        """写回模型说明。"""
        target = path or (paths.get_workspace() / "runs" / self.ref / CARD)
        fileio.write_json(target, self.to_dict())
        return target

    @classmethod
    def load(cls, path: Path) -> "ModelCard":
        """读模型说明。"""
        return cls.from_dict(fileio.read_json(path))
