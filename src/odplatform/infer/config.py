"""推理配置：读 configs/infer/<name>.yaml，组装成一份执行计划。

计划里只有“这一次要用什么”：哪个模型、每类阈值多少、帧从哪来、结果写到哪去。
阈值一律从模型说明里读——评估在验证集上选出来的那个数就是唯一的一份，推理不另写一份。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from odplatform.common import fileio, paths
from odplatform.common.errors import ConfigError
from odplatform.common.naming import validate_name
from odplatform.common.run import Run
from odplatform.models import catalog
from odplatform.models.card import ModelCard

#: 两种跑法：一堆图慢慢跑，或者一路流紧跟实时。
MODES = ("offline", "realtime")

INFO = "dataset.json"


@dataclass
class InferPlan:
    """一次推理要做的事。

    Attributes:
        name: 配置名，就是 configs/infer 下那个文件名。
        card: 模型说明。
        source: 帧源配置，至少有一个 type。
        outputs: 输出配置，每项是 ``{"type": ..., "params": {...}}``。
        backend: 临时换一个后端；空表示用模型自己的。
        conf: 每类阈值，从模型说明里读的，不许在配置里另写。
        iou: NMS 的 IoU 下限。
        imgsz: 输入尺寸。
        mode: ``offline`` 不丢帧，``realtime`` 满了丢最旧的一帧。
        queue_size: 三个队列各放几帧。
        threads: 用不用流水线；False 就是一段一段串着做。
        run: 这次运行的句柄，由调用方开好再塞进来。
        display_names: 类别名 → 画在图上的中文。
        sections: 焊缝分成几段，0 表示不画区段线。
        orientation: 焊缝走向，horizontal 或 vertical。
    """

    name: str
    card: ModelCard
    source: dict[str, Any]
    outputs: list[dict[str, Any]]
    backend: str = ""
    conf: dict[str, float] = field(default_factory=dict)
    iou: float = 0.45
    imgsz: int = 640
    mode: str = "offline"
    queue_size: int = 4
    threads: bool = True
    run: Run | None = None
    display_names: dict[str, str] = field(default_factory=dict)
    sections: int = 0
    orientation: str = "horizontal"

    def to_dict(self) -> dict[str, Any]:
        """写进运行目录的 config.yaml：当时到底用的是哪份。"""
        return {
            "name": self.name,
            "model": self.card.ref,
            "source": self.source,
            "outputs": self.outputs,
            "backend": self.backend or self.card.predictor,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "mode": self.mode,
            "queue_size": self.queue_size,
            "threads": self.threads,
            "display_names": self.display_names,
            "sections": self.sections,
            "orientation": self.orientation,
        }

    @property
    def folder(self) -> Path:
        """结果写到哪里：有运行就写运行目录，没有就写 var/infer。"""
        return self.run.dir if self.run is not None else paths.var_dir("infer")

    def display(self, cls: str) -> str:
        """画在图上的名字。"""
        return self.display_names.get(cls, cls)


def load(name: str) -> dict[str, Any]:
    """读一份推理配置。

    Args:
        name: 配置名，对应 configs/infer/<name>.yaml。

    Returns:
        配置原文；``name`` 字段没写时补上文件名。

    Raises:
        ConfigError: 文件不在，或者哪一段写错了。
    """
    validate_name(name, kind="推理配置名")
    path = paths.configs_dir() / "infer" / f"{name}.yaml"
    if not path.is_file():
        raise ConfigError(
            f"没有推理配置 {paths.display(path)}",
            hint="照讲义里的样子写一份：model、source、outputs 三段是必须的",
        )
    data = fileio.read_yaml(path)
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name} 不是一份配置", hint="整份配置是一个字典，不是列表")
    spec = dict(data)
    spec.setdefault("name", name)
    return _check(spec, path)


def plan(spec: dict[str, Any]) -> InferPlan:
    """把配置组装成执行计划。

    Args:
        spec: ``load`` 读出来的配置。

    Returns:
        可以直接交给流水线的计划。运行由调用方开，这里只组装。

    Raises:
        ConfigError: 模型没写、类别阈值不全、区段数不对。
    """
    model = str(spec.get("model") or "").strip()
    if not model:
        raise ConfigError("推理配置里没有写 model", hint="写模型别名或训练运行引用，例如 weld-best")
    card = catalog.require_ready(catalog.find_model(model))
    settings = _dataset_settings(card)
    weld = dict(settings.get("weld") or {})
    names = {cls: cls for cls in card.classes}
    for source in (settings.get("display_names") or {}, card.display_names or {}):
        names.update({str(k): str(v) for k, v in dict(source).items()})
    return InferPlan(
        name=str(spec.get("name") or ""),
        card=card,
        source=dict(spec.get("source") or {}),
        outputs=[dict(item) for item in spec.get("outputs") or []],
        backend=str(spec.get("backend") or ""),
        conf=thresholds(card),
        iou=float(spec.get("iou") or 0.45),
        imgsz=int(spec.get("imgsz") or card.imgsz),
        mode=str(spec.get("mode") or "offline"),
        queue_size=int(spec.get("queue_size") or 4),
        threads=bool(spec.get("threads", True)),
        display_names=names,
        sections=int(weld.get("sections") or 0),
        orientation=str(weld.get("orientation") or "horizontal"),
    )


def thresholds(card: ModelCard) -> dict[str, float]:
    """每类推理阈值。

    Args:
        card: 模型说明。

    Returns:
        类别名 → 阈值，顺序跟类别表一致。

    Raises:
        ConfigError: 模型还没选过阈值。
    """
    if not card.ready:
        raise ConfigError(
            f"模型 {card.display_name} 还没有完整的推理阈值",
            hint="先 odp eval run 模型 --part val，再 odp eval errors 评估编号 --apply-thresholds",
        )
    return {cls: float(card.thresholds[cls]) for cls in card.classes}


def _check(spec: dict[str, Any], path: Path) -> dict[str, Any]:
    """核对一段段字段，写错时把位置说清楚。"""
    where = paths.display(path)
    if not str(spec.get("model") or "").strip():
        raise ConfigError(f"{where} 里没有写 model", hint="写模型别名或训练运行引用，例如 weld-best")
    source = spec.get("source")
    if not isinstance(source, dict) or not source.get("type"):
        raise ConfigError(
            f"{where} 的 source 要写成 {{type: ..., ...}}",
            hint='例如 source: {type: folder, path: data/raw/weld, limit: 20}',
        )
    outputs = spec.get("outputs") or []
    if not isinstance(outputs, list):
        raise ConfigError(
            f"{where} 的 outputs 要写成列表",
            hint='例如 outputs: [{type: json, params: {}}, {type: images}]',
        )
    for index, item in enumerate(outputs, start=1):
        if not isinstance(item, dict) or not item.get("type"):
            raise ConfigError(f"{where} 的第 {index} 个输出没有写 type", hint="每个输出至少要有 type")
        if not isinstance(item.get("params") or {}, dict):
            raise ConfigError(f"{where} 的第 {index} 个输出的 params 要写成字典")
    mode = str(spec.get("mode") or "offline")
    if mode not in MODES:
        raise ConfigError(
            f"{where} 的 mode 只能是 {' 或 '.join(MODES)}，现在是 {mode}",
            hint="一堆图慢慢跑写 offline，摄像头实时看写 realtime",
        )
    if int(spec.get("queue_size") or 4) < 1:
        raise ConfigError(f"{where} 的 queue_size 至少是 1", hint="常见写法是 4")
    spec["mode"] = mode
    return spec


def _dataset_settings(card: ModelCard) -> dict[str, Any]:
    """模型训练时那份数据集的设置：显示名、区段数、焊缝走向都记在里面。

    找不到（数据集版本被清理了、或者是从别处拷来的模型）就返回空字典，
    调用方退回“显示名就是类别名、不画区段线”。
    """
    dataset, _, version = card.dataset.partition("@")
    if not dataset:
        return {}
    root = paths.processed_dir(dataset)
    wanted = root / version / INFO if version else None
    candidates = [wanted] if wanted is not None and wanted.is_file() else sorted(
        root.glob(f"*/{INFO}"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for path in candidates:
        if path is None or not path.is_file():
            continue
        try:
            return dict(fileio.read_json(path).get("settings") or {})
        except (OSError, ValueError):
            continue
    return {}
