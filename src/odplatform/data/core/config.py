"""数据集配置：读、写、校验、生成初稿。

一份配置说清七件事：数据在哪、什么格式、有哪些类别、怎么划分、查出问题怎么处理、
只检测哪几类、焊缝的 ROI 与区段怎么定。程序只读不改，改了要人自己动手。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from odplatform.common import fileio, paths
from odplatform.common.errors import ConfigError
from odplatform.common.naming import validate_name
from odplatform.data.core.tasks import DETECT, check_task

FORMATS = ("voc", "coco", "yolo", "labelme", "csv")
MISSING_LABEL = ("unlabeled", "no_objects")


def weld_defaults() -> dict[str, Any]:
    """焊缝相关的默认设置。换一种工件时只改配置，代码不动。"""
    return {
        "roi": {
            "strategy": "auto",
            "params": {"margin": 0.04, "threshold": 0.35},
        },
        "preprocess": [
            {"type": "clahe", "params": {"clip": 2.5, "grid": 8}},
            {"type": "denoise", "params": {"k": 3}},
        ],
        "orientation": "horizontal",  # 焊缝走向：horizontal 或 vertical
        "sections": 10,  # 把焊缝长度方向等分成几段
        "lateral": {"middle": 0.34, "left": 0.33},  # 左/中/右的宽度比例
        "geometry": {"mm_per_px": 0.05, "note": ""},  # 像素与毫米的换算
        "grades": [
            {"name": "A", "max_count": 0, "max_area_ratio": 0.0, "text": "合格"},
            {"name": "B", "max_count": 2, "max_area_ratio": 0.005, "text": "轻微"},
            {"name": "C", "max_count": 5, "max_area_ratio": 0.02, "text": "较重"},
            {"name": "D", "max_count": 9999, "max_area_ratio": 1.0, "text": "严重"},
        ],
        "hot_spot": {"method": "mean+std", "top": 3},
    }


def _merge(default: Any, given: Any) -> Any:
    """把用户写的配置盖在默认值上；字典逐层合并，列表整体替换。"""
    if isinstance(default, dict) and isinstance(given, dict):
        merged = dict(default)
        for key, value in given.items():
            merged[key] = _merge(default.get(key), value)
        return merged
    return given if given is not None else default


@dataclass
class DatasetConfig:
    """一份数据集配置。

    Attributes:
        name: 数据集名，必须和文件名一致。
        format: 原始标注格式。
        task: 任务类型，本系统是 detect。
        classes: 类别表；顺序就是编号，第一个是 0，定下来就别再换。
        display_names: 类别名 → 画在图上的中文。
        source: 原始数据的位置、没有标注文件算什么、批次与工位字段。
        split: 用什么方法划分、比例、种子、冻结测试集。
        clean: 查到问题之后怎么处理（丢样本、丢目标、裁框）。
        checks: 每一项检查的参数，或者 enabled: false 加 reason 停用。
        detect: 只检测这几类，其余当成背景。
        weld: 焊缝的 ROI、预处理、区段、换算、等级。
    """

    name: str
    format: str = "yolo"
    task: str = DETECT
    classes: list[str] = field(default_factory=list)
    display_names: dict[str, str] = field(default_factory=dict)
    source: dict[str, Any] = field(default_factory=dict)
    split: dict[str, Any] = field(default_factory=dict)
    clean: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    detect: list[str] = field(default_factory=list)
    weld: dict[str, Any] = field(default_factory=weld_defaults)
    path: Path | None = None

    def __post_init__(self) -> None:
        """补齐缺省的段落。

        直接用代码构造（测试、应用）和从 YAML 读进来要长得一样，
        否则会出现“配置里明明写了 min_per_class，用代码建的对象却当 0”这种坑。
        """
        self.source = _merge(
            {"dir": "", "missing_label": "unlabeled", "batch": "", "station": ""}, self.source
        )
        self.split = _merge(
            {
                "method": "hash",
                "params": {},
                "ratios": [0.7, 0.15, 0.15],
                "seed": 0,
                "freeze_from": "",
                "min_per_class": 5,
                "max_background": 1.0,
            },
            self.split,
        )
        self.clean = _merge(
            {"drop_sample": [], "drop_object": [], "clip_box": []}, self.clean
        )
        self.weld = _merge(weld_defaults(), self.weld)
        self.classes = list(self.classes)
        self.detect = list(self.detect)
        self.display_names = dict(self.display_names)

    # ---------- 读进来 ----------

    @classmethod
    def load(cls, path: Path) -> "DatasetConfig":
        """读一份配置。

        Raises:
            ConfigError: 文件里 name 和文件名不一致，或者字段写错。
        """
        data = fileio.read_yaml(path)
        if not isinstance(data, dict):
            raise ConfigError(f"{path.name} 不是一份配置", hint="照 configs/datasets/weld.yaml 的样子写")
        config = cls.from_dict(data)
        config.path = path
        if config.name != path.stem:
            raise ConfigError(
                f"配置里的 name“{config.name}”与文件名“{path.stem}”不一致",
                hint="复制配置之后忘了改 name；两处写成一样",
            )
        config.validate()
        return config

    @classmethod
    def load_by_name(cls, name: str) -> "DatasetConfig":
        """按数据集名读 configs/datasets/<name>.yaml。

        Raises:
            ConfigError: 配置不存在。
        """
        path = paths.configs_dir() / "datasets" / f"{name}.yaml"
        if not path.is_file():
            raise ConfigError(
                f"没有数据集 {name} 的配置：{paths.display(path)}",
                hint=f"先执行 odp data new {name} --format voc 生成初稿",
            )
        return cls.load(path)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetConfig":
        """从字典建一份配置，缺失的段落按默认值补齐。"""
        return cls(
            name=str(data.get("name") or ""),
            format=str(data.get("format") or "yolo"),
            task=str(data.get("task") or DETECT),
            classes=[str(c) for c in data.get("classes") or []],
            display_names={str(k): str(v) for k, v in (data.get("display_names") or {}).items()},
            source=_merge({"dir": "", "missing_label": "unlabeled", "batch": "", "station": ""}, data.get("source")),
            split=_merge(
                {
                    "method": "hash",
                    "params": {},
                    "ratios": [0.7, 0.15, 0.15],
                    "seed": 0,
                    "freeze_from": "",
                    "min_per_class": 5,
                    "max_background": 1.0,
                },
                data.get("split"),
            ),
            clean=_merge({"drop_sample": [], "drop_object": [], "clip_box": []}, data.get("clean")),
            checks=dict(data.get("checks") or {}),
            detect=[str(c) for c in data.get("detect") or []],
            weld=_merge(weld_defaults(), data.get("weld")),
            path=None,
        )

    # ---------- 写出去 ----------

    def to_dict(self) -> dict[str, Any]:
        """按固定顺序写成配置。空段落不写，配置短一点更好读。"""
        data: dict[str, Any] = {
            "name": self.name,
            "format": self.format,
            "task": self.task,
            "classes": self.classes,
        }
        if self.display_names:
            data["display_names"] = self.display_names
        data["source"] = {k: v for k, v in self.source.items() if v not in ("", None)}
        data["split"] = self.split
        if any(self.clean.values()):
            data["clean"] = {k: v for k, v in self.clean.items() if v}
        if self.checks:
            data["checks"] = self.checks
        if self.detect:
            data["detect"] = self.detect
        data["weld"] = self.weld
        return data

    def save(self, path: Path | None = None) -> Path:
        """写回配置（缺省写回原来的路径）。"""
        target = path or self.path
        if target is None:
            target = paths.configs_dir() / "datasets" / f"{self.name}.yaml"
        fileio.write_yaml(target, self.to_dict())
        self.path = target
        return target

    # ---------- 校验 ----------

    def validate(self) -> None:
        """核对配置和代码能不能对上。

        Raises:
            ConfigError: 名字、格式、类别、划分方法、焊缝参数有一处不对。
        """
        validate_name(self.name, kind="数据集名")
        if self.format not in FORMATS:
            raise ConfigError(
                f"不认识的 format：{self.format}",
                hint=f"可选的有：{'、'.join(FORMATS)}；看标注文件的扩展名决定",
            )
        check_task(self.task)
        if not self.classes:
            raise ConfigError(
                "类别表是空的",
                hint="把数据放进 data/raw/ 之后重新执行 odp data new，或者手动补上 classes",
            )
        if len(set(self.classes)) != len(self.classes):
            raise ConfigError("类别表里有重复的名字", hint="每个类别只能出现一次，顺序就是编号")
        for name in self.classes:
            if name != name.strip() or not name:
                raise ConfigError(f"类别名“{name}”不合法", hint="不要有空格，也不要留空")
        unknown = [c for c in self.detect if c not in self.classes]
        if unknown:
            raise ConfigError(
                f"detect 里写了类别表里没有的类别：{'、'.join(unknown)}",
                hint=f"类别表里只有：{'、'.join(self.classes)}",
            )
        if self.source.get("missing_label") not in MISSING_LABEL:
            raise ConfigError(
                f"source.missing_label 只能是 {' 或 '.join(MISSING_LABEL)}",
                hint="没有标注文件就代表图里没有目标时写 no_objects，否则写 unlabeled",
            )
        method = str(self.split.get("method") or "hash")
        from odplatform.data.split import registry as split_registry

        split_registry.load()
        SPLITTERS = split_registry.SPLITTERS
        if method not in SPLITTERS:
            close = SPLITTERS.suggest(method)
            raise ConfigError(
                f"没有名为“{method}”的划分方法",
                hint=(
                    f"是不是想写 {close}？" if close else f"可选的有：{'、'.join(SPLITTERS.names)}"
                ),
            )
        ratios = self.split.get("ratios") or []
        if ratios and (len(ratios) != 3 or abs(sum(float(r) for r in ratios) - 1.0) > 1e-6):
            raise ConfigError(
                f"split.ratios 要三个数，加起来等于 1，现在写的是 {ratios}",
                hint="例如 [0.7, 0.15, 0.15]",
            )
        self._validate_weld()

    def _validate_weld(self) -> None:
        """焊缝那一段的校验。"""
        weld = self.weld
        orientation = str(weld.get("orientation") or "horizontal")
        if orientation not in ("horizontal", "vertical"):
            raise ConfigError(
                f"weld.orientation 只能是 horizontal 或 vertical，现在是 {orientation}",
                hint="焊缝在画面里横着走写 horizontal，竖着走写 vertical",
            )
        sections = int(weld.get("sections") or 0)
        if sections < 2:
            raise ConfigError(
                f"weld.sections 至少是 2，现在是 {sections}",
                hint="常见写法是 10，段太少看不出高发区段",
            )
        mm_per_px = float((weld.get("geometry") or {}).get("mm_per_px") or 0)
        if mm_per_px <= 0:
            raise ConfigError(
                "weld.geometry.mm_per_px 必须是正数",
                hint="量一下标定块：多少毫米除以多少像素",
            )
        lateral = weld.get("lateral") or {}
        middle = float(lateral.get("middle", 0.34))
        left = float(lateral.get("left", 0.33))
        if not 0 < middle < 1 or not 0 < left < 1 or left + middle > 1:
            raise ConfigError(
                f"weld.lateral 写得不对：left={left}，middle={middle}",
                hint="left + middle + right 要等于 1，例如 left 0.33、middle 0.34",
            )
        grades = weld.get("grades") or []
        if not grades:
            raise ConfigError("weld.grades 不能为空", hint="至少给一个等级，例如 A 合格")
        names = [str(g.get("name")) for g in grades]
        if len(set(names)) != len(names):
            raise ConfigError("weld.grades 里有重复的等级名", hint="每个等级只出现一次")
        counts = [int(g.get("max_count", 0)) for g in grades]
        if counts != sorted(counts):
            raise ConfigError(
                "weld.grades 要按 max_count 从小到大写",
                hint="从最严的等级写到最松的等级，判级时取第一个满足的",
            )
        from odplatform.weld import registry as weld_registry

        weld_registry.load()
        ROI_STRATEGIES, TRANSFORMS = weld_registry.ROI_STRATEGIES, weld_registry.TRANSFORMS
        strategy = str((weld.get("roi") or {}).get("strategy") or "auto")
        if strategy not in ROI_STRATEGIES:
            raise ConfigError(
                f"没有名为“{strategy}”的 ROI 策略",
                hint=f"可选的有：{'、'.join(ROI_STRATEGIES.names)}",
            )
        for i, step in enumerate(weld.get("preprocess") or (), start=1):
            kind = str((step or {}).get("type") or "")
            if kind not in TRANSFORMS:
                raise ConfigError(
                    f"weld.preprocess 第 {i} 步的 type“{kind}”没有实现",
                    hint=f"可选的有：{'、'.join(TRANSFORMS.names)}",
                )

    # ---------- 便利用法 ----------

    def display(self, cls: str) -> str:
        """画在图上的名字：有中文就用中文。"""
        return self.display_names.get(cls, cls)

    def class_index(self, cls: str) -> int:
        """类别编号；不在表里返回 -1。"""
        return self.classes.index(cls) if cls in self.classes else -1

    def kept_classes(self) -> list[str]:
        """实际检测的类别。写了 detect 就只留这几类。"""
        return list(self.detect) if self.detect else list(self.classes)

    def roi(self) -> tuple[str, dict[str, Any]]:
        """ROI 策略和它的参数。"""
        roi = self.weld.get("roi") or {}
        return str(roi.get("strategy") or "auto"), dict(roi.get("params") or {})

    def preprocess(self) -> list[tuple[str, dict[str, Any]]]:
        """预处理链：按顺序执行的（类型，参数）。"""
        return [
            (str(step.get("type")), dict(step.get("params") or {}))
            for step in self.weld.get("preprocess") or []
        ]

    @property
    def sections(self) -> int:
        """区段数。"""
        return int(self.weld.get("sections") or 10)

    @property
    def orientation(self) -> str:
        """焊缝走向。"""
        return str(self.weld.get("orientation") or "horizontal")

    @property
    def mm_per_px(self) -> float:
        """一个像素多少毫米。"""
        return float((self.weld.get("geometry") or {}).get("mm_per_px") or 0.05)

    def lateral_bounds(self) -> tuple[float, float]:
        """左/右两侧各占焊缝宽度的比例，返回（左侧上限，右侧起点）。"""
        lateral = self.weld.get("lateral") or {}
        left = float(lateral.get("left", 0.33))
        middle = float(lateral.get("middle", 0.34))
        return left, left + middle

    def grade(self, count: int, area_ratio: float) -> dict[str, Any]:
        """按缺陷数和缺陷面积占比判级：取第一个同时满足两条的等级。"""
        for item in self.weld.get("grades") or []:
            if count <= int(item.get("max_count", 0)) and area_ratio <= float(
                item.get("max_area_ratio", 0)
            ):
                return dict(item)
        return dict((self.weld.get("grades") or [{"name": "D", "text": "严重"}])[-1])
