"""数据部分的统一表示。

转换、划分、质检、训练、评估都只认这里的 ``Sample``：坐标一律是绝对像素、左上角加右下角、
从 0 起算、精确到 0.01，宽高按显示方向（EXIF 已经转正）。
换一种标注格式，只要多一个读取器，别处一行都不用改。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

STATUS_LABELED = "labeled"  # 已标注，里面有目标
STATUS_NO_OBJECTS = "no_objects"  # 确认没有目标（负样本）
STATUS_UNLABELED = "unlabeled"  # 还没标，不知道有没有

STATUS_TEXT = {
    STATUS_LABELED: "已标注",
    STATUS_NO_OBJECTS: "无目标",
    STATUS_UNLABELED: "未标注",
}

PARTS = ("train", "val", "test")


@dataclass(frozen=True)
class Box:
    """一个矩形框，绝对像素，从 0 起算。"""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        # 允许标注写反：左上右下统一成正的方向
        if self.x2 < self.x1:
            object.__setattr__(self, "x1", self.x2)
            object.__setattr__(self, "x2", self.x1)
        if self.y2 < self.y1:
            object.__setattr__(self, "y1", self.y2)
            object.__setattr__(self, "y2", self.y1)

    @property
    def width(self) -> float:
        """宽。"""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """高。"""
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        """面积（像素²）。"""
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> tuple[float, float]:
        """中心点。"""
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def cx(self) -> float:
        """中心 x。"""
        return self.center[0]

    @property
    def cy(self) -> float:
        """中心 y。"""
        return self.center[1]

    def clip(self, width: int, height: int) -> "Box":
        """裁到图片范围内。"""
        return Box(
            min(max(self.x1, 0.0), float(width)),
            min(max(self.y1, 0.0), float(height)),
            min(max(self.x2, 0.0), float(width)),
            min(max(self.y2, 0.0), float(height)),
        )

    def within(self, width: int, height: int, *, tolerance: float = 0.5) -> bool:
        """整个框是不是都在图里。"""
        return (
            self.x1 >= -tolerance
            and self.y1 >= -tolerance
            and self.x2 <= width + tolerance
            and self.y2 <= height + tolerance
        )

    def overflow(self, width: int, height: int) -> float:
        """超出图片多少像素（取最大的一边）。"""
        return max(0.0, -self.x1, -self.y1, self.x2 - width, self.y2 - height)

    def iou(self, other: "Box") -> float:
        """交并比。"""
        w = min(self.x2, other.x2) - max(self.x1, other.x1)
        h = min(self.y2, other.y2) - max(self.y1, other.y1)
        if w <= 0 or h <= 0:
            return 0.0
        inter = w * h
        return inter / (self.area + other.area - inter) if self.area + other.area - inter else 0.0

    def aspect(self) -> float:
        """宽高比；高为 0 时返回 0。"""
        return self.width / self.height if self.height else 0.0

    def scaled(self, sx: float, sy: float | None = None) -> "Box":
        """按比例缩放（用于把整图坐标换算到 ROI 里）。"""
        sy = sx if sy is None else sy
        return Box(self.x1 * sx, self.y1 * sy, self.x2 * sx, self.y2 * sy)

    def shifted(self, dx: float, dy: float) -> "Box":
        """平移。"""
        return Box(self.x1 + dx, self.y1 + dy, self.x2 + dx, self.y2 + dy)

    def to_list(self) -> list[float]:
        """写成四个数，精确到 0.01。"""
        return [round(v, 2) for v in (self.x1, self.y1, self.x2, self.y2)]

    def to_dict(self) -> dict[str, Any]:
        """写进清单的样子。"""
        return dict(zip(("x1", "y1", "x2", "y2"), self.to_list(), strict=True))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Box":
        """从清单读回来。"""
        return cls(*(float(data[k]) for k in ("x1", "y1", "x2", "y2")))

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float) -> "Box":
        """左上角加宽高。"""
        return cls(x, y, x + w, y + h)

    @classmethod
    def from_center(cls, cx: float, cy: float, w: float, h: float) -> "Box":
        """中心点加宽高（YOLO 的写法）。"""
        return cls(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


@dataclass
class Obj:
    """一个目标（一个缺陷）。

    Attributes:
        cls: 类别名。
        box: 位置。
        conf: 置信度，标注数据里没有，检测结果里才有。
        meta: 额外信息，例如是否被裁剪过、来自哪张原图。
    """

    cls: str
    box: Box
    conf: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def area(self) -> float:
        """面积（像素²）。"""
        return self.box.area

    def to_dict(self) -> dict[str, Any]:
        """写进清单的样子。"""
        data: dict[str, Any] = {"cls": self.cls, "box": self.box.to_list()}
        if self.conf is not None:
            data["conf"] = round(float(self.conf), 5)
        if self.meta:
            data["meta"] = self.meta
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Obj":
        """从清单读回来。"""
        return cls(
            str(data["cls"]),
            Box(*(float(v) for v in data["box"])),
            None if data.get("conf") is None else float(data["conf"]),
            dict(data.get("meta") or {}),
        )


@dataclass
class Sample:
    """一张图。

    Attributes:
        id: 样本身份，就是图片在原始数据里的相对路径（去掉了 images、labels 这类目录名）。
        width: 显示方向的宽。
        height: 显示方向的高。
        status: 已标注、无目标、未标注。
        objects: 目标列表。
        path: 原图路径。
        meta: 额外信息：批次、工位、焊缝编号、ROI、图片指纹。
    """

    id: str
    width: int
    height: int
    status: str = STATUS_LABELED
    objects: tuple[Obj, ...] = ()
    path: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def labeled(self) -> bool:
        """是不是已经标过（含确认没有目标）。"""
        return self.status in (STATUS_LABELED, STATUS_NO_OBJECTS)

    @property
    def empty(self) -> bool:
        """有没有目标。"""
        return not self.objects

    def classes(self) -> dict[str, int]:
        """这一张图里每类几个。"""
        counts: dict[str, int] = {}
        for obj in self.objects:
            counts[obj.cls] = counts.get(obj.cls, 0) + 1
        return counts

    def area(self, cls: str | None = None) -> float:
        """目标总面积；给定类别就只算这一类。"""
        return sum(o.area for o in self.objects if cls is None or o.cls == cls)

    def to_dict(self) -> dict[str, Any]:
        """写进清单的一行。"""
        data: dict[str, Any] = {
            "id": self.id,
            "width": self.width,
            "height": self.height,
            "status": self.status,
            "path": self.path,
            "objects": [o.to_dict() for o in self.objects],
        }
        if self.meta:
            data["meta"] = self.meta
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Sample":
        """从清单读回来。"""
        return cls(
            id=str(data["id"]),
            width=int(data["width"]),
            height=int(data["height"]),
            status=str(data.get("status") or STATUS_LABELED),
            objects=tuple(Obj.from_dict(o) for o in data.get("objects") or ()),
            path=str(data.get("path") or ""),
            meta=dict(data.get("meta") or {}),
        )

    def renamed(self, new_id: str, *, objects: tuple[Obj, ...] | None = None) -> "Sample":
        """换一个身份（用于 ROI 裁剪之后的样本）。"""
        return Sample(
            new_id,
            self.width,
            self.height,
            self.status,
            self.objects if objects is None else objects,
            self.path,
            dict(self.meta),
        )


@dataclass
class SourceData:
    """一次扫描的全部样本，以及它们在原始数据里的位置。

    Attributes:
        samples: 样本列表。
        format: 原始格式（voc、coco、yolo、labelme）。
        roots: 每一份（train、val、test）对应的目录；没有自带划分时只有空键。
        preset: 数据自带划分时，每个样本属于哪一份。
    """

    samples: list[Sample]
    format: str
    roots: dict[str, str] = field(default_factory=dict)
    preset: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        """各类状态各有多少张。"""
        result = {"total": len(self.samples), STATUS_LABELED: 0, STATUS_NO_OBJECTS: 0, STATUS_UNLABELED: 0}
        for sample in self.samples:
            result[sample.status] = result.get(sample.status, 0) + 1
        return result

    def class_counts(self) -> dict[str, int]:
        """每一项有多少个目标，按数量从多到少。"""
        counts: dict[str, int] = {}
        for sample in self.samples:
            for obj in sample.objects:
                counts[obj.cls] = counts.get(obj.cls, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    def describe(self) -> str:
        """一句话说明这批数据长什么样。"""
        counts = self.counts()
        return (
            f"样本 {counts['total']} 张：已标注 {counts[STATUS_LABELED]}，"
            f"无目标 {counts[STATUS_NO_OBJECTS]}，未标注 {counts[STATUS_UNLABELED]}"
        )


@dataclass
class Split:
    """划分结果：每个样本身份去哪一份。

    Attributes:
        assignment: 样本身份 → 份名（train、val、test）。
        method: 用了哪种划分方法。
        params: 这一步的参数，用于复现。
    """

    assignment: dict[str, str]
    method: str = "hash"
    params: dict[str, Any] = field(default_factory=dict)

    def part(self, sample_id: str) -> str:
        """一个样本属于哪一份。"""
        return self.assignment.get(sample_id, "train")

    def ids(self, part: str) -> list[str]:
        """某一份的全部样本身份。"""
        return [sid for sid, p in self.assignment.items() if p == part]

    def counts(self) -> dict[str, int]:
        """每一份多少张。"""
        result = {part: 0 for part in PARTS}
        for part in self.assignment.values():
            result[part] = result.get(part, 0) + 1
        return result

    def to_dict(self) -> dict[str, Any]:
        """写进 split.json。"""
        return {
            "method": self.method,
            "params": self.params,
            "counts": self.counts(),
            "assignment": dict(sorted(self.assignment.items())),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Split":
        """从 split.json 读回来。"""
        return cls(
            assignment=dict(data.get("assignment") or {}),
            method=str(data.get("method") or "hash"),
            params=dict(data.get("params") or {}),
        )
