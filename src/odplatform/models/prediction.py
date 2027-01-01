"""统一的检测结果表示。

四个预测器、评估、推理、两个应用都只认这一个结构：类别、置信度、像素坐标。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from odplatform.data.core.model import Box


@dataclass
class Detection:
    """一个检测框。

    Attributes:
        cls: 类别名。
        conf: 置信度（0～1）。
        box: 像素坐标，左上角加右下角。
        track: 跟踪编号，事件输出会填；逐帧检测时是 None。
    """

    cls: str
    conf: float
    box: Box
    track: int | None = None

    @property
    def area(self) -> float:
        """面积（像素²）。"""
        return self.box.area

    @property
    def center(self) -> tuple[float, float]:
        """中心点。"""
        return self.box.center

    def to_dict(self) -> dict[str, Any]:
        """写进 JSONL 的样子。"""
        data: dict[str, Any] = {
            "cls": self.cls,
            "conf": round(float(self.conf), 4),
            "box": self.box.to_list(),
        }
        if self.track is not None:
            data["track"] = self.track
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Detection":
        """从 JSONL 读回来。"""
        return cls(
            str(data["cls"]),
            float(data["conf"]),
            Box(*(float(v) for v in data["box"])),
            None if data.get("track") is None else int(data["track"]),
        )


@dataclass
class FrameResult:
    """一帧的结果。"""

    index: int
    source: str
    timestamp: float = 0.0
    width: int = 0
    height: int = 0
    detections: list[Detection] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        """每类几个。"""
        result: dict[str, int] = {}
        for det in self.detections:
            result[det.cls] = result.get(det.cls, 0) + 1
        return result

    def to_dict(self) -> dict[str, Any]:
        """写进 detections.jsonl 的一行。"""
        return {
            "index": self.index,
            "source": self.source,
            "timestamp": round(self.timestamp, 3),
            "width": self.width,
            "height": self.height,
            "detections": [d.to_dict() for d in self.detections],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FrameResult":
        """从 detections.jsonl 读回来。"""
        return cls(
            index=int(data.get("index", 0)),
            source=str(data.get("source") or ""),
            timestamp=float(data.get("timestamp") or 0.0),
            width=int(data.get("width") or 0),
            height=int(data.get("height") or 0),
            detections=[Detection.from_dict(d) for d in data.get("detections") or ()],
        )
