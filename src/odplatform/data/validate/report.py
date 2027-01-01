"""质检报告：一条问题一个 Issue，一次检查一份 Report。

检查项只提建议，动不动手由 clean 按配置说了算；所以这里把“建议动作”和
“已经执行”分开记，报告能原样存档，也能读回来再执行一次。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from odplatform.common import fileio
from odplatform.common.naming import stamp

SEVERITY_TEXT = {"error": "错误", "warning": "警告", "note": "提示"}
ACTION_TEXT = {
    "drop_sample": "丢弃样本",
    "drop_object": "丢弃目标",
    "clip_box": "裁剪框",
    "review": "需要人工复核",
    "none": "未处理",
}
SEVERITIES = ("error", "warning", "note")


@dataclass
class Issue:
    """一条问题。

    Attributes:
        check: 哪个检查项报出来的。
        code: 问题代码，clean 按它决定怎么处理。
        severity: error、warning 或 note。
        message: 一句话说清哪儿不对。
        sample: 样本身份，整批级的问题留空。
        object_index: 第几个目标，从 0 起算；不是目标级的问题留空。
        action: 建议动作，见 ``ACTION_TEXT``。
        executed: 这条建议是不是已经被 clean 执行了。
    """

    check: str
    code: str
    severity: str
    message: str
    sample: str | None = None
    object_index: int | None = None
    action: str = "none"
    executed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """写进 report.json 的样子。"""
        return {
            "check": self.check,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "sample": self.sample,
            "object_index": self.object_index,
            "action": self.action,
            "executed": self.executed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Issue:
        """从 report.json 读回来。"""
        return cls(
            check=str(data.get("check") or ""),
            code=str(data.get("code") or ""),
            severity=str(data.get("severity") or "note"),
            message=str(data.get("message") or ""),
            sample=None if data.get("sample") is None else str(data["sample"]),
            object_index=None if data.get("object_index") is None else int(data["object_index"]),
            action=str(data.get("action") or "none"),
            executed=bool(data.get("executed")),
        )


@dataclass
class Report:
    """一次质检的全部结果。

    Attributes:
        issues: 问题列表，按严重程度排好。
        timings: 检查项 → 这一项花了多少秒。
        light: 这次是不是只跑了轻量检查。
    """

    issues: list[Issue] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    light: bool = False

    def count(self, severity: str) -> int:
        """某个级别有几条。"""
        return sum(1 for issue in self.issues if issue.severity == severity)

    @property
    def errors(self) -> int:
        """错误几条。"""
        return self.count("error")

    @property
    def warnings(self) -> int:
        """警告几条。"""
        return self.count("warning")

    @property
    def notes(self) -> int:
        """提示几条。"""
        return self.count("note")

    def counts(self) -> dict[str, int]:
        """各级别各几条，外加总数。"""
        return {
            "error": self.errors,
            "warning": self.warnings,
            "note": self.notes,
            "total": len(self.issues),
        }

    def to_dict(self) -> dict[str, Any]:
        """写进 report.json 的样子。"""
        return {
            "generated_at": stamp(),
            "light": self.light,
            "issues": [issue.to_dict() for issue in self.issues],
            "timings": {name: round(float(seconds), 6) for name, seconds in self.timings.items()},
            "counts": self.counts(),
        }

    def write(self, path: Path) -> Path:
        """写出一份报告。"""
        return fileio.write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> Report:
        """读回一份报告。

        Raises:
            OSError: 文件读不了。
            ValueError: 文件不是 JSON。
        """
        data = fileio.read_json(path)
        return cls(
            issues=[Issue.from_dict(row) for row in data.get("issues") or []],
            timings={str(k): float(v) for k, v in (data.get("timings") or {}).items()},
            light=bool(data.get("light")),
        )


def table_rows(report: Report) -> list[list[str]]:
    """报告排成一张表：级别、检查项、样本、说明、建议。

    Args:
        report: 一次质检的结果。

    Returns:
        每一行五个格子，顺序可以直接交给终端表格。
    """
    rows: list[list[str]] = []
    for issue in report.issues:
        action = ACTION_TEXT.get(issue.action, issue.action)
        if issue.executed:
            action = f"{action}（会执行）"
        rows.append(
            [
                SEVERITY_TEXT.get(issue.severity, issue.severity),
                issue.check,
                issue.sample or "-",
                issue.message,
                action,
            ]
        )
    return rows
