"""一次运行：一个目录、一份 run.json、一份 run.log。

所有会处理数据的指令都走 ``with start_run(...) as run:``。
无论成功、失败、按 Ctrl+C 中断，run.json 都会补全结局，所以“昨天那次到底跑成功没有”有据可查。
"""

from __future__ import annotations

import platform
import subprocess
import sys
import traceback
from contextlib import contextmanager
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from odplatform.common import fileio, logs, paths, perf
from odplatform.common.errors import EXIT_INTERRUPTED, OdpError
from odplatform.common.naming import now, run_id, short_ref, stamp

STATUS_TEXT = {
    "running": "运行中",
    "succeeded": "成功",
    "failed": "失败",
    "interrupted": "中断",
}


def default_dataset() -> str:
    """工作区标记里写的默认数据集名。"""
    marker = paths.get_workspace() / paths.MARKER
    try:
        data = fileio.read_yaml(marker)
    except OSError:
        return "weld"
    return str(data.get("dataset") or "weld")


def code_version() -> dict:
    """代码版本：git 提交号，以及有没有未提交的改动。"""
    result: dict[str, Any] = {"commit": "", "dirty": False}
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=paths.get_workspace(),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if done.returncode == 0:
            result["commit"] = done.stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=paths.get_workspace(),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            result["dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return result


class Run:
    """一次运行的句柄。

    Attributes:
        dataset: 数据集名。
        stage: 阶段，data、train、eval、infer、weld……
        run: 这次运行的编号。
        dir: 这次运行的目录。
        summary: 结论，写到 run.json 里给 odp runs show 看。
        inputs: 这次用到了什么（数据集版本、模型引用、原始指纹）。
    """

    def __init__(self, dataset: str, stage: str, run: str, directory: Path) -> None:
        self.dataset = dataset
        self.stage = stage
        self.run = run
        self.dir = directory
        self.command = " ".join(["odp", *sys.argv[1:]]) if sys.argv else "odp"
        self.started_at = stamp()
        self.status = "running"
        self.summary: dict[str, Any] = {}
        self.inputs: dict[str, Any] = {}
        self.error: dict[str, str] | None = None
        self.recorder = perf.Recorder()
        self._t0 = self.recorder.started

    @property
    def ref(self) -> str:
        """数据集/阶段/编号。"""
        return short_ref(self.dataset, self.stage, self.run)

    def path(self, *parts: str) -> Path:
        """运行目录下的一段路径（父目录自动建好）。"""
        target = self.dir.joinpath(*parts)
        if target.suffix:
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def add_input(self, key: str, value: Any) -> None:
        """记一项输入。"""
        self.inputs[key] = value

    def note(self, **items: Any) -> None:
        """往摘要里塞几项。"""
        self.summary.update(items)

    def save(self) -> None:
        """写 run.json。"""
        payload = {
            "ref": self.ref,
            "dataset": self.dataset,
            "stage": self.stage,
            "run": self.run,
            "command": self.command,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": stamp() if self.status != "running" else "",
            "duration_s": round(self.recorder.elapsed, 3),
            "code": code_version(),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
            },
            "inputs": self.inputs,
            "summary": self.summary,
            "error": self.error,
        }
        fileio.write_json(self.dir / "run.json", payload)

    def copy_config(self, config: Any) -> None:
        """把这次实际生效的配置另存一份，事后能看出“当时到底用的是哪份”。"""
        if hasattr(config, "to_dict"):
            fileio.write_yaml(self.dir / "config.yaml", config.to_dict())
        elif isinstance(config, dict):
            fileio.write_yaml(self.dir / "config.yaml", config)


def start_run(stage: str, dataset: str | None = None) -> "RunContext":
    """开一次运行。

    Args:
        stage: 阶段名，进运行编号的上一级目录。
        dataset: 数据集名；不写就用工作区标记里的默认数据集。
    """
    return RunContext(stage, dataset or default_dataset())


class RunContext:
    """``with start_run(...)`` 用的上下文管理器。"""

    def __init__(self, stage: str, dataset: str) -> None:
        self.stage = stage
        self.dataset = dataset
        self.run: Run | None = None

    def __enter__(self) -> Run:
        self.run = Run(
            self.dataset,
            self.stage,
            run_id(),
            paths.run_dir(self.dataset, self.stage, "_"),
        )
        self.run.dir = paths.run_dir(self.dataset, self.stage, self.run.run)
        self.run.dir.mkdir(parents=True, exist_ok=True)
        logs.attach(self.run.dir / "run.log")
        perf.begin(self.run.recorder)
        logs.info("开始运行 %s", self.run.ref)
        self.run.save()
        return self.run

    def __exit__(self, exc_type, exc, tb) -> bool:
        run = self.run
        assert run is not None
        run.summary["perf"] = run.recorder.summary()
        run.recorder.write(run.dir / "perf.jsonl")
        if exc_type is None:
            run.status = "succeeded"
        elif exc_type is KeyboardInterrupt:
            run.status = "interrupted"
        elif issubclass(exc_type, OdpError):
            run.status = "failed"
            run.error = {"message": exc.message, "hint": exc.hint}
        else:
            run.status = "failed"
            run.error = {
                "message": f"{exc_type.__name__}: {exc}",
                "hint": "这是平台自己出的错，把 run.log 的最后几行留下",
            }
            logs.debug("%s", traceback.format_exc())
        run.save()
        logs.info("运行结束 %s：%s", run.ref, run.status)
        logs.detach()
        return False  # 异常照常往上抛，由 cli 决定怎么打印

    @property
    def exit_code(self) -> int:
        """按结局给退出码。"""
        if self.run is None:
            return 0
        return EXIT_INTERRUPTED if self.run.status == "interrupted" else 0


def read_run(directory: Path) -> dict:
    """读一次运行的 run.json。"""
    return fileio.read_json(directory / "run.json")
