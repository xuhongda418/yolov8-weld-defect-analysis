"""把推理结果里的 source 还原成能读到的图片路径。

推理时帧源给的往往只是相对于它自己那份目录的路径（例如 ``JPEGImages/site01/a.jpg``）。
要重新读图（自动裁 ROI、画复核样例、回流）就得先知道那个基准目录，
而它记在那次运行留下的 config.yaml 里。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.common import fileio, paths


def base_dir(run_dir: Path) -> Path | None:
    """这次运行是从哪个目录读的图。

    Args:
        run_dir: 运行目录。

    Returns:
        基准目录；配置里没写、或者目录已经不在了，返回 None。
    """
    config_path = Path(run_dir) / "config.yaml"
    if not config_path.is_file():
        return None
    data = fileio.read_yaml(config_path)
    raw = str((data.get("source") or {}).get("path") or "")
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = paths.get_workspace() / path
    return path if path.is_dir() else None


def resolve(source: str, base: Path | None) -> Path:
    """把 source 变成绝对路径（文件可能在，也可能已经不在）。"""
    path = Path(source)
    if path.is_file():
        return path
    if base is not None:
        candidate = Path(base) / source
        if candidate.is_file():
            return candidate
        return candidate
    return path
