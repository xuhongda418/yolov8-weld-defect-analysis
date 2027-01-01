"""导出器注册表与统一的导出流程。

导出器自己只负责一件事：把权重换成文件（并顺手自检一下），返回一条导出记录。
导出目录、写回 ``model.json`` 的 ``exports``、拼返回摘要，都在这里统一做，
所以每换一个后端，``model.json`` 里的记录长得一样。

导出文件放在训练运行目录的 ``exports/`` 下——权重、日志、模型说明、导出件待在一起，
换机器时整目录拷走就能用。
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

from odplatform.common import fileio, naming, paths
from odplatform.common.errors import ConfigError, NotFoundError, RegistryError
from odplatform.common.naming import stamp
from odplatform.common.registry import make
from odplatform.models.card import ModelCard

#: 导出器：onnx、tensorrt。
EXPORTERS = make("exporters", "导出器")

#: 导出目录的名字，挂在训练运行目录下。
EXPORT_DIR = "exports"

_loaded = False


def load() -> None:
    """导入全部导出器（导入即登记）。"""
    global _loaded
    if _loaded:
        return
    _loaded = True
    from odplatform.models.exporters import onnx, tensorrt  # noqa: F401


def export(
    card: ModelCard,
    fmt: str,
    *,
    imgsz: int | None = None,
    opset: int = 17,
    dynamic: bool = False,
    check_images: int = 20,
) -> dict:
    """把模型导出成另一种后端能读的文件，并把记录写进 model.json。

    Args:
        card: 模型说明。
        fmt: 导出器名字，例如 onnx、tensorrt。
        imgsz: 导出用的输入尺寸；不写就用模型训练时的。
        opset: ONNX 的 opset 版本，别的后端忽略。
        dynamic: 导出动态尺寸（batch 或宽高可变）。
        check_images: 自检用几张图，0 表示只导出不自检。

    Returns:
        导出摘要：``{"model", "format", "path", "size", "md5", "imgsz", "check",
        "created_at", "exports"}``，其中 ``exports`` 是累计的导出条数。

    Raises:
        RegistryError: 没有这个导出器，或者缺可选依赖。
        OdpError: 导出本身失败，或者环境不符（例如没有 NVIDIA 显卡却要 TensorRT）。
    """
    load()
    entry = EXPORTERS.entry(fmt)
    requires = str(entry.meta.get("requires") or "")
    if requires and importlib.util.find_spec(requires) is None:
        raise RegistryError(
            f"导出成 {fmt} 需要 {requires}，当前环境没有安装",
            hint=f"uv sync --extra {entry.meta.get('extra', 'export')}",
        )
    out_dir = fileio.ensure_dir(run_dir(card) / EXPORT_DIR)
    record: dict[str, Any] = dict(
        entry.obj(
            card,
            out_dir,
            imgsz=int(imgsz or card.imgsz),
            opset=int(opset),
            dynamic=bool(dynamic),
            check_images=int(check_images),
        )
    )
    record["format"] = fmt
    record.setdefault("created_at", stamp())
    card.exports = [*card.exports, record]
    card.save()
    return {
        "model": card.ref,
        "format": fmt,
        "path": str(record.get("path") or ""),
        "size": int(record.get("size") or 0),
        "md5": str(record.get("md5") or ""),
        "imgsz": int(record.get("imgsz") or card.imgsz),
        "check": dict(record.get("check") or {}),
        "created_at": str(record["created_at"]),
        "exports": len(card.exports),
    }


def export_path(card: ModelCard, fmt: str) -> Path:
    """模型在某个后端上最近一次导出的文件。

    Raises:
        NotFoundError: 还没有导出过。
        ConfigError: 记录里的文件不在了。
    """
    records = [r for r in card.exports if str(r.get("format")) == fmt and r.get("path")]
    if not records:
        raise NotFoundError(
            f"模型 {card.display_name} 还没有导出成 {fmt}",
            hint=f"先执行 odp model export {card.ref} --format {fmt}",
        )
    records.sort(key=lambda r: str(r.get("created_at") or ""))
    path = Path(str(records[-1]["path"]))
    if not path.is_absolute():
        path = paths.get_workspace() / path
    if not path.is_file():
        raise ConfigError(
            f"导出记录里的文件不在了：{paths.display(path)}",
            hint=f"重新导出一次：odp model export {card.ref} --format {fmt}",
        )
    return path


def run_dir(card: ModelCard) -> Path:
    """模型所在的训练运行目录。"""
    return paths.get_workspace() / "runs" / card.ref


def sample_images(card: ModelCard, limit: int = 20) -> list[Path]:
    """从训练用的数据版本里挑几张图，导出后自检用；找不到就返回空列表。"""
    if limit <= 0 or not card.dataset_version:
        return []
    root = (
        paths.processed_dir(card.dataset_name)
        / card.dataset_version
        / "export"
        / "yolo"
        / "images"
    )
    for part in ("val", "train", "test"):
        folder = root / part
        if not folder.is_dir():
            continue
        found = sorted(path for path in folder.iterdir() if path.is_file())[:limit]
        if found:
            return found
    return []


def md5_of(path: Path) -> str:
    """文件的 md5，分块算。"""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def record_of(path: Path, *, fmt: str, **extra: Any) -> dict:
    """一条导出记录的公共部分：路径、大小、md5、时间。"""
    return {
        "format": fmt,
        "path": naming.rel(path, paths.get_workspace()),
        "size": path.stat().st_size,
        "md5": md5_of(path),
        "created_at": stamp(),
        **extra,
    }
