"""转换服务：从原始数据生成数据集初稿，以及把数据集换成另一种格式。

终端上怎么显示由 CLI 决定；这里只把扫描结果写进日志，
例如“扫描到 93 张图片：JPEGImages/site01/ 31 张，…”。
"""

from __future__ import annotations

import shutil
from pathlib import Path

from odplatform.common import logs, paths
from odplatform.common.errors import ConfigError, DataError
from odplatform.common.naming import validate_name
from odplatform.data.convert import registry
from odplatform.data.core.config import FORMATS, DatasetConfig
from odplatform.data.core.model import SourceData
from odplatform.data.core.origin import looks_preset


def _source_dir(config: DatasetConfig) -> Path:
    """配置里写的原始数据目录。

    ``source.dir`` 写的是 data/raw/ 下的目录名（例如 weld），
    也可以写相对工作区的路径或绝对路径——先按 data/raw/<名字> 找，找不到再按工作区相对路径找。
    """
    raw = str(config.source.get("dir") or "").strip()
    if not raw:
        return paths.raw_dir(config.name)
    path = Path(raw)
    if path.is_absolute():
        return path
    candidate = paths.raw_dir(raw)
    if candidate.is_dir():
        return candidate
    root = paths.workspace_root(required=False)
    return root / path if root else path.resolve()


def _log_scan(src: Path, data: SourceData) -> None:
    """把扫描结果记进日志：多少张图，分别落在哪几个目录。"""
    counts: dict[str, int] = {}
    for sample in data.samples:
        folder = Path(sample.path).parent
        try:
            label = folder.relative_to(src).as_posix() + "/"
        except ValueError:
            label = folder.as_posix() + "/"
        counts[label] = counts.get(label, 0) + 1
    detail = "，".join(
        f"{label} {count} 张" for label, count in sorted(counts.items(), key=lambda kv: -kv[1])[:6]
    )
    logs.info("扫描到 %d 张图片：%s", len(data.samples), detail)


def read_source(config: DatasetConfig) -> SourceData:
    """按配置里的 format 读原始数据。

    Args:
        config: 数据集配置。

    Returns:
        原始数据读出来的样本。

    Raises:
        RegistryError: 配置里的 format 没有对应的读取器。
        DataError: 原始数据目录不存在，或者里面一张图都没有。
    """
    registry.load()
    reader = registry.READERS.get(config.format)
    src = _source_dir(config)
    data = reader(src, missing_label=str(config.source.get("missing_label") or "unlabeled"))
    _log_scan(src, data)
    for note in data.notes:
        logs.info("%s", note)
    return data


def new_dataset(name: str, fmt: str, *, source: str | None = None) -> tuple[DatasetConfig, SourceData]:
    """照原始数据生成一份配置初稿，原始数据一个字都不改。

    Args:
        name: 数据集名。
        fmt: 原始标注格式，voc、coco、yolo、labelme 之一。
        source: 原始数据所在的目录名；不给就用数据集名。

    Returns:
        （写好的配置，读出来的原始数据）。

    Raises:
        ConfigError: 名字不合法、格式不认识、已经有同名配置、或者一个目标都没读出来。
        DataError: 原始数据目录不存在，或者里面一张图都没有。
    """
    validate_name(name, kind="数据集名")
    if fmt not in FORMATS:
        raise ConfigError(
            f"不认识的 format：{fmt}",
            hint=f"可选的有：{'、'.join(FORMATS)}；看标注文件的扩展名决定",
        )
    raw = paths.raw_dir(source or name)
    if not raw.is_dir():
        raise DataError(
            f"没有原始数据目录：{paths.display(raw)}",
            hint=f"把图片和标注放进 {paths.display(raw)}，或者用 --source 指到已有的目录名",
        )
    target = paths.configs_dir() / "datasets" / f"{name}.yaml"
    if target.exists():
        raise ConfigError(
            f"已经有数据集配置：{paths.display(target)}",
            hint="先看一眼初稿对不对；不合适就删掉初稿再执行",
        )
    config = DatasetConfig.from_dict(
        {
            "name": name,
            "format": fmt,
            "source": {"dir": paths.display(raw), "missing_label": "unlabeled"},
        }
    )
    data = read_source(config)
    classes = list(data.class_counts())  # 已经按目标数从多到少排好
    if not classes:
        raise ConfigError(
            f"{name} 里一个目标都没读出来",
            hint="先确认标注文件名和图能对上；如果这批数据确实全是负样本，就手动补上 classes",
        )
    config.classes = classes
    config.split["method"] = "preset" if looks_preset([s.id for s in data.samples]) else "hash"
    config.save(target)
    logs.info(
        "生成数据集初稿 %s：%d 张图，%d 个类别，划分方法 %s",
        paths.display(target),
        len(data.samples),
        len(classes),
        config.split["method"],
    )
    return config, data


def convert_dataset(name: str, to: str) -> dict:
    """把数据集换成另一种格式，写到 data/processed/<name>/convert/<to>/。

    Args:
        name: 数据集名。
        to: 目标格式，写出器注册表里的名字。

    Returns:
        ``{"from": 原格式, "to": 目标格式, "images": 图数, "objects": 目标数,
        "classes": {类别: 目标数}, "out": 输出目录}``。

    Raises:
        ConfigError: 数据集配置不存在。
        RegistryError: 目标格式没有写出器。
        DataError: 原始数据读不出来。
    """
    config = DatasetConfig.load_by_name(name)
    registry.load()
    writer = registry.WRITERS.get(to)
    data = read_source(config)
    out = paths.processed_dir(name) / "convert" / to
    if out.exists():
        shutil.rmtree(out)  # 同一格式再转一次：整个目录换掉，不留上一次的残渣
    result = writer(data.samples, out, classes=config.classes, parts=data.preset or None)
    logs.info(
        "转换完成：%s → %s，%d 张图 %d 个目标，写到 %s",
        config.format,
        to,
        int(result.get("images", 0)),
        int(result.get("objects", 0)),
        paths.display(out),
    )
    return {
        "from": config.format,
        "to": to,
        "images": int(result.get("images", 0)),
        "objects": int(result.get("objects", 0)),
        "classes": data.class_counts(),
        "out": out.as_posix(),
    }
