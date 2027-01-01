"""把转换、质检、划分、导出串成一条线。

``odp data check`` 只做质检；``odp data prepare`` 一条指令做八件事：
算原始指纹 → 读成统一表示 → 前置质检 → 按配置清洗 → 划分 → 导出 YOLO → 后置质检 → 生成版本。
转换、划分、质检三个子包互不依赖，都只在这里被串起来；以后想在中间加一步，只改这一个文件。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from odplatform.common import fileio, logs, paths
from odplatform.common.errors import OdpError
from odplatform.common.naming import stamp
from odplatform.common.run import start_run
from odplatform.data.convert import export as exporter
from odplatform.data.convert import service as convert_service
from odplatform.data.core import fingerprints, version
from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.model import STATUS_NO_OBJECTS, Sample, Split
from odplatform.data.split import service as split_service
from odplatform.data.validate import clean as cleaner
from odplatform.data.validate import runner as validator
from odplatform.data.validate.report import Report


def check(name: str, *, light: bool = False) -> dict:
    """只做质检，不生成版本。

    Args:
        name: 数据集名。
        light: 只跑轻检查，不读图片内容。

    Returns:
        ``{"ref","report","lines"}``。
    """
    config = DatasetConfig.load_by_name(name)
    with start_run("data", dataset=name) as run:
        source = convert_service.read_source(config)
        samples = _keep_detected(source.samples, config)
        run.add_input("raw", fingerprints.raw_fingerprint(paths.raw_dir(config.source.get("dir") or name)))
        report = validator.run(samples, config, gate="pre", light=light)
        fileio.write_json(run.path("report.json"), report.to_dict())
        run.note(
            issues=len(report.issues),
            errors=report.errors,
            warnings=report.warnings,
            samples=len(samples),
        )
        return {"ref": run.ref, "report": report, "lines": describe(report, len(samples))}


def prepare(name: str) -> dict:
    """生成一个可以拿去训练的版本。

    Args:
        name: 数据集名。

    Returns:
        ``{"ref","version","label","lines","created","data_yaml"}``。

    Raises:
        OdpError: 前置质检发现了清洗处理不了的错误，这次不生成版本（报告照样留下）。
    """
    config = DatasetConfig.load_by_name(name)
    raw = paths.raw_dir(config.source.get("dir") or name)
    if not raw.is_dir():
        raise OdpError(
            f"原始数据不在 {paths.display(raw)}",
            hint="把图片和标注放进去，里面怎么摆都可以",
        )
    settings_fp = fingerprints.settings_fingerprint(config.to_dict())
    processing_fp = fingerprints.processing_fingerprint()
    with start_run("data", dataset=name) as run:
        raw_fp = fingerprints.raw_fingerprint(raw)
        run.add_input("raw", raw_fp)
        combined = fingerprints.dataset_fingerprint(raw_fp, settings_fp, processing_fp)
        version_id = fingerprints.short(combined)
        existing = [v for v in version.list_versions(name) if v.version == version_id]
        if existing:
            logs.info("版本 %s 已存在，直接复用", version_id)
            run.note(action="prepare", version=version_id, created=False)
            label = existing[0].label
            return {
                "ref": run.ref,
                "version": version_id,
                "label": label,
                "created": False,
                "data_yaml": str(existing[0].data_yaml()),
                "lines": [f"数据集 {name} 的版本：{version_id}（已存在，直接复用）", f"data.yaml：{paths.display(existing[0].data_yaml())}"],
            }

        source = convert_service.read_source(config)
        samples = _keep_detected(source.samples, config)
        pre = validator.run(samples, config, gate="pre")
        cleaned, stats = cleaner.apply(samples, pre, config)
        fileio.write_json(run.path("report.json"), {**pre.to_dict(), "clean": stats})
        blocking = [i for i in pre.issues if i.severity == "error" and not i.executed]
        if blocking:
            detail = "；".join(f"{i.check} {i.sample or ''} {i.message}" for i in blocking[:5])
            raise OdpError(
                f"前置质检发现了 {len(blocking)} 个清洗处理不了的错误：{detail}",
                hint="要么改数据，要么在配置的 clean 段写明怎么处理；报告已经写进这次运行目录",
            )

        split_report = split_service.run(cleaned, config)
        cleaned, background = _limit_background(cleaned, split_report.split, config)
        if background:
            split_report.warnings.append(
                f"注意：训练集里去掉了 {background} 张没有目标的背景图（max_background={config.split.get('max_background')}）"
            )
        directory = paths.processed_dir(name) / version_id
        directory.mkdir(parents=True, exist_ok=True)
        exported = exporter.export_yolo(
            cleaned,
            split_report.split,
            directory / version.EXPORT / "yolo",
            classes=config.classes,
            display_names=config.display_names,
        )
        assignment = {sid: part for sid, part in split_report.split.assignment.items() if sid in {s.id for s in cleaned}}
        post = validator.run(cleaned, config, gate="post", assignment=assignment)
        info = _info(name, config, cleaned, split_report.split, split_report, pre, post, stats, raw_fp, settings_fp, processing_fp, combined, exported, run.ref, raw)
        made = version.create_version(name, version=version_id, info=info, samples=cleaned, split=split_report.split)
        info["fingerprints"]["export"] = version.fingerprint_of_export(made).replace("fp1:sha256:", "")
        fileio.write_json(made.path("dataset.json"), info)
        fileio.write_json(run.path("report.json"), {**pre.to_dict(), "post": post.to_dict(), "clean": stats})
        run.note(action="prepare", version=version_id, created=True, images=exported["images"], objects=exported["objects"])
        run.add_input("dataset", made.label)
        return {
            "ref": run.ref,
            "version": version_id,
            "label": made.label,
            "created": True,
            "data_yaml": exported["data_yaml"],
            "lines": describe_prepare(config, made, split_report, exported, pre, post, stats),
        }


def convert(name: str, to: str) -> dict:
    """换一种格式（确认数据读得对不对时最有用）。"""
    with start_run("data", dataset=name) as run:
        result = convert_service.convert_dataset(name, to)
        run.note(**{k: result[k] for k in ("images", "objects")})
        run.add_input("dataset", name)
        return {**result, "ref": run.ref}


def describe(report: Report, samples: int) -> list[str]:
    """质检报告的几行文字。"""
    lines = [
        f"共 {report.errors} 个错误、{report.warnings} 个警告、{report.notes} 个提示（样本 {samples} 张）"
    ]
    for issue in report.issues[:20]:
        mark = "（会执行）" if issue.executed else ""
        lines.append(f"  {issue.severity}  {issue.check}  {issue.sample or '—'}  {issue.message}{mark}")
    if len(report.issues) > 20:
        lines.append(f"  ……其余 {len(report.issues) - 20} 条见 report.json")
    return lines


def describe_prepare(
    config: DatasetConfig,
    made: version.DatasetVersion,
    split_report: split_service.SplitReport,
    exported: dict,
    pre: Report,
    post: Report,
    stats: dict,
) -> list[str]:
    """prepare 的几行文字：版本号、份数表、data.yaml、质检。"""
    lines = [
        f"数据集 {config.name} 的版本：{made.version}（新生成）",
        f"  划分：{split_report.split.method} {split_report.split.params}",
    ]
    head = ["份", "图片", *config.classes]
    rows = []
    for part in ("train", "val", "test"):
        counts = split_report.table.get(part, {})
        rows.append([part, counts.get("images", 0), *[counts.get(c, 0) for c in config.classes]])
    widths = [max(len(str(r[i])) for r in [head, *rows]) for i in range(len(head))]
    lines.extend(
        "  " + "  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)).rstrip()
        for row in [head, *rows]
    )
    lines.append(f"  data.yaml：{paths.display(Path(exported['data_yaml']))}")
    lines.append(
        f"  质检：{pre.errors} 个错误、{pre.warnings} 个警告；清洗了 {stats['cleaned']} 处，"
        f"丢弃了 {stats['dropped_samples']} 个样本；后置检查 {post.errors} 个错误、{post.warnings} 个警告"
    )
    lines.extend(f"  {warning}" for warning in split_report.warnings)
    return lines


def _keep_detected(samples: list[Sample], config: DatasetConfig) -> list[Sample]:
    """只保留要检测的类别；其余当成背景。"""
    keep = set(config.kept_classes())
    if keep == set(config.classes):
        return samples
    result = []
    for sample in samples:
        objects = tuple(o for o in sample.objects if o.cls in keep)
        status = sample.status
        if sample.status == "labeled" and not objects:
            status = STATUS_NO_OBJECTS
        result.append(
            Sample(sample.id, sample.width, sample.height, status, objects, sample.path, dict(sample.meta))
        )
    return result


def _limit_background(
    samples: list[Sample],
    split: Split,
    config: DatasetConfig,
) -> tuple[list[Sample], int]:
    """限制训练集里背景图的比例。验证集和测试集一张不动，它们的分布要真实。"""
    ratio = float(config.split.get("max_background") or 1.0)
    if ratio >= 1.0:
        return samples, 0
    train = [s for s in samples if split.part(s.id) == "train"]
    empty = [s for s in train if s.empty]
    total = len(train)
    allowed = int(total * ratio / (1 + ratio)) if ratio < 1 else total  # 背景图占比不超过 ratio/(1+ratio)
    if len(empty) <= allowed:
        return samples, 0
    drop = {s.id for s in empty[: len(empty) - allowed]}
    kept = [s for s in samples if s.id not in drop]
    for sid in drop:
        split.assignment.pop(sid, None)
    return kept, len(drop)


def _info(
    name: str,
    config: DatasetConfig,
    samples: list[Sample],
    split: Split,
    split_report: split_service.SplitReport,
    pre: Report,
    post: Report,
    stats: dict[str, int],
    raw_fp: str,
    settings_fp: str,
    processing_fp: str,
    combined: str,
    exported: dict[str, Any],
    run_ref: str,
    raw: Path,
) -> dict:
    """dataset.json 的内容：来历、处理设置、份数、质检结论。"""
    per_class: dict[str, dict[str, int]] = {c: {} for c in config.classes}
    for part in ("train", "val", "test"):
        counts = split_report.table.get(part, {})
        for cls in config.classes:
            per_class[cls][part] = counts.get(cls, 0)
    return {
        "dataset": name,
        "created_at": stamp(),
        "settings": config.to_dict(),
        "fingerprints": {
            "raw": raw_fp,
            "settings": settings_fp,
            "processing": processing_fp,
            "dataset": combined,
            "export": "",
        },
        "raw_dir": paths.display(raw),
        "split": {
            "method": split.method,
            "params": split.params,
            "counts": split.counts(),
        },
        "counts": split.counts(),
        "classes": per_class,
        "quality": {
            "issues": len(pre.issues) + len(post.issues),
            "errors": pre.errors + post.errors,
            "warnings": pre.warnings + post.warnings,
            "cleaned": stats.get("cleaned", 0),
            "dropped_samples": stats.get("dropped_samples", 0),
            "dropped_objects": stats.get("dropped_objects", 0),
            "clipped": stats.get("clipped", 0),
            "report": paths.display(paths.runs_dir() / run_ref / "report.json"),
        },
        "export": {"yolo": "export/yolo", **{k: exported[k] for k in ("images", "objects", "missing")}},
        "warnings": split_report.warnings,
        "run": run_ref,
    }
