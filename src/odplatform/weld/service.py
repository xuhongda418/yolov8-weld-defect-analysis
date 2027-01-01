"""焊缝分析服务：从一次推理结果出发，算出展开位置、区段分布和整批质量。

一条焊缝的流程是：
推理结果（detections.jsonl）→ 确定焊缝 ROI → 每个缺陷投影到纵向轴 → 判区段与左右 →
汇总成 analysis.json；多条焊缝放在一起，再做区段统计、热力图、帕累托和报告。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.common import fileio, paths, runs
from odplatform.common.errors import ConfigError, NotFoundError, UsageError
from odplatform.common.run import start_run
from odplatform.data.core.config import DatasetConfig
from odplatform.data.core.image import load_rgb
from odplatform.data.core.model import Box
from odplatform.weld import geometry, heatmap, quality, render
from odplatform.weld import roi as roi_module
from odplatform.weld import sections as section_module
from odplatform.weld import source as source_path
from odplatform.weld.unwrap import locate

ANALYSIS = "analysis.json"
SECTIONS = "sections.json"
QUALITY = "quality.json"
REPORT = "report.html"


def analyze(
    run_ref: str,
    *,
    batch: str = "",
    station: str = "",
    roi: str = "",
) -> dict:
    """分析一次推理运行的结果。

    Args:
        run_ref: 推理运行引用；也可以只写编号。
        batch: 批次号；不写就用数据集配置里的 source.batch。
        station: 工位；不写就用数据集配置里的 source.station。
        roi: 手动指定焊缝区域，写成 ``x,y,w,h``（像素）；不写就按配置的策略自动找。

    Raises:
        UsageError: 这次运行不是推理。
        NotFoundError: 运行里没有 detections.jsonl。
    """
    record = runs.find_run(run_ref)
    if record.get("stage") != "infer":
        raise UsageError(
            f"{record.get('ref')} 不是推理运行",
            hint="先用 odp infer run 配置名 跑一次推理，分析的是那次的结果",
        )
    run_path = Path(record["_dir"])
    frames_path = run_path / "detections.jsonl"
    if not frames_path.is_file():
        raise NotFoundError(
            f"{record.get('ref')} 里没有 detections.jsonl",
            hint="推理配置里的 outputs 要包含 {type: json}",
        )
    dataset = str(record.get("dataset") or "")
    config = DatasetConfig.load_by_name(dataset)
    scale = geometry.scale_of(config.mm_per_px, config.weld.get("geometry", {}).get("note", ""))
    frames = list(fileio.read_jsonl(frames_path))
    base = source_path.base_dir(run_path)

    with start_run("weld", dataset) as run:
        run.add_input("infer", record["ref"])
        run.add_input("dataset", config.name)
        records = [
            _one(config, scale, frame, index, batch=batch, station=station, roi=roi, run=record, base=base)
            for index, frame in enumerate(frames)
        ]
        analysis = {
            "dataset": dataset,
            "infer": record["ref"],
            "batch": batch,
            "station": station,
            "settings": {
                "sections": config.sections,
                "orientation": config.orientation,
                "mm_per_px": scale.mm_per_px,
                "lateral": dict(zip(("left", "right"), config.lateral_bounds(), strict=True)),
                "classes": config.classes,
                "display_names": config.display_names,
            },
            "totals": {
                "welds": len(records),
                "defects": sum(len(r["defects"]) for r in records),
                "weld_length_mm": round(sum(r["weld_length_mm"] for r in records), 2),
            },
            "records": records,
        }
        fileio.write_json(run.path(ANALYSIS), analysis)
        folder = run.path("unfold")
        for rec in records:
            (folder / f"{rec['index']:03d}.svg").write_text(
                render.unfold_svg(rec, sections=config.sections), encoding="utf-8"
            )
        run.note(
            welds=analysis["totals"]["welds"],
            defects=analysis["totals"]["defects"],
            sections=config.sections,
        )
        analysis["run"] = run.ref
    return analysis


def _one(
    config: DatasetConfig,
    scale: geometry.Scale,
    frame: dict,
    index: int,
    *,
    batch: str,
    station: str,
    roi: str,
    run,
    base: Path | None = None,
) -> dict:
    """算一条焊缝。"""
    source = str(frame.get("source") or "")
    path = source_path.resolve(source, base)
    area = _area_of(
        config,
        path,
        roi,
        source,
        int(frame.get("width") or 0),
        int(frame.get("height") or 0),
    )
    defects = []
    for det in frame.get("detections") or ():
        box = Box(*(float(v) for v in det.get("box") or (0, 0, 0, 0)))
        position = locate(
            box,
            roi=area,
            sections=config.sections,
            orientation=config.orientation,
            lateral_bounds=config.lateral_bounds(),
            scale=scale,
        )
        defects.append(
            {
                "cls": str(det.get("cls")),
                "conf": round(float(det.get("conf") or 0.0), 4),
                "box": box.to_list(),
                "area_px": round(box.area, 2),
                "area_mm2": round(scale.area(box.area), 4),
                "outside_roi": not area.contains(box),
                "position": position.to_dict(),
            }
        )
    long_px = area.width if config.orientation != "vertical" else area.height
    record = {
        "index": index,
        "weld_id": f"{run['run']}-{index:03d}",
        "infer": run["ref"],
        "image": source,
        "frame": int(frame.get("index") or index),
        "batch": batch or str(config.source.get("batch") or ""),
        "station": station or str(config.source.get("station") or ""),
        "width": int(frame.get("width") or 0),
        "height": int(frame.get("height") or 0),
        "roi": area.to_dict(),
        "orientation": config.orientation,
        "mm_per_px": scale.mm_per_px,
        "weld_length_mm": round(scale.length(long_px), 2),
        "weld_area_mm2": round(scale.area(area.area), 2),
        "defects": defects,
        "counts": _counts(defects, config.classes),
        "areas": {
            "total_px": round(sum(d["area_px"] for d in defects), 2),
            "total_mm2": round(sum(d["area_mm2"] for d in defects), 4),
        },
    }
    record["area_ratio"] = (
        round(record["areas"]["total_mm2"] / record["weld_area_mm2"], 6)
        if record["weld_area_mm2"]
        else 0.0
    )
    record["areas"]["ratio_as_weld"] = record["area_ratio"]
    record["grade"] = config.grade(len(defects), record["area_ratio"])
    summary = section_module.summarize([record], sections=config.sections, classes=config.classes)
    record["sections"] = summary["sections"]
    record["sides"] = summary["sides"]
    record["hot"] = section_module.hot_spots(summary["sections"])
    return record


def _counts(defects: list[dict], classes: list[str]) -> dict:
    """每类几个。"""
    result: dict[str, int] = {"total": len(defects)}
    for cls in classes:
        result[cls] = sum(1 for d in defects if d["cls"] == cls)
    return result


def _area_of(
    config: DatasetConfig,
    path: Path,
    roi: str,
    source: str,
    width: int = 0,
    height: int = 0,
) -> roi_module.ROI:
    """确定这条焊缝的 ROI：手动写的优先，其次是自动找，最后退回整图。"""
    if roi:
        parts = [float(v) for v in roi.replace("，", ",").split(",")]
        if len(parts) != 4:
            raise UsageError(
                f"--roi 要写成 x,y,w,h，现在是 {roi}",
                hint="例如 --roi 0,120,1600,260（像素）",
            )
        return roi_module.ROI(*parts, source="manual")
    strategy, params = config.roi()
    if strategy == "auto":
        params = {"orientation": config.orientation, **params}
    if path.is_file():
        try:
            image = load_rgb(path)
        except Exception:  # noqa: BLE001 - 图片读不出来时退化成整图，不中断整批分析
            image = None
        if image is not None:
            return roi_module.find(image, strategy, params, sample_id=source)
    return roi_module.ROI(0.0, 0.0, float(width or 1), float(height or 1), "full")


def records_of(*, dataset: str = "weld", batch: str = "", station: str = "") -> list[dict]:
    """把全部 weld 分析结果收在一起，可按批次、工位过滤。"""
    root = paths.runs_dir() / dataset / "weld"
    if not root.is_dir():
        return []
    records: list[dict] = []
    for path in sorted(root.glob(f"*/{ANALYSIS}"), reverse=True):
        try:
            data = fileio.read_json(path)
        except (OSError, ValueError):
            continue
        for record in data.get("records") or ():
            if batch and str(record.get("batch") or "") != batch:
                continue
            if station and str(record.get("station") or "") != station:
                continue
            records.append(record)
    return records


def _settings(dataset: str) -> DatasetConfig:
    """读数据集配置；没有配置时给一份最小的，让报告仍然能出。"""
    try:
        return DatasetConfig.load_by_name(dataset)
    except ConfigError:
        return DatasetConfig(name=dataset, classes=["porosity", "crack", "spatter"])


def sections_report(
    *,
    dataset: str = "weld",
    by: str = "batch",
    batch: str = "",
    station: str = "",
    top: int = 3,
) -> dict:
    """区段统计与高发区段。"""
    config = _settings(dataset)
    records = records_of(dataset=dataset, batch=batch, station=station)
    if not records:
        raise NotFoundError(
            f"数据集 {dataset} 还没有焊缝分析结果",
            hint="先 odp infer run 配置名，再 odp weld analyze 推理运行编号",
        )
    aggregate = section_module.aggregate(records, key=by, sections=config.sections, classes=config.classes)
    for group in aggregate["groups"].values():
        group["hot"] = section_module.hot_spots(group["sections"], top=top)
    overall = section_module.summarize(records, sections=config.sections, classes=config.classes)
    with start_run("weld", dataset) as run:
        run.add_input("analyses", len(records))
        payload = {
            "dataset": dataset,
            "by": by,
            "sections": config.sections,
            "overall": overall,
            "hot": section_module.hot_spots(overall["sections"], top=top),
            "groups": aggregate["groups"],
            "compare": section_module.compare(aggregate["groups"], sections=config.sections),
            "sides": section_module.side_counts(records),
            "welds": len(records),
        }
        fileio.write_json(run.path(SECTIONS), payload)
        payload["run"] = run.ref
        run.note(welds=len(records), groups=len(aggregate["groups"]), hot=[h["index"] for h in payload["hot"]])
    return payload


def heat_report(
    *,
    dataset: str = "weld",
    row_key: str = "batch",
    batch: str = "",
    station: str = "",
) -> dict:
    """缺陷区段热力图。"""
    config = _settings(dataset)
    records = records_of(dataset=dataset, batch=batch, station=station)
    if not records:
        raise NotFoundError(
            f"数据集 {dataset} 还没有焊缝分析结果",
            hint="先 odp weld analyze 生成分析结果",
        )
    grid = heatmap.matrix(records, sections=config.sections, row_key=row_key, classes=config.classes)
    with start_run("weld", dataset) as run:
        run.add_input("analyses", len(records))
        svg = heatmap.to_svg(grid, title=f"{dataset} 缺陷区段分布热力图（按{'批次' if row_key == 'batch' else '工位' if row_key == 'station' else '类别'}）")
        fileio.atomic_write_text(run.path("heatmap.svg"), svg)
        html = heatmap.to_html(grid, title=f"{dataset} 缺陷区段分布热力图")
        fileio.atomic_write_text(run.path("heatmap.html"), html)
        run.note(rows=len(grid["rows"]), max=grid["max"])
        return {"run": run.ref, "grid": grid, "svg": svg, "html": str(run.path("heatmap.html"))}


def quality_report(
    *,
    dataset: str = "weld",
    batch: str = "",
    station: str = "",
) -> dict:
    """质量统计：缺陷率、等级分布、帕累托。"""
    config = _settings(dataset)
    records = records_of(dataset=dataset, batch=batch, station=station)
    if not records:
        raise NotFoundError(
            f"数据集 {dataset} 还没有焊缝分析结果",
            hint="先 odp weld analyze 生成分析结果",
        )
    result = quality.summarize(
        records,
        classes=config.classes,
        grades=config.weld.get("grades") or [],
        display_names=config.display_names,
    )
    with start_run("weld", dataset) as run:
        run.add_input("analyses", len(records))
        result["run"] = run.ref
        fileio.write_json(run.path(QUALITY), result)
        fileio.atomic_write_text(run.path("pareto.svg"), quality.pareto_svg(result["pareto"]))
        run.note(welds=result["welds"], defect_rate=result["defect_rate"])
    return result


def report(*, dataset: str = "weld", by: str = "batch") -> dict:
    """生成一份完整的焊缝质量报告（HTML，可打印成 PDF）。"""
    config = _settings(dataset)
    records = records_of(dataset=dataset)
    if not records:
        raise NotFoundError(
            f"数据集 {dataset} 还没有焊缝分析结果",
            hint="先 odp weld analyze 生成分析结果",
        )
    sections_result = section_module.summarize(records, sections=config.sections, classes=config.classes)
    hot = section_module.hot_spots(sections_result["sections"], top=3)
    sections_result["hot"] = hot
    stats = quality.summarize(
        records,
        classes=config.classes,
        grades=config.weld.get("grades") or [],
        display_names=config.display_names,
    )
    grid = heatmap.matrix(records, sections=config.sections, row_key=by, classes=config.classes)
    with start_run("weld", dataset) as run:
        run.add_input("analyses", len(records))
        html = render.report_html(
            title=f"{dataset} 焊缝缺陷区段分布与质量报告",
            quality=stats,
            sections_result={"sections": sections_result["sections"], "hot": hot},
            heat_svg=heatmap.to_svg(grid),
            pareto_svg=quality.pareto_svg(stats["pareto"]),
            records=records,
            sections=config.sections,
            display_names=config.display_names,
        )
        fileio.atomic_write_text(run.path(REPORT), html)
        fileio.write_json(
            run.path(SECTIONS),
            {"overall": sections_result, "hot": hot, "welds": len(records), "by": by},
        )
        fileio.write_json(run.path(QUALITY), stats)
        run.note(welds=len(records), defect_rate=stats["defect_rate"], hot=[h["index"] for h in hot])
        return {
            "run": run.ref,
            "html": str(run.path(REPORT)),
            "quality": stats,
            "sections": sections_result,
            "hot": hot,
        }
