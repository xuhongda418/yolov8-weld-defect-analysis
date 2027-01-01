"""评估之后再看错在哪：统计五类错误、把典型错误画成图、把验证集阈值写回模型。

评估本身只回答“多好”，这里回答“错在哪、能不能改对”。图上的约定：
绿框是检对的，红框是这一条错误，橙框是被漏掉的真实框；标签用数据版本里的中文显示名。

阈值只能在验证集上选：只有 part 是 val 的那次评估才允许写回 model.json，
拿 test 选阈值等于把 test 当训练用，之后的成绩就不再是“没见过的新数据”。
"""

from __future__ import annotations

from pathlib import Path

from PIL import ImageDraw

from odplatform.common import draw as drawing
from odplatform.common import fileio, logs, naming, paths, runs
from odplatform.common.errors import ConfigError, DataError, NotFoundError
from odplatform.data.core import image as images
from odplatform.data.core import version as versions
from odplatform.data.core.model import Sample
from odplatform.eval import analysis, thresholds
from odplatform.models import catalog

PREDICTIONS = "predictions.jsonl"
METRICS = "metrics.json"
ERRORS = "errors"

#: 样例图上的三种颜色：对的、错的、漏掉的。
GREEN = (11, 128, 85)
RED = (198, 58, 94)
ORANGE = (191, 82, 4)


def run(
    eval_ref: str,
    *,
    apply_thresholds: bool = False,
    min_recall: float = 0.9,
    conf: float = 0.25,
    samples: int = 4,
) -> dict:
    """看一次评估错在哪，并按需把阈值写回模型。

    Args:
        eval_ref: 评估的引用，写成 ``数据集/eval/编号`` 或者只写编号前几位。
        apply_thresholds: 把这次选出来的每类阈值写进对应模型的 model.json。
        min_recall: 选阈值时的召回率下限。
        conf: 统计错误时只算置信度不低于这个数的预测。
        samples: 每种错误画几张样例图，0 表示不画。

    Returns:
        ``{"totals", "per_class", "by_size", "wrong_pairs", "thresholds", "samples_dir", "applied"}``；
        ``applied`` 为空字典表示这次没有写回阈值。

    Raises:
        ConfigError: 引用不是一次评估，或者在非验证集上要求写回阈值。
        NotFoundError: 这次评估缺 metrics.json 或 predictions.jsonl，或者模型找不到。
        DataError: 那次评估用的数据版本读不出来。
    """
    row = runs.find_run(eval_ref)
    if row.get("stage") != "eval":
        raise ConfigError(
            f"{eval_ref} 不是一次评估，而是 {row.get('stage')}",
            hint="评估的引用写成 数据集/eval/编号；编号用 odp runs list 查",
        )
    directory = Path(row["_dir"])
    metrics = _metrics(directory)
    version = _version(metrics, row)
    part = str(metrics.get("part") or "test")
    ground_truth, index = _truth(version, part)
    predicted = _predictions(directory / PREDICTIONS)

    report = analysis.classify(predicted, ground_truth, conf=conf)
    found = analysis.cases(predicted, ground_truth, conf=conf)
    names = _names(version, metrics)
    out_dir = directory / ERRORS
    drawn = _draw_samples(found, index, out_dir, samples, names)
    logs.info("五类错误共 %d 条，画了 %d 张样例图", sum(report["totals"].values()), drawn)

    classes = list(metrics.get("dataset_classes") or version.classes)
    picks = thresholds.select(predicted, ground_truth, classes, min_recall=min_recall)
    applied: dict = {}
    if apply_thresholds:
        applied = _apply(metrics, row, part, picks)

    return {
        "totals": report["totals"],
        "per_class": report["per_class"],
        "by_size": report["by_size"],
        "wrong_pairs": report["wrong_pairs"],
        "thresholds": picks,
        "samples_dir": paths.display(out_dir),
        "applied": applied,
    }


def _metrics(directory: Path) -> dict:
    """读这次评估的 metrics.json。"""
    path = directory / METRICS
    if not path.is_file():
        raise NotFoundError(
            f"这次评估没有 {METRICS}：{paths.display(directory)}",
            hint="评估没跑完或者被清理了，重新执行 odp eval run",
        )
    return fileio.read_json(path)


def _version(metrics: dict, row: dict):
    """metrics.json 里记的那一版数据。"""
    dataset, _, version = str(metrics.get("data") or "").partition("@")
    if not version:
        dataset, version = str(row.get("dataset") or ""), str(metrics.get("version") or "")
    if not dataset or not version:
        raise NotFoundError(
            "这次评估没有记下用的是哪一版数据",
            hint="用新版本重新评一次：odp eval run <模型> --part "
            f"{metrics.get('part') or 'test'}",
        )
    return versions.find_version(dataset, version)


def _truth(version, part: str) -> tuple[dict[str, list[dict]], dict[str, Sample]]:
    """这一份里能评的样本：真实框按图片收好，另外留一份身份 → 样本。"""
    where = version.split().assignment
    objects: dict[str, list[dict]] = {}
    index: dict[str, Sample] = {}
    for sample in version.samples():
        if where.get(sample.id, "train") != part or not sample.labeled:
            continue
        objects[sample.id] = [obj.to_dict() for obj in sample.objects]
        index[sample.id] = sample
    if not objects:
        raise DataError(
            f"{version.label} 的 {part} 里没有可评的样本",
            hint="那一份还是空的：先执行 odp data split 再 odp data prepare 生成新版本",
        )
    return objects, index


def _predictions(path: Path) -> dict[str, list[dict]]:
    """读评估时逐张写下的预测。"""
    if not path.is_file():
        raise NotFoundError(
            f"这次评估没有 {PREDICTIONS}：{paths.display(path)}",
            hint="评估没跑完或者文件被删了，重新执行 odp eval run",
        )
    result: dict[str, list[dict]] = {}
    for row in fileio.read_jsonl(path):
        image_id = str(row.get("image") or "")
        if not image_id:
            continue
        result[image_id] = [
            {
                "cls": str(item["cls"]),
                "conf": float(item.get("conf") or 0.0),
                "box": [float(value) for value in item["box"]],
            }
            for item in row.get("predictions") or []
        ]
    return result


def _names(version, metrics: dict) -> dict[str, str]:
    """中文显示名：先看数据版本的设置，没有就看评估时抄下来的那一份。"""
    names = {str(k): str(v) for k, v in (version.settings.get("display_names") or {}).items()}
    if names:
        return names
    return {str(k): str(v) for k, v in (metrics.get("display_names") or {}).items()}


def _apply(metrics: dict, row: dict, part: str, picks: dict[str, dict]) -> dict:
    """把选出来的阈值写进 model.json，并记下是从哪次评估来的。"""
    if part != "val":
        raise ConfigError(
            f"这次评估评的是 {part}，不能拿它选阈值",
            hint=(
                "阈值只能在验证集上选：先 odp eval run <模型> --part val，"
                "再对那次评估执行 odp eval errors <编号> --apply-thresholds"
            ),
        )
    model_ref = str(metrics.get("model") or "")
    if not model_ref:
        raise NotFoundError(
            "这次评估没有记下评的是哪个模型",
            hint="用新版本重新评一次：odp eval run <模型> --part val",
        )
    entry = catalog.get(model_ref)
    entry.card.thresholds = {cls: float(pick["threshold"]) for cls, pick in picks.items()}
    entry.card.thresholds_from = str(row.get("ref") or "")
    catalog.save_card(entry.card)
    logs.info(
        "阈值写回 %s：%s（来自 %s）",
        entry.card.display_name,
        "、".join(f"{cls} {value:.2f}" for cls, value in entry.card.thresholds.items()),
        entry.card.thresholds_from,
    )
    return {
        "model": entry.ref,
        "thresholds": dict(entry.card.thresholds),
        "thresholds_from": entry.card.thresholds_from,
    }


def _draw_samples(
    found: list[dict],
    index: dict[str, Sample],
    out_dir: Path,
    limit: int,
    names: dict[str, str],
) -> int:
    """每种错误挑前几张图，各画一张样例。返回画成了几张。"""
    if limit <= 0:
        return 0
    by_image: dict[str, list[dict]] = {}
    for case in found:
        by_image.setdefault(case["image"], []).append(case)
    written = 0
    for kind in analysis.ERRORS:
        folder = fileio.ensure_dir(out_dir / kind)
        picked: list[str] = []
        for case in found:
            if case["kind"] != kind or case["image"] in picked:
                continue
            picked.append(case["image"])
            if len(picked) > limit:
                break
            sample = index.get(case["image"])
            if sample is None:
                continue
            if _render(sample, case, by_image[case["image"]], names, folder, len(picked)):
                written += 1
    return written


def _render(
    sample: Sample,
    case: dict,
    siblings: list[dict],
    names: dict[str, str],
    folder: Path,
    number: int,
) -> bool:
    """画一张样例图：绿是检对的，红是这一条错误，橙是漏掉的真实框。"""
    source = Path(sample.path)
    if not source.is_file():
        logs.warning("原图不在了，这张跳过：%s", sample.id)
        return False
    canvas = images.load_rgb(source)
    pen = ImageDraw.Draw(canvas)
    font = drawing.find_font(drawing.font_size_for(*canvas.size))
    line = drawing.thickness_for(*canvas.size)
    missed = {tuple(item["box"]) for item in siblings if item["kind"] == "missed"}
    for obj in sample.objects:
        box = obj.box.to_list()
        if tuple(box) in missed:
            _mark(pen, box, f"漏检 {_name(names, obj.cls)}", ORANGE, font, line, canvas.size[1])
        else:
            _mark(pen, box, f"正确 {_name(names, obj.cls)}", GREEN, font, line, canvas.size[1])
    _mark(pen, case["box"], _label(case, names), RED, font, line, canvas.size[1])
    name = naming.safe_filename(str(Path(sample.id).with_suffix("")), fallback="sample")
    canvas.save(folder / f"{number:02d}-{name}.png")
    return True


def _label(case: dict, names: dict[str, str]) -> str:
    """红框上的字：错在哪、哪一类，带不带分数。"""
    text = f"{analysis.ERROR_TEXT[case['kind']]} {_name(names, case['cls'])}"
    if case["kind"] == "wrong_class":
        return (
            f"{analysis.ERROR_TEXT['wrong_class']} "
            f"{_name(names, case['truth'])} 叫成 {_name(names, case['pred'])}"
        )
    if case["conf"] is not None and case["kind"] != "missed":
        return f"{text} {case['conf']:.2f}"
    return text


def _mark(pen: ImageDraw.ImageDraw, box: list[float], text: str, color, font, line: int, height: int) -> None:
    """画一个框，标签贴在框的左上角外面。"""
    x1, y1, x2, y2 = box
    pen.rectangle((x1, y1, x2, y2), outline=color, width=line)
    text_width, text_height = drawing.text_size(font, text)
    top = max(0, min(y1 - text_height - 6, height - text_height - 6))
    pen.rectangle((x1, top, x1 + text_width + 6, top + text_height + 6), fill=color)
    pen.text((x1 + 3, top + 3), text, fill=(255, 255, 255), font=font)


def _name(names: dict[str, str], cls: str) -> str:
    """类别名 → 中文显示名。"""
    return names.get(cls, cls)
