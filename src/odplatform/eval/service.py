"""评估服务：核对四件事、跑预测、算指标、留下两份文件。

“评估的 0.001 和推理阈值是两回事”在这里落地：跑预测时把 conf 放到 0.001，
所有分数都收下来算 AP——分数低的框也是模型给出的判断，不能先替它扔掉；
上线真正用的每类阈值另外在验证集上选，见 ``thresholds.py``。

预测逐张追加进 predictions.jsonl，边算边写：进程被杀也不会白跑前面那些图。
"""

from __future__ import annotations

from pathlib import Path

from odplatform.common import table
from odplatform.common import fileio, logs, naming, paths, perf
from odplatform.common.errors import ConfigError, DataError, OdpError
from odplatform.common.run import start_run
from odplatform.data.core import version as versions
from odplatform.data.core.model import Sample
from odplatform.eval import compare, gate
from odplatform.eval import metrics as measures
from odplatform.models import catalog
from odplatform.models import predictor as predictors

PREDICTIONS = "predictions.jsonl"
METRICS = "metrics.json"

#: 核对没通过时给的改法，一句话把四条都说清。
HINT = (
    "任何一项不对就不评：权重对不上就恢复原权重或重新训练；"
    "数据版本被动过就重新执行 odp data prepare；"
    "类别表不一致就按同一份配置重新生成数据；"
    "确实要评别的数据就加 --allow-other-data"
)


def run(
    model: str,
    *,
    part: str = "test",
    predictor: str = "",
    data: str = "",
    allow_other_data: bool = False,
    conf: float = 0.001,
    iou: float = 0.45,
    imgsz: int = 0,
    batch: int = 8,
) -> dict:
    """评一次模型。

    Args:
        model: 模型别名、训练引用、显示名或编号。
        part: 评哪一份，默认 test；val 用来选阈值。
        predictor: 临时换预测器后端；不写就用模型自己的。
        data: 要评的数据，写法 ``数据集@版本`` 或只写版本；不写就是训练时那一版。
        allow_other_data: 允许评和训练不是同一版的数据。
        conf: 置信度下限，默认 0.001（评估时全收；它和推理阈值是两回事）。
        iou: NMS 的 IoU 下限。
        imgsz: 输入尺寸；0 表示用训练时的。
        batch: 一批几张。

    Returns:
        ``{"ref", "dir", "metrics", "lines"}``；``lines`` 是给人看的几行，
        打印由命令行负责，这里只返回。

    Raises:
        ConfigError: 份名、conf、iou、imgsz、batch 写错。
        OdpError: 评估前的四道核对有一项没过。
        DataError: 这一份里没有可评的样本，或者原图不在了。
    """
    if part not in gate.PARTS:
        raise ConfigError(
            f"part 只能是 {' 或 '.join(gate.PARTS)}，写的是 {part}",
            hint="成绩要在没见过的那一份上算：val 用来选阈值，test 用来报成绩",
        )
    if not 0 < conf < 1:
        raise ConfigError(
            f"conf 要在 0 和 1 之间，写的是 {conf}",
            hint="评估时用 0.001，把分数低的框也收下来算 AP；推理阈值另由 errors 在验证集上选",
        )
    if not 0 < iou < 1:
        raise ConfigError(f"iou 要在 0 和 1 之间，写的是 {iou}", hint="NMS 常用 0.45 或 0.5")
    if imgsz < 0:
        raise ConfigError(f"imgsz 不能是负数，写的是 {imgsz}", hint="0 表示沿用训练时的输入尺寸")
    if batch < 1:
        raise ConfigError(f"batch 至少是 1，写的是 {batch}", hint="显存不够就调小，一般 8 或 16")

    entry = catalog.find_model(model)
    card = entry.card
    version = _resolve(card, data)
    with start_run("eval", dataset=card.dataset_name) as run:
        run.add_input("model", entry.ref)
        run.add_input("dataset", version.label)
        issues = gate.check(
            entry, part=part, data_label=version.label, allow_other_data=allow_other_data
        )
        blocking = gate.blocking(issues)
        if blocking:
            raise OdpError("评估前核对没通过：" + "；".join(blocking), hint=HINT)
        for note in issues:
            logs.info("%s", note)

        classes = list(card.classes)
        chosen, skipped = _samples(version, part)
        logs.info(
            "要评 %s 的 %s：%d 张（跳过未标注 %d 张），%d 个类别",
            version.label,
            part,
            len(chosen),
            skipped,
            len(classes),
        )
        _require_images(chosen)

        engine = predictors.build(card, backend=predictor, conf=conf, iou=iou, imgsz=imgsz or None)
        ground_truth = {sample.id: [obj.to_dict() for obj in sample.objects] for sample in chosen}
        predictions: dict[str, list[dict]] = {}
        target = run.dir / PREDICTIONS
        for offset in range(0, len(chosen), batch):
            chunk = chosen[offset : offset + batch]
            with perf.timer("predict"):
                results = engine.predict([Path(sample.path) for sample in chunk])
            for sample, detections in zip(chunk, results, strict=True):
                rows = [detection.to_dict() for detection in detections]
                predictions[sample.id] = rows
                fileio.append_jsonl(
                    target,
                    {
                        "image": sample.id,
                        "width": sample.width,
                        "height": sample.height,
                        "path": naming.rel(Path(sample.path), paths.get_workspace()),
                        "predictions": rows,
                    },
                )
        logs.info("预测写完：%s", paths.display(target))

        result = measures.evaluate_all(predictions, ground_truth, classes)
        payload = {
            "ref": run.ref,
            "part": part,
            "model": entry.ref,
            "model_name": card.display_name,
            "predictor": predictor or card.predictor,
            "data": version.label,
            "version": version.version,
            "conf": conf,
            "iou": iou,
            "imgsz": imgsz or card.imgsz,
            "batch": batch,
            "images": result["images"],
            "objects": result["objects"],
            "mAP50": result["mAP50"],
            "mAP50-95": result["mAP50-95"],
            "per_class": result["per_class"],
            "by_size": result["by_size"],
            "confusion": result["confusion"],
            "skipped_unlabeled": skipped,
            "dataset_classes": classes,
            "display_names": dict(card.display_names),
            "created_at": naming.stamp(),
        }
        payload["comparable"] = compare.comparable_key(payload)
        metrics_path = fileio.write_json(run.dir / METRICS, payload)
        run.note(
            **{
                "mAP50": payload["mAP50"],
                "mAP50-95": payload["mAP50-95"],
                "images": payload["images"],
                "objects": payload["objects"],
            }
        )
        return {
            "ref": run.ref,
            "dir": run.dir.as_posix(),
            "metrics": payload,
            "lines": describe(payload, predictions=target, metrics=metrics_path),
        }


def describe(payload: dict, *, predictions: Path, metrics: Path) -> list[str]:
    """把一次评估写成人看的几行。

    Args:
        payload: 写进 metrics.json 的那份内容。
        predictions: predictions.jsonl 的位置。
        metrics: metrics.json 的位置。

    Returns:
        依次是模型与数据、指标、每类表、按大小表、混淆矩阵、两个文件的位置。
    """
    names = {str(key): str(value) for key, value in (payload.get("display_names") or {}).items()}
    classes = [str(cls) for cls in payload.get("dataset_classes") or []]
    per_class = payload.get("per_class") or {}
    lines = [
        f"模型 {payload.get('model_name') or payload.get('model')}（{payload.get('model')}）",
        f"数据 {payload.get('data')}  {payload.get('part')}  预测器 {payload.get('predictor')}",
        f"conf {payload.get('conf')}  iou {payload.get('iou')}  imgsz {payload.get('imgsz')}",
        (
            f"mAP50 {float(payload.get('mAP50') or 0):.4f}  "
            f"mAP50-95 {float(payload.get('mAP50-95') or 0):.4f}  "
            f"{payload.get('images')} 张  {payload.get('objects')} 个目标"
        ),
        "",
    ]
    rows = [
        [
            _title(names, cls),
            per_class[cls]["gt"],
            per_class[cls]["pred"],
            f"{float(per_class[cls]['AP50']):.3f}",
            f"{float(per_class[cls]['AP50-95']):.3f}",
        ]
        for cls in classes
        if cls in per_class
    ]
    lines.extend(table.format_table(["类别", "目标", "预测", "AP50", "AP50-95"], rows, right=(1, 2, 3, 4)))

    size_text = {"small": "小", "medium": "中", "large": "大"}
    rows = [
        [size_text.get(size, size), item["gt"], f"{float(item['AP50']):.3f}", f"{float(item['AP50-95']):.3f}"]
        for size, item in (payload.get("by_size") or {}).items()
    ]
    lines.append("")
    lines.extend(table.format_table(["按大小", "目标", "AP50", "AP50-95"], rows, right=(1, 2, 3)))

    confusion = payload.get("confusion") or {}
    labels = [names.get(str(label), str(label)) for label in confusion.get("labels") or []]
    if labels:
        lines.append("")
        lines.append("混淆矩阵（行是预测，列是真实）：")
        rows = [[labels[index], *row] for index, row in enumerate(confusion.get("matrix") or [])]
        lines.extend(
            table.format_table(["预测＼真实", *labels], rows, right=tuple(range(1, len(labels) + 1)))
        )
    lines.extend(["", f"预测：{paths.display(predictions)}", f"指标：{paths.display(metrics)}"])
    return lines


def _resolve(card, data: str):
    """这次评哪一版数据：默认是训练时那一版。

    Args:
        card: 模型说明，里面记着训练用的数据集和版本。
        data: 写法 ``数据集@版本`` 或只写版本；空字符串表示训练时那一版。

    Returns:
        找到的数据集版本。

    Raises:
        NotFoundError: 那一版不存在，或者编号对上了好几个。
    """
    dataset, version = card.dataset_name, card.dataset_version
    text = (data or "").strip()
    if text:
        dataset, _, version = text.partition("@")
        if not version:
            dataset, version = card.dataset_name, dataset
    return versions.find_version(dataset, version)


def _samples(version, part: str) -> tuple[list[Sample], int]:
    """这一份里能评的样本，以及因为没标注而跳过的张数。

    Args:
        version: 数据集版本。
        part: train、val 或 test。

    Returns:
        （能评的样本，跳过的张数）。

    Raises:
        DataError: 这一份里一张能评的都没有。
    """
    where = version.split().assignment
    chosen: list[Sample] = []
    skipped = 0
    for sample in version.samples():
        if where.get(sample.id, "train") != part:
            continue
        if not sample.labeled:
            skipped += 1
            continue
        chosen.append(sample)
    if not chosen:
        raise DataError(
            f"{version.label} 的 {part} 里没有可评的样本",
            hint="那一份是空的，或者全都没标注：先执行 odp data split、把没标的标完，再 odp data prepare",
        )
    return chosen, skipped


def _require_images(chosen: list[Sample]) -> None:
    """原图必须都在，不然预测跑不出来。

    Raises:
        DataError: 有样本的原图不见了。
    """
    missing = [sample.id for sample in chosen if not Path(sample.path).is_file()]
    if not missing:
        return
    raise DataError(
        f"{len(missing)} 张原图不在了，例如 {missing[0]}",
        hint="原图被移走或改名了：放回原来的位置，或者重新执行 odp data prepare 生成一份可用的版本",
    )


def _title(names: dict[str, str], cls: str) -> str:
    """类别列：有中文就写成“焊缝气孔 porosity”。"""
    name = names.get(cls, "")
    return f"{name} {cls}" if name and name != cls else cls
