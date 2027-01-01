"""把错在哪分成五类：漏检、重复框、类别错、定位不准、背景误报。

分错的目的是能照着改：漏检多就是召回不够（阈值高、数据少、目标小），
背景误报多就是精确率不够（阈值低、负样本少），类别错多就要补难分的样本，
定位不准多则说明框画得松或者标签本身不一致。

判定顺序：先不看类别、只按位置把预测和真实框配上（IoU 到阈值就算同一个目标），
配上之后再回头看类别对不对、框得紧不紧。这样“框对了但叫错名字”不会被算成漏检 + 误报。
"""

from __future__ import annotations

import numpy as np

from odplatform.eval import metrics

#: 五类错误的固定顺序，表格和样例图都按这个顺序。
ERRORS = ("missed", "duplicate", "wrong_class", "bad_location", "background")

#: 错误种类 → 给人看的名字。
ERROR_TEXT = {
    "missed": "漏检",
    "duplicate": "重复框",
    "wrong_class": "类别错",
    "bad_location": "定位不准",
    "background": "背景误报",
}

#: IoU 到了这个数就不算“定位不准”了。
LOCATION_IOU = 0.75


def cases(
    predictions: dict[str, list[dict]],
    ground_truth: dict[str, list[dict]],
    *,
    iou_threshold: float = 0.45,
    conf: float = 0.25,
) -> list[dict]:
    """逐个错误列出来，画样例图和统计都从这里走。

    Args:
        predictions: image_id → [{"cls", "conf", "box"}]。
        ground_truth: image_id → [{"cls", "box"}]。
        iou_threshold: 多大的 IoU 算配上了。
        conf: 只算置信度不低于这个数的预测；低于它的不参与判定，也就不会算成误报。

    Returns:
        每一项是 ``{"kind", "image", "cls", "box", "size", "truth", "pred", "conf"}``：
        ``kind`` 见 ``ERRORS``，``cls`` 是归责的类别（背景误报归预测类别），
        ``box`` 是画图时该标红的那个框，``size`` 是出错那个目标按面积分的大小档
        （背景误报按预测框算）。
    """
    found: list[dict] = []
    for image_id in set(ground_truth) | set(predictions):
        objects = [
            {"cls": str(row["cls"]), "box": _box(row["box"])}
            for row in ground_truth.get(image_id, [])
        ]
        kept = [
            {
                "cls": str(row["cls"]),
                "conf": float(row.get("conf") or 0.0),
                "box": _box(row["box"]),
            }
            for row in predictions.get(image_id, [])
            if float(row.get("conf") or 0.0) >= conf
        ]
        kept.sort(key=lambda row: -row["conf"])
        found.extend(_judge(kept, objects, image_id, iou_threshold))
    return found


def classify(
    predictions: dict[str, list[dict]],
    ground_truth: dict[str, list[dict]],
    *,
    iou_threshold: float = 0.45,
    conf: float = 0.25,
) -> dict:
    """统计五类错误：总数、每类、按大小、以及错配的类别对。

    Args:
        predictions: image_id → [{"cls", "conf", "box"}]。
        ground_truth: image_id → [{"cls", "box"}]。
        iou_threshold: 多大的 IoU 算配上了。
        conf: 只算置信度不低于这个数的预测。

    Returns:
        - ``totals``：五类错误各多少个。
        - ``per_class``：类别 → 五类错误各多少个；四类“没检好”的错误归真实类别，
          背景误报归预测类别。
        - ``by_size``：small / medium / large → 五类错误各多少个，按出错那个框的面积分档。
        - ``wrong_pairs``：``[{"truth", "pred", "count"}]``，把哪一类叫成了哪一类，多的在前。
    """
    items = cases(predictions, ground_truth, iou_threshold=iou_threshold, conf=conf)
    classes = _classes(ground_truth, predictions)
    totals = dict.fromkeys(ERRORS, 0)
    per_class = {cls: dict.fromkeys(ERRORS, 0) for cls in classes}
    by_size = {size: dict.fromkeys(ERRORS, 0) for size in metrics.SIZES}
    pairs: dict[tuple[str, str], int] = {}

    for item in items:
        kind = item["kind"]
        totals[kind] += 1
        per_class.setdefault(item["cls"], dict.fromkeys(ERRORS, 0))[kind] += 1
        by_size[item["size"]][kind] += 1
        if kind == "wrong_class":
            key = (item["truth"], item["pred"])
            pairs[key] = pairs.get(key, 0) + 1

    wrong_pairs = [
        {"truth": truth, "pred": pred, "count": count}
        for (truth, pred), count in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {"totals": totals, "per_class": per_class, "by_size": by_size, "wrong_pairs": wrong_pairs}


def _judge(
    preds: list[dict],
    objects: list[dict],
    image_id: str,
    iou_threshold: float,
) -> list[dict]:
    """一张图里的判定。``preds`` 已按分数降序，且已过置信度下限。"""
    if not objects:
        return [_item("background", image_id, pred["cls"], pred["box"], pred, None) for pred in preds]

    boxes = np.asarray([obj["box"] for obj in objects], dtype=float)
    picked: list[list[int]] = [[] for _ in objects]
    for index, pred in enumerate(preds):
        scores = metrics.iou_matrix(np.asarray([pred["box"]], dtype=float), boxes)[0]
        best = int(np.argmax(scores))
        if scores[best] >= iou_threshold:
            picked[best].append(index)

    found: list[dict] = []
    primary: dict[int, int] = {}  # 真实框 → 代表它的那个预测
    for position, obj in enumerate(objects):
        got = picked[position]
        if not got:
            found.append(_item("missed", image_id, obj["cls"], obj["box"], None, obj["cls"]))
            continue
        same = [index for index in got if preds[index]["cls"] == obj["cls"]]
        if same:
            chosen = max(same, key=lambda index: _iou(preds[index]["box"], obj["box"]))
            primary[position] = chosen
            if _iou(preds[chosen]["box"], obj["box"]) < LOCATION_IOU:
                found.append(
                    _item(
                        "bad_location",
                        image_id,
                        obj["cls"],
                        preds[chosen]["box"],
                        preds[chosen],
                        obj["cls"],
                        obj["box"],
                    )
                )
        else:
            chosen = max(got, key=lambda index: _iou(preds[index]["box"], obj["box"]))
            primary[position] = chosen
            found.append(
                _item(
                    "wrong_class",
                    image_id,
                    obj["cls"],
                    preds[chosen]["box"],
                    preds[chosen],
                    obj["cls"],
                    obj["box"],
                )
            )
        for index in got:
            if index != primary[position]:
                found.append(
                    _item(
                        "duplicate",
                        image_id,
                        obj["cls"],
                        preds[index]["box"],
                        preds[index],
                        obj["cls"],
                        obj["box"],
                    )
                )

    used = {index for got in picked for index in got}
    for index, pred in enumerate(preds):
        if index not in used:
            found.append(_item("background", image_id, pred["cls"], pred["box"], pred, None))
    return found


def _item(
    kind: str,
    image_id: str,
    cls: str,
    box: list[float],
    pred: dict | None,
    truth: str | None,
    target: list[float] | None = None,
) -> dict:
    """攒一条错误。``target`` 是出错的那个真实框，大小档按它的面积算。"""
    return {
        "kind": kind,
        "image": image_id,
        "cls": cls,
        "box": box,
        "size": metrics.size_of(_area(target or box)),
        "truth": truth,
        "pred": pred["cls"] if pred else None,
        "conf": round(float(pred["conf"]), 4) if pred else None,
    }


def _classes(
    ground_truth: dict[str, list[dict]], predictions: dict[str, list[dict]]
) -> list[str]:
    """这份数据里出现过的类别：先按真实框的出场顺序，再补上只在预测里出现的。"""
    names: list[str] = []
    for rows in ground_truth.values():
        for row in rows:
            cls = str(row["cls"])
            if cls not in names:
                names.append(cls)
    for rows in predictions.values():
        for row in rows:
            cls = str(row["cls"])
            if cls not in names:
                names.append(cls)
    return names


def _iou(left: list[float], right: list[float]) -> float:
    """两个框的 IoU。"""
    return float(metrics.iou_matrix(np.asarray([left], dtype=float), np.asarray([right], dtype=float))[0][0])


def _area(box: list[float]) -> float:
    """一个框的面积。"""
    return float((box[2] - box[0]) * (box[3] - box[1]))


def _box(raw: list[float]) -> list[float]:
    """把一个框写成左上右下、正向的四个数。"""
    x1, y1, x2, y2 = (float(value) for value in raw)
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
