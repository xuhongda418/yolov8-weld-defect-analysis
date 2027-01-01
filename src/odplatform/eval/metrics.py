"""COCO 口径的检测指标：每类 AP、按大小分组、混淆矩阵。

两件容易混的事在这里分清：

- 评估时把所有分数的预测都收下（service 里用 conf 0.001），这跟推理阈值是两回事。
  评估要把“检得出来但分数低”的那部分也算进去，否则分数被自己截断了，AP 不再是 AP。
- 真正的推理阈值只在验证集上选，见 ``thresholds.py``；它和这里的 AP 用的是同一份预测，
  但一个是“模型本来有多好”，一个是“上线时该从多少分开始收”。

全部用 numpy 加标准库算，不依赖 pycocotools。
"""

from __future__ import annotations

import numpy as np

#: 一个预测和真实框的 IoU 到多少算命中。
IOU_THRESHOLD = 0.5

#: 混淆矩阵用的匹配下限（比算 AP 松一点，才看得出错在哪一类）。
CONFUSION_IOU = 0.45

#: 混淆矩阵只收置信度不低于这个数的预测。
CONFUSION_CONF = 0.25

#: 目标大小，按 COCO 的面积区间分。
SIZES = ("small", "medium", "large")
AREA_SMALL = 32.0 * 32.0
AREA_MEDIUM = 96.0 * 96.0

#: 101 点插值算 AP。
RECALL_POINTS = 101

#: 混淆矩阵里的背景行/列。
BACKGROUND = "背景"


def iou_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """两组框两两之间的 IoU。

    Args:
        left: (n, 4) 的框数组，x1、y1、x2、y2。
        right: (m, 4) 的框数组。

    Returns:
        (n, m) 的 IoU 矩阵；并集为 0 时记 0。
    """
    if not len(left) or not len(right):
        return np.zeros((len(left), len(right)), dtype=float)
    lt = np.maximum(left[:, None, :2], right[None, :, :2])
    rb = np.minimum(left[:, None, 2:], right[None, :, 2:])
    wh = np.clip(rb - lt, 0.0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = areas(left)[:, None] + areas(right)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def areas(boxes: np.ndarray) -> np.ndarray:
    """一组框的面积。"""
    if not len(boxes):
        return np.zeros(0, dtype=float)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1], 0.0, None
    )


def size_of(area: float) -> str:
    """面积落在哪一档：small < 32²，medium < 96²，其余是 large。"""
    if area < AREA_SMALL:
        return "small"
    if area < AREA_MEDIUM:
        return "medium"
    return "large"


def truth_by_class(ground_truth: dict[str, list[dict]]) -> dict[str, dict[str, np.ndarray]]:
    """把真实框按类别、图片整理成数组。

    Args:
        ground_truth: image_id → [{"cls", "box"}]。

    Returns:
        类别 → 图片 → (n, 4) 的框数组。
    """
    rows: dict[str, dict[str, list[list[float]]]] = {}
    for image_id, objects in ground_truth.items():
        for obj in objects:
            rows.setdefault(str(obj["cls"]), {}).setdefault(image_id, []).append(_box(obj["box"]))
    return {
        cls: {image: np.asarray(boxes, dtype=float) for image, boxes in per.items()}
        for cls, per in rows.items()
    }


def preds_by_class(
    predictions: dict[str, list[dict]],
) -> dict[str, list[tuple[str, float, np.ndarray]]]:
    """把预测按类别摊平，每个类别内部按置信度从高到低。

    Args:
        predictions: image_id → [{"cls", "conf", "box"}]。

    Returns:
        类别 → [(图片, 置信度, 框数组)]。
    """
    rows: dict[str, list[tuple[str, float, np.ndarray]]] = {}
    for image_id, objects in predictions.items():
        for obj in objects:
            box = np.asarray(_box(obj["box"]), dtype=float)
            rows.setdefault(str(obj["cls"]), []).append(
                (image_id, float(obj.get("conf") or 0.0), box)
            )
    for items in rows.values():
        items.sort(key=lambda item: -item[1])
    return rows


def count_truth(truth: dict[str, np.ndarray]) -> int:
    """一个类别有多少个真实框。"""
    return int(sum(len(boxes) for boxes in truth.values()))


def count_in_size(truth: dict[str, np.ndarray], size: str) -> int:
    """一个类别里落在某一档的真实框个数。"""
    total = 0
    for boxes in truth.values():
        total += int(sum(1 for area in areas(boxes) if size_of(float(area)) == size))
    return total


def match(
    preds: list[tuple[str, float, np.ndarray]],
    truth: dict[str, np.ndarray],
    iou_threshold: float,
    *,
    size: str | None = None,
) -> np.ndarray:
    """同类之内贪心匹配：按分数从高到低，一个真实框只配一个预测。

    Args:
        preds: 这一类的预测，已按分数降序。
        truth: 这一类的真实框，图片 → 框数组。
        iou_threshold: 多大的 IoU 算命中。
        size: 只和这一档大小的真实框匹配；不写就是全部都算。

    Returns:
        和 ``preds`` 等长的布尔数组，True 表示命中了真实框；配不上的就是误报。
    """
    hit = np.zeros(len(preds), dtype=bool)
    used: dict[str, np.ndarray] = {}
    for index, (image_id, _, box) in enumerate(preds):
        boxes = truth.get(image_id)
        if boxes is None or not len(boxes):
            continue
        taken = used.setdefault(image_id, np.zeros(len(boxes), dtype=bool))
        free = ~taken
        if size is not None:
            free &= np.array([size_of(float(area)) == size for area in areas(boxes)], dtype=bool)
        if not free.any():
            continue
        scores = np.where(free, iou_matrix(box.reshape(1, 4), boxes)[0], -1.0)
        best = int(np.argmax(scores))
        if scores[best] >= iou_threshold:
            hit[index] = True
            taken[best] = True
    return hit


def average_precision(hit: np.ndarray, truth_count: int) -> float:
    """101 点插值的 AP。

    Args:
        hit: 按分数降序排列的命中标记。
        truth_count: 这一类一共有多少个真实框。

    Returns:
        AP，0 到 1；没有真实框或一个预测都没有时是 0。
    """
    if truth_count <= 0 or not len(hit):
        return 0.0
    hit_float = hit.astype(float)
    tp = np.cumsum(hit_float)
    fp = np.cumsum(1.0 - hit_float)
    recall = tp / truth_count
    precision = tp / np.maximum(tp + fp, 1e-12)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    # 同一个召回率上只留一个点（取最大的那个精确率），否则插值会随重复点跑到小的那一头
    levels, first = np.unique(recall, return_index=True)
    points = np.linspace(0.0, 1.0, RECALL_POINTS)
    return float(np.interp(points, levels, envelope[first]).mean())


def evaluate(
    predictions: dict[str, list[dict]],
    ground_truth: dict[str, list[dict]],
    classes: list[str],
    *,
    iou_threshold: float = IOU_THRESHOLD,
) -> dict:
    """单个 IoU 阈值下每一类的 AP。

    评估的 0.001 和推理阈值是两回事：这里不设置信度下限，分数低的预测也参与算 AP。

    Args:
        predictions: image_id → [{"cls", "conf", "box"}]，box 是 x1、y1、x2、y2。
        ground_truth: image_id → [{"cls", "box"}]。
        classes: 类别表，决定结果里的顺序。
        iou_threshold: 多大的 IoU 算命中。

    Returns:
        ``{"mAP", "iou", "per_class": {类别: {"AP", "gt", "pred"}}, "images", "objects"}``；
        mAP 只对这份数据里真的有目标的类别取平均。
    """
    truth = truth_by_class(ground_truth)
    preds = preds_by_class(predictions)
    per_class: dict[str, dict[str, float]] = {}
    for cls in classes:
        rows = preds.get(str(cls), [])
        boxes = truth.get(str(cls), {})
        count = count_truth(boxes)
        ap = average_precision(match(rows, boxes, iou_threshold), count)
        per_class[str(cls)] = {"AP": round(ap, 4), "gt": count, "pred": len(rows)}
    scores = [item["AP"] for item in per_class.values() if item["gt"] > 0]
    return {
        "mAP": round(float(np.mean(scores)), 4) if scores else 0.0,
        "iou": round(float(iou_threshold), 4),
        "per_class": per_class,
        "images": len(set(predictions) | set(ground_truth)),
        "objects": sum(len(rows) for rows in ground_truth.values()),
    }


def evaluate_all(
    predictions: dict[str, list[dict]],
    ground_truth: dict[str, list[dict]],
    classes: list[str],
    *,
    iou_thresholds: tuple[float, ...] = tuple(i / 100 for i in range(50, 100, 5)),
) -> dict:
    """一次算全套指标：mAP50、mAP50-95、每类、按大小、混淆矩阵。

    Args:
        predictions: image_id → [{"cls", "conf", "box"}]。
        ground_truth: image_id → [{"cls", "box"}]。
        classes: 类别表，顺序就是混淆矩阵的行列顺序。
        iou_thresholds: 参与平均的 IoU 阈值，默认 0.50 到 0.95 每 0.05 一个。

    Returns:
        - ``mAP50``、``mAP50-95``：对真有目标的类别取平均。
        - ``per_class``：类别 → ``{"AP50", "AP50-95", "gt", "pred"}``。
        - ``by_size``：small / medium / large → ``{"gt", "AP50", "AP50-95"}``，
          只在这一档里做匹配，所以小额目标不会靠大目标沾光。
        - ``confusion``：``{"labels": [...], "matrix": [[...]]}``，行是预测类别加背景，
          列是真实类别加背景。
        - ``images``、``objects``：评了多少张图、多少个目标。
    """
    thresholds = [float(t) for t in iou_thresholds] or [IOU_THRESHOLD]
    truth = truth_by_class(ground_truth)
    preds = preds_by_class(predictions)

    per_class: dict[str, dict[str, float]] = {}
    for cls in classes:
        rows = preds.get(str(cls), [])
        boxes = truth.get(str(cls), {})
        count = count_truth(boxes)
        ap50 = average_precision(match(rows, boxes, IOU_THRESHOLD), count)
        sweep = [average_precision(match(rows, boxes, thr), count) for thr in thresholds]
        per_class[str(cls)] = {
            "AP50": round(ap50, 4),
            "AP50-95": round(float(np.mean(sweep)), 4),
            "gt": count,
            "pred": len(rows),
        }

    by_size: dict[str, dict[str, float]] = {}
    for size in SIZES:
        ap50s: list[float] = []
        sweeps: list[float] = []
        total = 0
        for cls in classes:
            rows = preds.get(str(cls), [])
            boxes = truth.get(str(cls), {})
            count = count_in_size(boxes, size)
            if count == 0:
                continue
            total += count
            ap50s.append(average_precision(match(rows, boxes, IOU_THRESHOLD, size=size), count))
            sweeps.append(
                float(
                    np.mean([average_precision(match(rows, boxes, thr, size=size), count) for thr in thresholds])
                )
            )
        by_size[size] = {
            "gt": total,
            "AP50": round(float(np.mean(ap50s)), 4) if ap50s else 0.0,
            "AP50-95": round(float(np.mean(sweeps)), 4) if sweeps else 0.0,
        }

    values50 = [item["AP50"] for item in per_class.values() if item["gt"] > 0]
    values_all = [item["AP50-95"] for item in per_class.values() if item["gt"] > 0]
    return {
        "mAP50": round(float(np.mean(values50)), 4) if values50 else 0.0,
        "mAP50-95": round(float(np.mean(values_all)), 4) if values_all else 0.0,
        "per_class": per_class,
        "by_size": by_size,
        "confusion": confusion(predictions, ground_truth, classes),
        "images": len(set(predictions) | set(ground_truth)),
        "objects": sum(len(rows) for rows in ground_truth.values()),
    }


def confusion(
    predictions: dict[str, list[dict]],
    ground_truth: dict[str, list[dict]],
    classes: list[str],
    *,
    iou_threshold: float = CONFUSION_IOU,
    conf: float = CONFUSION_CONF,
) -> dict:
    """混淆矩阵：看错的是位置还是类别。

    先不看类别、只看位置配对（IoU 到阈值就算同一个目标），配上之后再看两边类别是否一致：
    对角线上是检对的，斜线上是类别错，最后一列是背景误报，最后一行是漏检。

    Args:
        predictions: image_id → [{"cls", "conf", "box"}]。
        ground_truth: image_id → [{"cls", "box"}]。
        classes: 类别表。
        iou_threshold: 多大的 IoU 算配上了。
        conf: 只统计置信度不低于这个数的预测。

    Returns:
        ``{"labels": [类别..., "背景"], "matrix": [[...]]}``。
    """
    labels = [str(cls) for cls in classes] + [BACKGROUND]
    position = {name: index for index, name in enumerate(labels)}
    background = len(labels) - 1
    matrix = np.zeros((len(labels), len(labels)), dtype=int)

    for image_id in set(ground_truth) | set(predictions):
        objects = [row for row in ground_truth.get(image_id, []) if str(row["cls"]) in position]
        boxes = np.asarray([_box(row["box"]) for row in objects], dtype=float)
        kept = [
            row
            for row in predictions.get(image_id, [])
            if str(row["cls"]) in position and float(row.get("conf") or 0.0) >= conf
        ]
        kept.sort(key=lambda row: -float(row.get("conf") or 0.0))
        taken = np.zeros(len(objects), dtype=bool)
        if not len(boxes):
            boxes = np.zeros((0, 4), dtype=float)
        for row in kept:
            row_index = position[str(row["cls"])]
            best = -1
            if len(boxes):
                scores = np.where(taken, -1.0, iou_matrix(np.asarray([_box(row["box"])], dtype=float), boxes)[0])
                candidate = int(np.argmax(scores))
                if scores[candidate] >= iou_threshold:
                    best = candidate
            if best >= 0:
                taken[best] = True
                matrix[row_index][position[str(objects[best]["cls"])]] += 1
            else:
                matrix[row_index][background] += 1
        for index, obj in enumerate(objects):
            if not taken[index]:
                matrix[background][position[str(obj["cls"])]] += 1
    return {"labels": labels, "matrix": matrix.tolist()}


def _box(raw: list[float]) -> list[float]:
    """把一个框写成左上右下、正向的四个数。"""
    x1, y1, x2, y2 = (float(value) for value in raw)
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
