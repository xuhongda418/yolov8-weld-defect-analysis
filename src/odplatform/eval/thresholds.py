"""在验证集上给每一类挑一个推理阈值。

阈值只能在验证集上选：拿测试集挑阈值，等于把测试集当训练用，之后报出来的成绩
就不再是“没见过的新数据”。所以 ``errors.run`` 只在 part 是 val 的评估上才允许写回阈值。

评估时用的 conf 0.001 和这里选出来的阈值是两回事：前者只是“别把分数低的框扔掉”，
后者才是上线时真正用来过筛的那个数。
"""

from __future__ import annotations

import numpy as np

from odplatform.eval import metrics

#: 选阈值时的 IoU 下限，和算 AP50 的口径一致。
IOU = metrics.IOU_THRESHOLD

#: 一类根本没有可用的点（没有目标或一个预测都没有）时写进模型的那个保守值。
DEFAULT_THRESHOLD = 0.25


def select(
    predictions: dict[str, list[dict]],
    ground_truth: dict[str, list[dict]],
    classes: list[str],
    *,
    min_recall: float = 0.9,
) -> dict[str, dict]:
    """逐类扫一遍候选阈值，挑一个“召回够、精确最高”的点。

    候选阈值就是这一类全部预测分数去重后的取值：比最高分还高的阈值等于全不检，
    比最低分还低的阈值等于全检，中间没有别的可选点。

    Args:
        predictions: image_id → [{"cls", "conf", "box"}]，评估时 conf 要放得很低。
        ground_truth: image_id → [{"cls", "box"}]。
        classes: 类别表。
        min_recall: 召回率至少要多少，才拿这个点去比精确率。

    Returns:
        类别 → ``{"threshold", "precision", "recall", "meets"}``；``meets`` 为 False
        表示这一类在召回达标的前提下挑不出点，退而取了 F1 最高的那个（或者保守默认值）。
    """
    truth = metrics.truth_by_class(ground_truth)
    preds = metrics.preds_by_class(predictions)
    result: dict[str, dict] = {}
    for cls in classes:
        rows = preds.get(str(cls), [])
        boxes = truth.get(str(cls), {})
        hit = metrics.match(rows, boxes, IOU)
        result[str(cls)] = _pick(rows, hit, metrics.count_truth(boxes), min_recall)
    return result


def _pick(
    rows: list[tuple[str, float, np.ndarray]],
    hit: np.ndarray,
    truth_count: int,
    min_recall: float,
) -> dict:
    """在一类预测上扫候选阈值。

    贪心匹配的结果只和头部预测有关：换个更高的阈值，被裁掉的都是排在后面的，
    头部那些预测各自配到哪个真实框不会变。所以匹配只做一次，之后按分数累加即可。
    """
    if not rows or truth_count <= 0:
        return {
            "threshold": DEFAULT_THRESHOLD,
            "precision": 0.0,
            "recall": 0.0,
            "meets": False,
        }
    scores = np.asarray([item[1] for item in rows], dtype=float)  # 已按分数降序
    total_hit = np.cumsum(hit.astype(float))
    candidates = np.unique(scores)[::-1]  # 候选阈值，从高到低
    kept = np.searchsorted(-scores, -candidates, side="right")  # 分数 ≥ 阈值 的预测个数
    true_positive = total_hit[kept - 1]
    precision = true_positive / kept
    recall = true_positive / truth_count

    enough = np.where(recall >= min_recall - 1e-9)[0]
    if len(enough):
        # 精确率最高；并列时召回更高，再并列取阈值更大的那个
        best = min(
            enough.tolist(),
            key=lambda i: (-precision[i], -recall[i], -float(candidates[i])),
        )
        meets = True
    else:
        f1 = np.where(
            precision + recall > 0,
            2 * precision * recall / np.maximum(precision + recall, 1e-12),
            0.0,
        )
        best = int(np.argmax(f1))
        meets = False
    return {
        "threshold": round(float(candidates[best]), 4),
        "precision": round(float(precision[best]), 4),
        "recall": round(float(recall[best]), 4),
        "meets": meets,
    }
