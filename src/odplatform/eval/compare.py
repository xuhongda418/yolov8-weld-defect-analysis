"""把能比的评估放在一张表里比。

两份评估能不能比，只看六件事：数据版本、哪一份、多少张图、多少目标、conf、imgsz。
任何一样不同就不放在一起——把它们排进同一张表，看的人一定会得出错误结论。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from odplatform.common import fileio, fingerprint, paths
from odplatform.common.errors import NotFoundError

METRICS = "metrics.json"

#: 参与“能不能比”的字段，顺序也是读 metrics.json 的顺序。
KEYS = ("version", "part", "images", "objects", "conf", "imgsz")


@dataclass
class Evaluation:
    """一次评估。

    Attributes:
        ref: 评估的引用，数据集/eval/编号。
        dir: 评估目录。
        metrics: metrics.json 的内容。
        comparable: 可比较指纹，一样的才放一张表。
    """

    ref: str
    dir: Path
    metrics: dict
    comparable: str


def list_evaluations() -> list[Evaluation]:
    """扫出全部评估，新的在前。

    Returns:
        每次评估一项；metrics.json 读不动的目录直接跳过。
    """
    root = paths.runs_dir()
    if not root.is_dir():
        return []
    found: list[Evaluation] = []
    for path in root.glob("*/eval/*/" + METRICS):
        try:
            metrics = fileio.read_json(path)
        except (OSError, ValueError):
            continue
        ref = str(metrics.get("ref") or f"{path.parents[2].name}/eval/{path.parent.name}")
        found.append(
            Evaluation(
                ref,
                path.parent,
                metrics,
                str(metrics.get("comparable") or comparable_key(metrics)),
            )
        )
    found.sort(key=lambda item: item.dir.name, reverse=True)
    return found


def comparable_key(metrics: dict) -> str:
    """可比较指纹：数据版本、份、张数、目标数、conf、imgsz 合成一个 fp1 指纹。

    Args:
        metrics: 一次评估的 metrics.json 内容（字段不全也能算，缺的算空）。

    Returns:
        ``fp1:sha256:...`` 形式的指纹。
    """
    return fingerprint.of_data({key: metrics.get(key) for key in KEYS})


def compare(dataset: str | None = None, *, all_groups: bool = False) -> dict:
    """把可比的评估放一组，列出成绩。

    Args:
        dataset: 只看这个数据集的评估；不写就是全部数据集。
        all_groups: 连不可比的那些组一起列出来；默认只列能放一起最多的那一组
            （一样多时取最新的那一组）。

    Returns:
        - ``key``：默认那一组的可比较指纹。
        - ``rows``：这一组里的每行 ``{"model", "predictor", "mAP50", "mAP50-95", "per_class", "ref"}``，
          按 mAP50-95 从高到低；``all_groups`` 时按组依次排下来。
        - ``others``：没有列进 rows 的评估数量，交代“还有多少条不能和这些比”。
        - ``groups``：每一组的构成（数据、份、张数、目标数、conf、imgsz、成员引用），
          拿来解释为什么比不了。

    Raises:
        NotFoundError: 一条评估都没有。
    """
    evaluations = list_evaluations()
    if dataset:
        evaluations = [item for item in evaluations if _dataset(item) == dataset]
    if not evaluations:
        raise NotFoundError(
            f"{dataset} 还没有评估结果" if dataset else "还没有任何评估结果",
            hint="先评一次：odp eval run <模型> --part test",
        )

    groups: dict[str, list[Evaluation]] = {}
    for item in evaluations:
        groups.setdefault(item.comparable, []).append(item)
    order = list(groups)  # 新的在前
    main = max(order, key=lambda key: (len(groups[key]), -order.index(key)))
    chosen = order if all_groups else [main]
    rows: list[dict] = []
    for key in chosen:
        rows.extend(_rows(groups[key]))
    return {
        "key": main,
        "rows": rows,
        "others": 0 if all_groups else len(evaluations) - len(groups[main]),
        "groups": [_group(key, groups[key]) for key in order],
    }


def _rows(items: list[Evaluation]) -> list[dict]:
    """一组里每一行：模型、预测器、两个指标、每类明细、引用。"""
    rows = [
        {
            "model": str(item.metrics.get("model") or ""),
            "predictor": str(item.metrics.get("predictor") or ""),
            "mAP50": float(item.metrics.get("mAP50") or 0.0),
            "mAP50-95": float(item.metrics.get("mAP50-95") or 0.0),
            "per_class": dict(item.metrics.get("per_class") or {}),
            "ref": item.ref,
        }
        for item in items
    ]
    rows.sort(key=lambda row: -row["mAP50-95"])
    return rows


def _group(key: str, items: list[Evaluation]) -> dict:
    """一组评估的构成，用来解释为什么这一组和别组不能比。"""
    first = items[0].metrics
    return {
        "key": key,
        "count": len(items),
        "data": str(first.get("data") or ""),
        "part": str(first.get("part") or ""),
        "images": int(first.get("images") or 0),
        "objects": int(first.get("objects") or 0),
        "conf": first.get("conf"),
        "imgsz": first.get("imgsz"),
        "refs": [item.ref for item in items],
    }


def _dataset(item: Evaluation) -> str:
    """这次评估用的数据集名。"""
    return str(item.metrics.get("data") or "").partition("@")[0] or item.ref.partition("/")[0]
