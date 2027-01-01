"""复核队列与样本回流。

模型判不准的地方（置信度低、或者两类都有分），由人看一眼改过来。
改过的样本回流到原始数据目录，下一次 prepare 就会带上它——这是模型越用越准的那条路。
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

from odplatform.common import fileio, paths, runs
from odplatform.common.errors import ConfigError, NotFoundError, UsageError
from odplatform.common.naming import now, safe_filename, stamp
from odplatform.weld import source as source_path

QUEUE = "reviews.json"
STATUS = ("pending", "confirmed", "fixed", "dropped")
STATUS_TEXT = {
    "pending": "待复核",
    "confirmed": "确认无误",
    "fixed": "已修正",
    "dropped": "标为误报",
}


@dataclass
class ReviewItem:
    """一条待复核的检测。

    Attributes:
        id: 编号，由运行编号加帧号组成。
        run: 来自哪次推理运行。
        image: 原图路径（可能是空的，例如相机帧）。
        frame: 帧号。
        cls: 模型给的类别。
        conf: 置信度。
        box: 框，整图像素。
        status: 待复核、确认无误、已修正、标为误报。
        reason: 为什么进了复核队列。
        cls_fixed: 人改成的类别。
        box_fixed: 人改成的框。
        note: 复核备注。
    """

    id: str
    run: str
    image: str
    frame: int
    cls: str
    conf: float
    box: list[float]
    status: str = "pending"
    reason: str = ""
    cls_fixed: str = ""
    box_fixed: list[float] = field(default_factory=list)
    note: str = ""
    updated_at: str = ""

    @property
    def label(self) -> str:
        """最终采用的类别。"""
        return self.cls_fixed or self.cls

    @property
    def final_box(self) -> list[float]:
        """最终采用的框。"""
        return self.box_fixed or self.box

    def to_dict(self) -> dict:
        """写进队列文件。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ReviewItem":
        """从队列文件读回来。"""
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def queue_path() -> Path:
    """队列文件的位置（var/ 是受保护区域，清理不碰它）。"""
    return paths.var_dir("weld", QUEUE)


def load_queue() -> list[ReviewItem]:
    """读队列。"""
    path = queue_path()
    if not path.is_file():
        return []
    return [ReviewItem.from_dict(row) for row in fileio.read_json(path).get("items", [])]


def save_queue(items: list[ReviewItem]) -> Path:
    """写队列。"""
    return fileio.write_json(queue_path(), {"updated_at": stamp(), "items": [i.to_dict() for i in items]})


def collect(
    *,
    run_ref: str = "",
    threshold: float = 0.4,
    limit: int = 0,
    add: bool = True,
) -> list[ReviewItem]:
    """把置信度低、或者分数贴得很近的检测放进复核队列。

    Args:
        run_ref: 哪一次推理运行；不写就用最近一次成功的。
        threshold: 置信度低于它的进队列。
        limit: 最多收几条，0 表示不限。
        add: 是否并入已有队列（同编号不重复）。

    Raises:
        NotFoundError: 既没写运行、又没有成功的推理运行。
    """
    record = runs.find_run(run_ref) if run_ref else runs.latest_run("weld", "infer")
    if record.get("stage") != "infer":
        raise UsageError(
            f"{record.get('ref')} 不是推理运行",
            hint="复核队列只从推理结果里收，先用 odp infer run 跑一次",
        )
    rows = list(fileio.read_jsonl(Path(record["_dir"]) / "detections.jsonl"))
    base = source_path.base_dir(Path(record["_dir"]))
    found: list[ReviewItem] = []
    for row in rows:
        source = str(row.get("source") or "")
        image = str(source_path.resolve(source, base)) if source else ""
        for index, det in enumerate(row.get("detections") or ()):
            conf = float(det.get("conf") or 0.0)
            reason = ""
            if conf < threshold:
                reason = f"置信度 {conf:.2f} 低于 {threshold:.2f}"
            elif index and abs(conf - float(row["detections"][index - 1].get("conf") or 0)) < 0.03 and row["detections"][index - 1].get("cls") != det.get("cls"):
                reason = "两类分数接近，容易认错"
            if not reason:
                continue
            found.append(
                ReviewItem(
                    id=f"{record['run']}-{row.get('index', 0)}-{index}",
                    run=str(record["ref"]),
                    image=image,
                    frame=int(row.get("index") or 0),
                    cls=str(det.get("cls")),
                    conf=round(conf, 4),
                    box=[round(float(v), 2) for v in det.get("box") or ()],
                    reason=reason,
                )
            )
            if limit and len(found) >= limit:
                break
        if limit and len(found) >= limit:
            break
    if not add:
        return found
    items = load_queue()
    known = {item.id: item for item in items}
    for item in found:
        old = known.get(item.id)
        if old is not None:
            # 同一条再收一次时顺手修好图片路径（老版本存的是相对路径）
            if item.image != old.image and Path(item.image).is_file():
                old.image = item.image
            continue
        items.append(item)
    save_queue(items)
    return found


def correct(
    item_id: str,
    *,
    cls: str = "",
    box: list[float] | None = None,
    drop: bool = False,
    note: str = "",
) -> ReviewItem:
    """人工修正一条。

    Args:
        item_id: 队列里的编号。
        cls: 改成的类别。
        box: 改成的框，[x1, y1, x2, y2]。
        drop: 标为误报。
        note: 备注。

    Raises:
        NotFoundError: 队列里没有这个编号。
        UsageError: 一个都没改。
    """
    items = load_queue()
    for item in items:
        if item.id != item_id:
            continue
        if drop:
            item.status = "dropped"
        elif cls or box:
            item.status = "fixed"
            item.cls_fixed = cls
            item.box_fixed = list(box or [])
        elif note:
            item.status = "confirmed"
        else:
            raise UsageError(
                "没有要改的东西",
                hint="写 --cls 改类别、--box 改框、--drop 标为误报，或者用 --note 只写备注",
            )
        item.note = note or item.note
        item.updated_at = stamp()
        save_queue(items)
        return item
    raise NotFoundError(f"复核队列里没有 {item_id}", hint="用 odp weld review --list 看现有编号")


def stats(items: list[ReviewItem] | None = None) -> dict[str, int]:
    """队列里各状态各多少条。"""
    rows = items if items is not None else load_queue()
    result = {key: 0 for key in STATUS}
    for item in rows:
        result[item.status] = result.get(item.status, 0) + 1
    return result


def backflow(*, dataset: str = "weld", classes: list[str] | None = None) -> dict:
    """把已修正、标为误报的样本写成一份新的 YOLO 数据，供下一次 prepare 使用。

    规则：
    - ``fixed`` 与 ``confirmed``：按最终类别和框写回（confirmed 视为标注一致）；
    - ``dropped``（误报）：保留图片，不写框，作为负样本；
    - 图片找不到的条目跳过并计数。

    Args:
        dataset: 数据集名，决定写到 data/raw/<数据集>-review/。
        classes: 类别表；不写就从数据集配置读。

    Raises:
        ConfigError: 队列里没有可回流的条目，或者类别表对不上。
    """
    items = [i for i in load_queue() if i.status in ("fixed", "confirmed", "dropped")]
    if not items:
        raise ConfigError(
            "复核队列里没有可回流的样本",
            hint="先 odp weld review --collect 收集，再用 --fix / --drop 处理几条",
        )
    if classes is None:
        from odplatform.data.core.config import DatasetConfig

        classes = DatasetConfig.load_by_name(dataset).classes
    root = paths.raw_dir(f"{dataset}-review")
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    written, missing = 0, 0
    for item in items:
        source = Path(item.image)
        if not source.is_file():
            missing += 1
            continue
        stem = safe_filename(f"{Path(item.image).stem}-{item.id}", fallback="review")
        target = images / f"{stem}{source.suffix.lower() or '.jpg'}"
        shutil.copyfile(source, target)
        lines = []
        if item.status != "dropped":
            if item.label not in classes:
                raise ConfigError(
                    f"复核后的类别“{item.label}”不在类别表里",
                    hint=f"类别表里只有：{'、'.join(classes)}",
                )
            x1, y1, x2, y2 = item.final_box
            width, height = _image_size(target)
            if width and height:
                cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
                bw, bh = (x2 - x1) / width, (y2 - y1) / height
                lines.append(
                    f"{classes.index(item.label)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                )
        (labels / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1
    summary = {
        "dataset": f"{dataset}-review",
        "dir": str(root),
        "images": written,
        "missing": missing,
        "dropped": sum(1 for i in items if i.status == "dropped"),
        "fixed": sum(1 for i in items if i.status == "fixed"),
        "time": stamp(),
    }
    fileio.write_json(root / "review.json", summary)
    return summary


def _image_size(path: Path) -> tuple[int, int]:
    """图片尺寸，读不出来返回 (0, 0)。"""
    from odplatform.data.core.image import read_image_info

    try:
        info = read_image_info(path)
    except Exception:  # noqa: BLE001 - 复核回流不该因为一张坏图整个失败
        return 0, 0
    return info.width, info.height


def cleared(items: list[ReviewItem] | None = None) -> list[ReviewItem]:
    """已经处理完的条目。"""
    return [i for i in (items if items is not None else load_queue()) if i.status != "pending"]


def as_rows(items: list[ReviewItem]) -> list[list[str]]:
    """排成表格的几行，给命令行用。"""
    return [
        [
            item.id,
            STATUS_TEXT.get(item.status, item.status),
            item.cls,
            f"{item.conf:.2f}",
            item.reason,
            item.updated_at or "—",
        ]
        for item in items
    ]


def now_text() -> str:
    """当前时间，方便调用方写进备注。"""
    return now().strftime("%Y-%m-%d %H:%M")
