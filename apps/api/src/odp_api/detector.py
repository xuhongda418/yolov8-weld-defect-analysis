"""模型加载与单图检测：一次算完这条焊缝需要的全部东西。

模型说明在进程内只读一次，之后都从缓存拿；检测本身交给 ``infer.service``，
这里只负责把“一次点击”要用的东西串起来：阈值、焊缝区域、每个缺陷的位置、区段、等级。
阈值永远从 ``model.json`` 的 thresholds 读，代码里不写死任何一个数。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from PIL import Image

from odplatform.common import logs
from odplatform.common.errors import ConfigError
from odplatform.data.core.config import DatasetConfig
from odplatform.infer import config as infer_config
from odplatform.infer.service import predict_frame, render_frame
from odplatform.models import catalog as model_catalog
from odplatform.models import predictors as predictor_registry
from odplatform.models.card import ModelCard
from odplatform.models.prediction import Detection
from odplatform.weld import geometry
from odplatform.weld import registry as weld_registry
from odplatform.weld import roi as roi_module
from odplatform.weld import sections as section_module
from odplatform.weld.unwrap import locate

from .config import dataset_config

#: 模型说明的进程内缓存。读它不加锁，写它才加锁。
_CARDS: dict[str, ModelCard] = {}
_LOCK = threading.Lock()
_LOADED = False


def _load_registries() -> None:
    """预测器与 ROI 策略都是“导入即登记”，第一次检测时确认一遍（幂等）。"""
    global _LOADED
    if _LOADED:
        return
    predictor_registry.load()
    weld_registry.load()
    _LOADED = True


def card_for(ref: str) -> ModelCard:
    """取模型说明，同一个模型只读一次盘。

    Args:
        ref: 训练运行引用，例如 ``weld/train/20261224-111423-08cd``。

    Returns:
        模型说明，已经核对过推理阈值齐全。

    Raises:
        ConfigError: 没给模型引用。
        NotFoundError: 找不到这个模型。
        ConfigError: 模型还没有完整的每类阈值。
    """
    if not ref:
        raise ConfigError(
            "还没有选择模型",
            hint="先 GET /api/v1/models 挑一个能用的，再 PUT /api/v1/models/current 切过去",
        )
    card = _CARDS.get(ref)
    if card is not None:
        return card
    with _LOCK:
        card = _CARDS.get(ref)
        if card is None:
            card = model_catalog.require_ready(model_catalog.find_model(ref))
            _CARDS[ref] = card
            logs.info("载入模型 %s（%s）", card.display_name, card.ref)
    return card


def forget(ref: str = "") -> None:
    """丢掉缓存的模型说明；不写引用就全丢。切换模型之后调它，阈值才会用新的那份。"""
    with _LOCK:
        if ref:
            _CARDS.pop(ref, None)
        else:
            _CARDS.clear()


def detect(
    image: Image.Image,
    *,
    ref: str,
    image_path: Path | None = None,
) -> tuple[dict[str, Any], Image.Image]:
    """检测一张图。

    Args:
        image: 已经打开的 RGB 图（EXIF 已转正）。
        ref: 模型引用。
        image_path: 原图落地的路径；预测器按文件路径读图，有它就优先传它。

    Returns:
        （写进数据库的那份记录内容，画好框的图）。

    Raises:
        ConfigError: 模型没有阈值、ROI 参数写错。
        RegistryError: 预测器缺可选依赖。
    """
    card = card_for(ref)
    config = dataset_config(card.dataset_name)
    _load_registries()
    scale = geometry.scale_of(
        config.mm_per_px, str((config.weld.get("geometry") or {}).get("note") or "")
    )
    detections = _predict(card, image, image_path)
    area = _area_of(config, image, image_path)
    items = _defects(config, scale, area, detections)
    weld_length_mm = round(scale.length(_length_px(area, config.orientation)), 2)
    weld_area_mm2 = round(scale.area(area.area), 2)
    area_ratio = (
        round(sum(item["area_mm2"] for item in items) / weld_area_mm2, 6) if weld_area_mm2 else 0.0
    )
    counted = section_module.summarize(
        [{"weld_length_mm": weld_length_mm, "defects": items}],
        sections=config.sections,
        classes=config.classes,
    )
    payload: dict[str, Any] = {
        "width": int(image.width),
        "height": int(image.height),
        "model_ref": card.ref,
        "model_name": card.display_name,
        "thresholds": infer_config.thresholds(card),
        "detections": items,
        "class_counts": _counts(items, config.classes),
        "defect_count": len(items),
        "area_ratio": area_ratio,
        "grade": config.grade(len(items), area_ratio),
        "is_defect": int(len(items) > 0),
        "roi": area.to_dict(),
        "sections": counted["sections"],
        "sides": counted["sides"],
    }
    rendered = render_frame(card, image, detections, display_names=config.display_names)
    return payload, rendered


def _predict(card: ModelCard, image: Image.Image, image_path: Path | None) -> list[Detection]:
    """跑一次预测。

    ``predict_frame`` 把给它的东西原样交给预测器，而现有四个预测器都按文件路径读图，
    所以有落地路径时传路径，没有（例如摄像头来的帧）才传已经打开的图。
    """
    return predict_frame(card, image_path if image_path is not None else image)


def _area_of(
    config: DatasetConfig, image: Image.Image, image_path: Path | None
) -> roi_module.ROI:
    """按配置里的策略找焊缝区域。"""
    strategy, params = config.roi()
    if strategy == "auto":
        params = {"orientation": config.orientation, **params}
    return roi_module.find(image, strategy, params, sample_id=image_path.name if image_path else "")


def _defects(
    config: DatasetConfig,
    scale: geometry.Scale,
    area: roi_module.ROI,
    detections: list[Detection],
) -> list[dict[str, Any]]:
    """把检测框换算成带位置、带面积的缺陷条目。"""
    items: list[dict[str, Any]] = []
    for det in detections:
        position = locate(
            det.box,
            roi=area,
            sections=config.sections,
            orientation=config.orientation,
            lateral_bounds=config.lateral_bounds(),
            scale=scale,
        )
        items.append(
            {
                "cls": det.cls,
                "conf": round(float(det.conf), 4),
                "box": det.box.to_list(),
                "area_mm2": round(scale.area(det.box.area), 4),
                "position": position.to_dict(),
            }
        )
    return items


def _length_px(area: roi_module.ROI, orientation: str) -> float:
    """焊缝在画面里的长度（像素）。"""
    return area.width if orientation != "vertical" else area.height


def _counts(items: list[dict[str, Any]], classes: list[str]) -> dict[str, int]:
    """每类几个，另加一个总数。"""
    counts: dict[str, int] = {"total": len(items), **{cls: 0 for cls in classes}}
    for item in items:
        counts[item["cls"]] = counts.get(item["cls"], 0) + 1
    return counts
