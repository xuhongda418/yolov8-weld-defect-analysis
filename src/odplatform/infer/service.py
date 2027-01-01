"""推理服务：命令行、Web 端、桌面端都从这里进门。

一条对外约定：阈值永远从模型说明里读。评估在验证集上选出来的那个数就是唯一的一份，
推理不另写一份，也不许在代码里写死 0.5。
"""

from __future__ import annotations

import time
from contextlib import closing
from typing import Any

from PIL import Image

from odplatform.common.table import format_seconds, format_table
from odplatform.common import logs, paths, perf
from odplatform.common.run import start_run
from odplatform.infer import config, draw, frames, output, pipeline
from odplatform.infer.config import InferPlan
from odplatform.infer.frames import Frame
from odplatform.models.card import ModelCard
from odplatform.models.prediction import Detection


def run(name: str, *, serial: bool = False, threads: int = 0, limit: int = 0) -> dict[str, Any]:
    """跑一次推理。

    Args:
        name: 配置名，对应 configs/infer/<name>.yaml。
        serial: 串行跑（一段接一段），用来量出每段单独花多少时间。
        threads: 大于 0 表示用流水线；0 表示按配置里的 threads 字段。
        limit: 最多跑几帧，0 表示按配置；帧源不认这个参数时忽略。

    Returns:
        ``ref``、``dir``、``frames``、``seconds``、``fps``、``stages``、``slowest``、
        ``mode``、``outputs``。

    Raises:
        ConfigError: 配置写错、模型没有阈值。
        RegistryError: 帧源、输出、后端没有实现，或者缺可选依赖。
        OdpError: 跑的过程中出的错，会等整条流水线停下再抛。
    """
    spec = config.load(name)
    _apply_limit(spec, limit)
    plan = config.plan(spec)
    plan.threads = not serial and (plan.threads or threads > 0)
    summary = [str(item.get("type")) for item in plan.outputs]
    with start_run("infer", plan.card.dataset_name) as current:
        current.add_input("model", plan.card.ref)
        current.add_input("dataset", plan.card.dataset)
        current.add_input("source", plan.source)
        current.copy_config(plan.to_dict())
        plan.run = current
        logs.info(
            "推理 %s：模型 %s，帧源 %s，%s",
            plan.name,
            plan.card.display_name,
            plan.source.get("type"),
            "流水线" if plan.threads else "串行",
        )
        result = pipeline.run_pipeline(plan) if plan.threads else _serial(plan)
        current.note(
            frames=result["frames"],
            fps=result["fps"],
            slowest=result["slowest"],
            outputs=summary,
        )
        result.update(ref=current.ref, dir=paths.display(current.dir), mode=plan.mode, outputs=summary)
    return result


def predict_frame(
    card: ModelCard,
    image: Image.Image,
    *,
    backend: str = "",
    conf: dict[str, float] | float | None = None,
) -> list[Detection]:
    """单帧预测，Web 端和桌面端都用它。

    Args:
        card: 模型说明，阈值从这里读。
        image: 已经打开的图（RGB）。
        backend: 临时换后端；空表示用模型自己的。
        conf: 覆盖阈值。写一个数表示所有类都用它；不写就用卡片里的每类阈值。

    Returns:
        检测结果，已经按每类阈值筛过。

    Raises:
        ConfigError: 卡片里没有阈值。
        RegistryError: 这个后端没有实现，或者缺可选依赖。
    """
    used = config.thresholds(card)
    if isinstance(conf, dict):
        used.update({str(key): float(value) for key, value in conf.items()})
    elif conf is not None:
        used = dict.fromkeys(used, float(conf))
    predictor, used = pipeline.make_predictor(card, backend=backend, conf=used)
    batch = predictor.predict([image])
    return pipeline.keep_by_conf(batch[0], used) if batch else []


def render_frame(
    card: ModelCard,
    image: Image.Image,
    detections: list[Detection],
    *,
    display_names: dict[str, str] | None = None,
) -> Image.Image:
    """画好框的图，Web 端回图都用它。

    Args:
        card: 模型说明，用来补上没写到的显示名。
        image: 原图。
        detections: 检测结果。
        display_names: 类别名 → 中文；不写就用卡片里的。

    Returns:
        画好的 RGB 图。
    """
    names = {cls: cls for cls in card.classes}
    for source in (card.display_names or {}, display_names or {}):
        names.update({str(key): str(value) for key, value in dict(source).items()})
    return draw.render(Frame(0, image, card.display_name), detections, display_names=names)


def section_overlay(plan: InferPlan, *args: object, **kwargs: object) -> Image.Image:
    """区段分布的可视化（预留）。

    这一段给 weld 子包做：它要把每段的缺陷数、高发区段标在展开图上。
    推理只负责交出帧和检测结果，不在这里重复实现一遍。

    Raises:
        NotImplementedError: 现在还没有实现。
    """
    raise NotImplementedError("区段分布图由 weld 子包提供")


def describe(result: dict[str, Any]) -> list[str]:
    """把一次推理的结论写成人看的几行。

    Args:
        result: ``run`` 的返回值。

    Returns:
        每一行一段文字：总账、分段耗时表、两种跑法的估算、输出位置。
    """
    lines = [
        f"共 {result.get('frames', 0)} 帧，"
        f"用时 {format_seconds(float(result.get('seconds') or 0))}，"
        f"每秒 {float(result.get('fps') or 0):.2f} 帧"
    ]
    rows = [
        [
            str(stage.get("name") or ""),
            format_seconds(float(stage.get("mean_s") or 0)),
            format_seconds(float(stage.get("p95_s") or 0)),
            f"{float(stage.get('share') or 0) * 100:.1f}%",
        ]
        for stage in result.get("stages") or []
    ]
    if rows:
        lines.append("分段耗时（每帧）")
        lines.extend(
            format_table(("阶段", "平均", "P95", "占比"), rows, right=(1, 2, 3), indent="  ")
        )
    slowest = str(result.get("slowest") or "")
    if slowest:
        lines.append(
            f"估算：串行每秒约 {float(result.get('serial_fps') or 0):.1f} 帧；"
            f"流水线每秒最多约 {float(result.get('pipeline_fps') or 0):.1f} 帧"
            f"（最慢的一段是“{slowest}”）"
        )
    if result.get("outputs"):
        lines.append(f"输出：{result.get('dir')}（{'、'.join(result['outputs'])}）")
    else:
        lines.append(f"输出：{result.get('dir')}")
    return lines


def _serial(plan: InferPlan) -> dict[str, Any]:
    """串行跑：一个循环依次取帧、推理、绘制、输出。"""
    recorder = perf.current()
    predictor, used = pipeline.make_predictor(
        plan.card, backend=plan.backend, conf=plan.conf, iou=plan.iou, imgsz=plan.imgsz
    )
    sinks = output.build_outputs(plan.folder, plan.outputs)
    done = 0
    started = time.perf_counter()
    try:
        with closing(frames.open_source(plan.source)) as source:
            while True:
                begin = time.perf_counter()
                try:
                    frame = next(source)
                except StopIteration:
                    break
                recorder.add("取帧", time.perf_counter() - begin)
                with recorder.timer("推理"):
                    batch = predictor.predict([frame.image])
                    detections = pipeline.keep_by_conf(batch[0], used) if batch else []
                with recorder.timer("绘制"):
                    rendered = draw.render(
                        frame,
                        detections,
                        display_names=plan.display_names,
                        sections=plan.sections,
                        orientation=plan.orientation,
                    )
                with recorder.timer("输出"):
                    for sink in sinks:
                        sink.write(frame, detections, rendered)
                done += 1
    finally:
        output.close_all(sinks)
    seconds = time.perf_counter() - started
    return dict(
        pipeline.summarize(recorder),
        frames=done,
        seconds=round(seconds, 3),
        fps=round(done / seconds, 2) if seconds > 0 else 0.0,
        dropped=0,
    )


def _apply_limit(spec: dict[str, Any], limit: int) -> None:
    """把命令行的 limit 盖到帧源上。"""
    if limit <= 0:
        return
    source = dict(spec.get("source") or {})
    kind = str(source.get("type") or "")
    if not kind or not frames.accepts(kind, "limit"):
        return
    source["limit"] = int(limit)
    spec["source"] = source
