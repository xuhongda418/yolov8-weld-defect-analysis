"""四段流水线：取帧、推理、绘制、输出各一个线程，中间三个有上限的队列。

串行跑一遍会发现：一帧的总耗时是四段之和，但四段其实大部分时间在互相等。
让它们同时干活，整体速度就只受最慢那一段限制——所以要先把每段的耗时量出来，
再决定优化哪一段。段名就是这一份计时的名字：取帧、推理、绘制、输出。

预测器拿到的是已经解码好的 PIL 图（``Frame.image``）：摄像头和 RTSP 来的帧没有文件路径，
所以这里不把路径交给预测器，免得下一条链路还要再读一次盘。
"""

from __future__ import annotations

import threading
import time
from typing import Any

from odplatform.common import logs, perf
from odplatform.infer import frames, output
from odplatform.infer.config import InferPlan, thresholds
from odplatform.infer.draw import render
from odplatform.infer.queues import FrameQueue
from odplatform.models.card import ModelCard
from odplatform.models.prediction import Detection
from odplatform.models.predictor import Predictor, build

#: 四段的顺序，表里的行、最慢那段的判断都按它来。
STAGES = ("取帧", "推理", "绘制", "输出")


def run_pipeline(plan: InferPlan) -> dict[str, Any]:
    """四段并行跑完一次推理。

    Args:
        plan: 执行计划；其中的 ``run`` 决定结果写在哪个目录。

    Returns:
        ``frames``、``seconds``、``fps``、``stages``、``slowest``、``serial_fps``、
        ``pipeline_fps``、``dropped``。

    Raises:
        OdpError: 任何一段出错，整条流水线停下后把那个错误原样抛出来。
        KeyboardInterrupt: 窗口输出被人按了 Esc。
    """
    recorder = perf.current()
    realtime = plan.mode == "realtime"
    q_frames = FrameQueue(plan.queue_size, realtime=realtime)
    q_dets = FrameQueue(plan.queue_size, realtime=realtime)
    q_drawn = FrameQueue(plan.queue_size, realtime=realtime)
    stop = threading.Event()
    errors: list[BaseException] = []
    guard = threading.Lock()
    done = [0]
    sinks = output.build_outputs(plan.folder, plan.outputs)

    def fail(exc: BaseException) -> None:
        """记下一个错误，并让所有还在等的线程立刻醒来。"""
        with guard:
            errors.append(exc)
        stop.set()
        for queue in (q_frames, q_dets, q_drawn):
            queue.close()

    def take() -> None:
        """取帧。

        最后一轮 ``next()`` 抛 StopIteration 时不算一帧，所以这一段手工记时：
        把它也算进去的话，每帧平均值会被稀释。
        """
        source = frames.open_source(plan.source)
        try:
            while not stop.is_set():
                begin = time.perf_counter()
                try:
                    frame = next(source)
                except StopIteration:
                    break
                recorder.add("取帧", time.perf_counter() - begin)
                q_frames.put(frame)
        finally:
            close = getattr(source, "close", None)
            if callable(close):
                close()
            q_frames.close()

    def infer() -> None:
        """推理。每类阈值只有一个数，所以先按最小的一类取候选，再逐类筛。"""
        predictor, used = make_predictor(
            plan.card, backend=plan.backend, conf=plan.conf, iou=plan.iou, imgsz=plan.imgsz
        )
        try:
            while not stop.is_set():
                frame = q_frames.get()
                if frame is None:
                    if q_frames.closed:
                        break
                    continue
                with recorder.timer("推理"):
                    batch = predictor.predict([frame.image])
                    detections = keep_by_conf(batch[0], used) if batch else []
                q_dets.put((frame, detections))
        finally:
            q_dets.close()

    def paint() -> None:
        """绘制。"""
        try:
            while not stop.is_set():
                item = q_dets.get()
                if item is None:
                    if q_dets.closed:
                        break
                    continue
                frame, detections = item
                with recorder.timer("绘制"):
                    rendered = render(
                        frame,
                        detections,
                        display_names=plan.display_names,
                        sections=plan.sections,
                        orientation=plan.orientation,
                    )
                q_drawn.put((frame, detections, rendered))
        finally:
            q_drawn.close()

    def emit() -> None:
        """输出。"""
        try:
            while not stop.is_set():
                item = q_drawn.get()
                if item is None:
                    if q_drawn.closed:
                        break
                    continue
                frame, detections, rendered = item
                with recorder.timer("输出"):
                    for sink in sinks:
                        sink.write(frame, detections, rendered)
                done[0] += 1
        finally:
            q_drawn.close()

    def spawn(name: str, body: Any) -> threading.Thread:
        """开一个线程，任何异常都变成“整条停下”。"""

        def wrapper() -> None:
            try:
                body()
            except BaseException as exc:  # noqa: BLE001 任何异常都要停下整条流水线
                fail(exc)

        thread = threading.Thread(target=wrapper, name=f"infer-{name}", daemon=True)
        thread.start()
        return thread

    started = time.perf_counter()
    threads = [
        spawn("take", take),
        spawn("infer", infer),
        spawn("paint", paint),
        spawn("emit", emit),
    ]
    try:
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
    finally:
        output.close_all(sinks)
    seconds = time.perf_counter() - started
    dropped = q_frames.dropped + q_dets.dropped + q_drawn.dropped
    if dropped:
        logs.info("实时模式丢了 %d 帧，队列再大一点会少丢一些", dropped)
    return dict(
        summarize(recorder),
        frames=done[0],
        seconds=round(seconds, 3),
        fps=_fps(done[0], seconds),
        dropped=dropped,
    )


def make_predictor(
    card: ModelCard,
    *,
    backend: str = "",
    conf: dict[str, float] | None = None,
    iou: float = 0.45,
    imgsz: int | None = None,
) -> tuple[Predictor, dict[str, float]]:
    """按每类阈值造一个预测器。

    预测器只认一个 conf，所以先按最小的一类阈值取候选（宁可多留几个框），
    再由 ``keep_by_conf`` 逐类筛掉不够的。

    Args:
        card: 模型说明。
        backend: 临时换后端；空表示用模型自己的。
        conf: 每类阈值；不写就从模型说明里读。
        iou: NMS 的 IoU 下限。
        imgsz: 输入尺寸；不写就用训练时的。

    Returns:
        （预测器，每类实际用的阈值）。

    Raises:
        ConfigError: 模型说明里没有阈值。
        RegistryError: 这个后端没有实现，或者缺可选依赖。
    """
    used = dict(conf) if conf else thresholds(card)
    floor = min(used.values()) if used else 0.25
    predictor = build(card, backend=backend, conf=floor, iou=iou, imgsz=imgsz or card.imgsz)
    return predictor, used


def keep_by_conf(detections: list[Detection], conf: dict[str, float]) -> list[Detection]:
    """按每类阈值筛一遍，把预测器那一个 conf 补齐成每类一个。"""
    return [det for det in detections if float(det.conf) >= float(conf.get(det.cls, 0.0))]


def summarize(recorder: perf.Recorder) -> dict[str, Any]:
    """把计时整理成表：每段的平均、P95、占比，外加两种跑法的估算帧率。

    Args:
        recorder: 这次运行的计时器（线程里用的是同一个实例）。

    Returns:
        ``stages``（每段一行）、``slowest``（最慢那一段的名字）、
        ``serial_fps``（串行一帧一帧做的估算值）、``pipeline_fps``（只受最慢一段限制时的上限）。
    """
    rows: list[dict[str, Any]] = []
    means: dict[str, float] = {}
    for name in STAGES:
        stage = recorder.stages.get(name)
        if stage is None:
            continue
        mean = stage.total / stage.count if stage.count else 0.0
        means[name] = mean
        rows.append(
            {
                "name": name,
                "mean_s": round(mean, 6),
                "p95_s": round(stage.percentile(0.95), 6),
                "share": 0.0,
            }
        )
    total = sum(means.values())
    for row in rows:
        row["share"] = round(means[row["name"]] / total, 4) if total else 0.0
    slowest = max(means, key=lambda name: means[name]) if means else ""
    return {
        "stages": rows,
        "slowest": slowest,
        "serial_fps": _fps(1, total),
        "pipeline_fps": _fps(1, means.get(slowest, 0.0)) if slowest else 0.0,
    }


def _fps(count: float, seconds: float) -> float:
    """每秒几帧（保留两位）。"""
    return round(count / seconds, 2) if seconds > 0 else 0.0
