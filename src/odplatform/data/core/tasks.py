"""任务类型。

数据模块四种任务都能读写；训练之后的评估、推理只做检测（与本系统一致：焊缝缺陷是一个个框）。
"""

from __future__ import annotations

DETECT = "detect"
SEGMENT = "segment"
OBB = "obb"
POSE = "pose"

TASKS = (DETECT, SEGMENT, OBB, POSE)

TASK_TEXT = {
    DETECT: "目标检测",
    SEGMENT: "实例分割",
    OBB: "旋转框",
    POSE: "关键点",
}


def check_task(task: str) -> str:
    """核对任务类型。"""
    if task not in TASKS:
        from odplatform.common.errors import ConfigError

        raise ConfigError(
            f"不认识的 task：{task}",
            hint=f"可选的有：{'、'.join(TASKS)}；焊缝缺陷检测写 detect",
        )
    return task
