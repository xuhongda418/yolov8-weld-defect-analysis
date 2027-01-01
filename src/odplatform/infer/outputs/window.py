"""开一个窗口实时看。

调摄像头的时候最有用的输出：画面出不出得来、延迟多大，看一眼就知道。
按 Esc 或者关掉窗口，都当作人工中断，整条流水线一起停下。
"""

from __future__ import annotations

import contextlib
from pathlib import Path

from PIL import Image

from odplatform.common.errors import RegistryError
from odplatform.infer.frames import Frame
from odplatform.infer.output import OUTPUTS
from odplatform.models.prediction import Detection

ESC = 27


@OUTPUTS.register(
    "window",
    description="开一个窗口实时看，按 Esc 停（需要 infer 组：uv sync --extra infer）",
    requires="cv2",
    extra="infer",
)
class WindowOutput:
    """把画好框的图显示在一个窗口里。

    Args:
        folder: 运行目录（窗口用不上，为了统一约定留着）。
        title: 窗口标题。
    """

    def __init__(self, folder: Path, *, title: str = "odp infer") -> None:
        import numpy

        self._cv2 = _cv2()
        self._np = numpy
        self.title = str(title)
        del folder  # 窗口不落盘

    def write(self, frame: Frame, detections: list[Detection], rendered: Image.Image | None) -> None:
        """显示一帧。

        Raises:
            KeyboardInterrupt: 人按了 Esc 或者关掉了窗口。
        """
        cv2 = self._cv2
        image = (rendered if rendered is not None else frame.image).convert("RGB")
        cv2.imshow(self.title, cv2.cvtColor(self._np.asarray(image), cv2.COLOR_RGB2BGR))
        if (cv2.waitKey(1) & 0xFF) == ESC or not self._visible():
            raise KeyboardInterrupt

    def close(self) -> None:
        """关窗口。一帧都没显示过时窗口还不存在，关不掉也不算错。"""
        with contextlib.suppress(self._cv2.error):
            self._cv2.destroyWindow(self.title)

    def _visible(self) -> bool:
        """窗口还在不在（点了右上角的叉就不在了）。"""
        try:
            return self._cv2.getWindowProperty(self.title, self._cv2.WND_PROP_VISIBLE) >= 1
        except self._cv2.error:
            return False


def _cv2():
    """取 cv2；缺的时候说清楚怎么装。"""
    try:
        import cv2
    except ImportError:
        raise RegistryError(
            "窗口输出需要 opencv-python，当前环境没有安装",
            hint="uv sync --extra infer",
        ) from None
    return cv2
