"""写成一个 mp4。

演示和回放用：讲义里的那段视频就是它出的。openCV 装在 infer 组里，
没装的时候实例化就报错，不会等到写第一帧才发现。
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from odplatform.common import fileio
from odplatform.common.errors import RegistryError
from odplatform.infer.frames import Frame
from odplatform.infer.output import OUTPUTS
from odplatform.models.prediction import Detection

NAME = "output.mp4"


@OUTPUTS.register(
    "video",
    description="写成一个 mp4（需要 infer 组：uv sync --extra infer）",
    requires="cv2",
    extra="infer",
)
class VideoOutput:
    """把每帧编进一个 mp4，尺寸取第一帧。

    Args:
        folder: 运行目录。
        fps: 写进视频的帧率；实时流按源帧率填，离线批量按估算帧率填。
    """

    def __init__(self, folder: Path, *, fps: float = 25.0) -> None:
        import numpy

        self._cv2 = _cv2()
        self._np = numpy
        self.path = Path(folder) / NAME
        fileio.ensure_dir(self.path.parent)
        self.fps = max(1.0, float(fps))
        self._writer = None

    def write(self, frame: Frame, detections: list[Detection], rendered: Image.Image | None) -> None:
        """写一帧；第一帧决定视频尺寸。"""
        image = (rendered if rendered is not None else frame.image).convert("RGB")
        if self._writer is None:
            self._writer = self._cv2.VideoWriter(
                str(self.path),
                self._cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                image.size,
            )
            if not self._writer.isOpened():
                raise RegistryError(
                    f"写不出视频文件：{self.path.name}",
                    hint="换一个目录试试；有的环境缺 mp4 编码器，可以改用 images 输出",
                )
        array = self._cv2.cvtColor(self._np.asarray(image), self._cv2.COLOR_RGB2BGR)
        self._writer.write(array)

    def close(self) -> None:
        """收尾：把视频文件写完整，不然播放器打不开。"""
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def _cv2():
    """取 cv2；缺的时候说清楚怎么装。"""
    try:
        import cv2
    except ImportError:
        raise RegistryError(
            "视频输出需要 opencv-python，当前环境没有安装",
            hint="uv sync --extra infer",
        ) from None
    return cv2
