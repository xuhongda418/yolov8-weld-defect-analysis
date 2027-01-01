"""每帧一行 JSONL。

最常用、也最该有的一个输出：后面判级、统计区段、Web 端回放都只读它。
用 ``FrameResult.to_dict()`` 写出，和评估、Web 端读进来的是同一个结构。
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from odplatform.common import fileio
from odplatform.infer.frames import Frame
from odplatform.infer.output import OUTPUTS
from odplatform.models.prediction import Detection, FrameResult

NAME = "detections.jsonl"


@OUTPUTS.register("json", description="每帧一行写进 detections.jsonl")
class JsonOutput:
    """把每帧的结果追加进同一个 JSONL。

    Args:
        folder: 运行目录。
    """

    def __init__(self, folder: Path) -> None:
        self.path = Path(folder) / NAME
        fileio.ensure_dir(self.path.parent)

    def write(self, frame: Frame, detections: list[Detection], rendered: Image.Image | None) -> None:
        """写一行；没检测到目标也要写，空帧本身是信息。"""
        row = FrameResult(
            index=frame.index,
            source=frame.source,
            timestamp=frame.timestamp,
            width=frame.width,
            height=frame.height,
            detections=list(detections),
        )
        fileio.append_jsonl(self.path, row.to_dict())

    def close(self) -> None:
        """每行都是写完就关，没有要收尾的。"""
