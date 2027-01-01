"""每 N 帧存一张画好框的图。

在线模式下一帧一存会把磁盘写满，所以默认只按每 N 帧抽一张；离线验收时写 every: 1。
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

from odplatform.common import fileio
from odplatform.infer.frames import Frame
from odplatform.infer.output import OUTPUTS
from odplatform.models.prediction import Detection

FOLDER = "frames"


@OUTPUTS.register("images", description="每 N 帧存一张画好框的图，放在 frames/ 下")
class ImagesOutput:
    """把画好框的图存成 JPEG。

    Args:
        folder: 运行目录。
        every: 每几帧存一张，1 表示每帧都存。
        quality: JPEG 质量，1～100。
    """

    def __init__(self, folder: Path, *, every: int = 1, quality: int = 90) -> None:
        self.folder = Path(folder) / FOLDER
        fileio.ensure_dir(self.folder)
        self.every = max(1, int(every))
        self.quality = min(100, max(1, int(quality)))

    def write(self, frame: Frame, detections: list[Detection], rendered: Image.Image | None) -> None:
        """按帧号取模决定要不要存这一帧。"""
        if frame.index % self.every:
            return
        image = rendered if rendered is not None else frame.image
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=self.quality)
        fileio.atomic_write_bytes(self.folder / f"{frame.index:06d}.jpg", buffer.getvalue())

    def close(self) -> None:
        """图是一张张原子写下的，没有要收尾的。"""
