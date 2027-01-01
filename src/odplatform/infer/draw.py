"""把一帧画成给人看的图。

框、中文标签、区段分界、顶部汇总条，都在这一处画好，命令行、Web 端、桌面端看到的是同一张图。
“焊缝展开定位”靠的就是右上角那行汇总和竖着的区段线：一眼能看出这一帧的缺陷落在第几段。
"""

from __future__ import annotations

from PIL import Image, ImageDraw

from odplatform.common.draw import (
    draw_detections,
    draw_sections,
    find_font,
    font_size_for,
    text_size,
)
from odplatform.infer.frames import Frame
from odplatform.models.prediction import Detection

#: 汇总条底色（黑，半透明）。
BAND = (0, 0, 0, 150)


def render(
    frame: Frame,
    detections: list[Detection],
    *,
    display_names: dict[str, str],
    style: str = "box",
    show_conf: bool = True,
    sections: int = 0,
    orientation: str = "horizontal",
) -> Image.Image:
    """画好这一帧。

    Args:
        frame: 一帧。
        detections: 这一帧的检测结果。
        display_names: 类别名 → 画在图上的中文。
        style: ``box`` 整框，或 ``corner`` 只画四角。
        show_conf: 标签里带不带置信度。
        sections: 焊缝分几段；大于 1 时画出分界线和段号。
        orientation: 焊缝走向，``horizontal`` 竖线分段，``vertical`` 横线分段。

    Returns:
        画好的 RGB 图（原图不动）。
    """
    image = draw_detections(
        frame.image,
        detections,
        names=display_names,
        style=style,
        show_conf=show_conf,
    )
    count = int(sections or 0)
    if count > 1:
        image = draw_sections(image, sections=bands(count), axis=orientation)
    return _banner(image, frame.index, detections)


def bands(count: int) -> list[dict]:
    """把焊缝长度等分成几段，写成 draw_sections 认的样子。

    Args:
        count: 段数。

    Returns:
        每段一个 ``{"index": 段号, "start": 起点比例, "end": 终点比例}``。
    """
    step = 1.0 / max(1, count)
    return [
        {"index": index + 1, "start": index * step, "end": (index + 1) * step}
        for index in range(max(1, count))
    ]


def _banner(image: Image.Image, index: int, detections: list[Detection]) -> Image.Image:
    """顶部汇总条：帧号和“缺陷 N 处（每类几个）”。"""
    width, height = image.size
    font = find_font(font_size_for(width, height))
    text = f"#{index}  缺陷 {len(detections)} 处"
    counts = _counts(detections)
    if counts:
        text += "（" + " · ".join(f"{cls} {num}" for cls, num in counts.items()) + "）"
    _, text_height = text_size(font, text)
    pad = max(4, round(text_height * 0.5))
    band = min(height, text_height + pad * 2)
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rectangle((0, 0, width, band), fill=BAND)
    canvas = Image.alpha_composite(image.convert("RGBA"), overlay)
    ImageDraw.Draw(canvas).text((pad, pad), text, fill=(255, 255, 255), font=font)
    return canvas.convert("RGB")


def _counts(detections: list[Detection]) -> dict[str, int]:
    """每类几个，按在画面上从显眼到不显眼的顺序。"""
    counts: dict[str, int] = {}
    for det in sorted(detections, key=lambda d: -float(d.conf)):
        counts[det.cls] = counts.get(det.cls, 0) + 1
    return counts
