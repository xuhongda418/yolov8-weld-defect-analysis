"""画框、写字、找中文字体。

框架自带的绘制写不出中文，标签一多还会互相盖住。这里统一配色、随图片大小缩放、
标签自动避让，推理、评估、Web 端画出来的图长得一样。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

#: 依次取用：同一张图里类别顺序固定，颜色就固定。
PALETTE: tuple[tuple[int, int, int], ...] = (
    (29, 98, 221),  # 蓝
    (191, 82, 4),  # 橙
    (11, 128, 85),  # 绿
    (198, 58, 94),  # 红
    (124, 77, 255),  # 紫
    (0, 137, 149),  # 青
    (163, 120, 0),  # 土黄
    (91, 103, 112),  # 灰
)

FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/PingFang.ttc",
)


@lru_cache(maxsize=64)
def find_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """找一款能写中文的字体。找不到就用 Pillow 自带的（中文会变成方块）。"""
    env = os.environ.get("ODP_FONT")
    for candidate in ([env] if env else []) + list(FONT_CANDIDATES):
        if candidate and Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def color_for(key: str | int) -> tuple[int, int, int]:
    """按类别名或编号取颜色。"""
    index = key if isinstance(key, int) else sum(map(ord, str(key)))
    return PALETTE[index % len(PALETTE)]


def thickness_for(width: int, height: int, *, base: float = 1.0) -> int:
    """线宽随图片大小缩放，小图不至于糊，大图不至于细。"""
    return max(1, round(min(width, height) / 640 * 2 * base))


def font_size_for(width: int, height: int) -> int:
    """字号随图片大小缩放。"""
    return max(11, round(min(width, height) / 640 * 18))


def text_size(font: Any, text: str) -> tuple[int, int]:
    """文字的宽高。"""
    left, top, right, bottom = font.getbbox(text)
    return right - left, bottom - top


class _Placed:
    """已经放过的标签，用来避让。"""

    def __init__(self) -> None:
        self.boxes: list[tuple[int, int, int, int]] = []

    def free(self, box: tuple[int, int, int, int]) -> bool:
        """这块地方有没有被占。"""
        x1, y1, x2, y2 = box
        return not any(x1 < b[2] and b[0] < x2 and y1 < b[3] and b[1] < y2 for b in self.boxes)

    def take(self, box: tuple[int, int, int, int]) -> None:
        """占住这块地方。"""
        self.boxes.append(box)


def draw_detections(
    image: Image.Image,
    detections: list[Any],
    *,
    names: dict[str, str] | None = None,
    style: str = "box",
    show_conf: bool = True,
    thickness: float = 1.0,
) -> Image.Image:
    """在图上画缺陷框和标签。

    Args:
        image: 原图（不会被改动，返回的是副本）。
        detections: 检测结果，每项要有 ``cls``、``conf`` 和 ``box``（x1、y1、x2、y2）。
        names: 类别名 → 显示名（中文）。不写就显示类别名本身。
        style: ``box`` 整框，或 ``corner`` 只画四角，画面更干净。
        show_conf: 标签里带不带置信度。
        thickness: 线宽倍数。

    Returns:
        画好的图。
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    line = thickness_for(width, height, base=thickness)
    font = find_font(font_size_for(width, height))
    placed = _Placed()
    labels = names or {}

    for det in sorted(detections, key=lambda d: -float(getattr(d, "conf", 0.0))):
        box = det.box
        x1, y1, x2, y2 = (float(box.x1), float(box.y1), float(box.x2), float(box.y2))
        color = color_for(getattr(det, "cls", ""))
        if style == "corner":
            _corners(draw, (x1, y1, x2, y2), color, line)
        else:
            draw.rectangle((x1, y1, x2, y2), outline=color, width=line)
        text = labels.get(getattr(det, "cls", ""), str(getattr(det, "cls", "")))
        if show_conf and getattr(det, "conf", None) is not None:
            text = f"{text} {float(det.conf):.2f}"
        _label(draw, text, (x1, y1), color, font, placed, line, height)
    return canvas


def _corners(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    color: tuple[int, int, int],
    line: int,
) -> None:
    """只画四角，用于“角标代替整框”的清爽画法。"""
    x1, y1, x2, y2 = box
    arm = max(6, min(x2 - x1, y2 - y1) * 0.22)
    for (ax, ay, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        draw.line([(ax, ay), (ax + dx * arm, ay)], fill=color, width=line)
        draw.line([(ax, ay), (ax, ay + dy * arm)], fill=color, width=line)


def _label(
    draw: ImageDraw.ImageDraw,
    text: str,
    anchor: tuple[float, float],
    color: tuple[int, int, int],
    font: Any,
    placed: _Placed,
    line: int,
    image_height: int,
) -> None:
    """在框的左上角写标签，位置被占了就往上挪。"""
    tw, th = text_size(font, text)
    x, y = anchor
    pad = 3
    w, h = tw + pad * 2, th + pad * 2
    top = y - h - line
    tries = (top, y + line, top - h, y + h + line, top - 2 * h)
    for candidate in tries:
        if candidate >= 0 and candidate + h <= image_height:
            box = (round(x), round(candidate), round(x + w), round(candidate + h))
            if placed.free(box):
                top = candidate
                placed.take(box)
                break
    else:
        top = max(0, min(top, image_height - h))
        placed.take((round(x), round(top), round(x + w), round(top + h)))
    draw.rectangle((x, top, x + w, top + h), fill=color)
    draw.text((x + pad, top + pad), text, fill=(255, 255, 255), font=font)


def draw_sections(
    image: Image.Image,
    *,
    sections: list[dict],
    axis: str = "horizontal",
    color: tuple[int, int, int] = (29, 98, 221),
) -> Image.Image:
    """在焊缝图上画出区段分界和区段编号，用于“展开定位”的说明图。

    Args:
        image: 原图。
        sections: 每段要有 ``start``、``end``（占焊缝长度的比例）和 ``index``。
        axis: 焊缝走向，``horizontal`` 或 ``vertical``。
        color: 分界线的颜色。
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    font = find_font(font_size_for(width, height))
    line = max(1, thickness_for(width, height) // 2)
    for section in sections:
        start, end = float(section["start"]), float(section["end"])
        if axis == "horizontal":
            x1, x2 = start * width, end * width
            draw.line([(x1, 0), (x1, height)], fill=color, width=line)
            draw.text((x1 + 4, 4), f"#{section['index']}", fill=color, font=font)
            del x2
        else:
            y1 = start * height
            draw.line([(0, y1), (width, y1)], fill=color, width=line)
            draw.text((4, y1 + 2), f"#{section['index']}", fill=color, font=font)
    return canvas
