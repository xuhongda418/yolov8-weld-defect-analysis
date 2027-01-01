"""生成一份可复现的焊缝演示数据（VOC 格式）。

用途只有一个：在没有真实数据、也不想先下载几个 GB 的时候，把整条流程跑通——
数据 → 质检 → 划分 → 训练（demo）→ 评估 → 推理 → 展开与区段分析 → 报告。
演示数据是画出来的，**任何指标都不能写进论文**；拿到真实数据后，把它放进 data/raw/weld/ 即可切换。

用法：
    uv run python tools/make_demo_weld.py --count 36 --clean
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image, ImageDraw, ImageFilter

SITES = ("site01", "site02", "site03")
CLASSES = ("porosity", "crack", "spatter")


def make_image(rng: random.Random, width: int, height: int, site: str) -> tuple[Image.Image, list[tuple[str, tuple[int, int, int, int]]]]:
    """画一张带缺陷的焊缝图。

    Returns:
        （图片，缺陷列表），缺陷是（类别，左上右下像素框）。
    """
    base = 92 + SITES.index(site) * 18  # 三个工位的整体亮度不同，方便按工位对比
    image = Image.new("RGB", (width, height), (base, base, base))
    draw = ImageDraw.Draw(image)
    top, bottom = int(height * 0.30), int(height * 0.70)
    draw.rectangle((0, top, width, bottom), fill=(base + 28, base + 28, base + 26))
    for x in range(0, width, 7):  # 焊道纹理
        shade = rng.randint(-10, 10)
        draw.line(
            [(x, top + rng.randint(0, 6)), (x + rng.randint(-3, 3), bottom - rng.randint(0, 6))],
            fill=(base + 28 + shade, base + 28 + shade, base + 26 + shade),
        )
    for _ in range(120):  # 背景噪点
        x, y = rng.randrange(width), rng.randrange(height)
        value = base + rng.randint(-14, 14)
        draw.point((x, y), fill=(value, value, value))

    defects: list[tuple[str, tuple[int, int, int, int]]] = []
    if rng.random() < 0.12:  # 约一成是没有缺陷的负样本
        return image.filter(ImageFilter.GaussianBlur(0.4)), defects
    for _ in range(rng.randint(1, 7)):
        kind = rng.choices(CLASSES, weights=(0.55, 0.2, 0.25))[0]
        cx = rng.randint(30, width - 30)
        cy = rng.randint(top + 12, bottom - 12)
        if kind == "porosity":
            radius = rng.randint(5, 12)
            draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(30, 30, 32))
            defects.append((kind, (cx - radius, cy - radius, cx + radius, cy + radius)))
        elif kind == "crack":
            length = rng.randint(35, 110)
            thickness = rng.randint(2, 4)
            x2 = min(width - 2, cx + length)
            draw.line([(cx, cy), (x2, cy + rng.randint(-6, 6))], fill=(18, 18, 20), width=thickness)
            defects.append((kind, (cx, cy - thickness, x2, cy + thickness)))
        else:
            radius = rng.randint(2, 5)
            draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(base - 34, base - 34, base - 32))
            defects.append((kind, (cx - radius, cy - radius, cx + radius, cy + radius)))
    return image.filter(ImageFilter.GaussianBlur(0.6)), defects


def voc_xml(path: Path, width: int, height: int, defects: list[tuple[str, tuple[int, int, int, int]]]) -> str:
    """写一份 VOC 标注。"""
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = path.parent.name
    ET.SubElement(root, "filename").text = path.name
    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"
    for cls, (x1, y1, x2, y2) in defects:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = cls
        ET.SubElement(obj, "difficult").text = "0"
        box = ET.SubElement(obj, "bndbox")
        ET.SubElement(box, "xmin").text = str(max(1, int(x1)))
        ET.SubElement(box, "ymin").text = str(max(1, int(y1)))
        ET.SubElement(box, "xmax").text = str(min(width, int(x2)))
        ET.SubElement(box, "ymax").text = str(min(height, int(y2)))
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def build(out: Path, count: int = 36, width: int = 1280, height: int = 320, seed: int = 7) -> dict:
    """生成一批图。

    Args:
        out: 输出目录，默认 data/raw/weld。
        count: 生成多少张。
        width: 图宽。
        height: 图高。
        seed: 随机种子，同一个种子结果完全一样。

    Returns:
        统计：张数、缺陷数、每个工位多少张。
    """
    images = out / "JPEGImages"
    labels = out / "Annotations"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    total = 0
    per_site: dict[str, int] = {}
    for index in range(count):
        site = SITES[index % len(SITES)]
        rng = random.Random(seed * 1000 + index)
        image, defects = make_image(rng, width, height, site)
        folder = images / site
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{site}_{index:04d}"
        path = folder / f"{name}.jpg"
        image.save(path, quality=92)
        (labels / site).mkdir(parents=True, exist_ok=True)
        (labels / site / f"{name}.xml").write_text(voc_xml(path, width, height, defects), encoding="utf-8")
        total += len(defects)
        per_site[site] = per_site.get(site, 0) + 1
    return {"images": count, "objects": total, "sites": per_site, "out": str(out)}


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="生成焊缝演示数据（VOC）")
    parser.add_argument("--out", default="data/raw/weld", help="输出目录")
    parser.add_argument("--count", type=int, default=36, help="生成多少张")
    parser.add_argument("--width", type=int, default=1280, help="图宽")
    parser.add_argument("--height", type=int, default=320, help="图高")
    parser.add_argument("--seed", type=int, default=7, help="随机种子")
    parser.add_argument("--clean", action="store_true", help="先删掉输出目录里已有的演示数据")
    args = parser.parse_args()
    out = Path(args.out)
    if args.clean and out.exists():
        for part in ("JPEGImages", "Annotations"):
            shutil.rmtree(out / part, ignore_errors=True)
    result = build(out, args.count, args.width, args.height, args.seed)
    print(f"已生成 {result['images']} 张图、{result['objects']} 个缺陷：{result['out']}")
    print("  每个工位：" + "，".join(f"{k} {v} 张" for k, v in result["sites"].items()))
    print("下一步：uv run odp data new weld --format voc")


if __name__ == "__main__":
    main()
