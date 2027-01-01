"""找焊缝数据：把可用的公开数据集线索列出来，并把下载好的数据放进 data/raw/weld/。

没有网络也能用：先看 --list，自己下载；或者 --demo 生成一份演示数据先把流程跑通。

用法：
    uv run python tools/fetch_dataset.py --list
    uv run python tools/fetch_dataset.py --copy D:\\downloads\\weld.zip
    uv run python tools/fetch_dataset.py --demo 36
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from PIL import Image

#: 公开数据集线索。名称、地址与授权请以官网为准，下载前先看清许可。
LEADS = (
    (
        "GDXray（Weld 系列）",
        "http://dmery.ing.puc.cl/index.php/material/gdxray/",
        "射线（X-ray）焊缝图像，含气孔、裂纹、未焊透。不是表面缺陷，需先确认与研究题目是否一致；学术使用要引用原论文。",
    ),
    (
        "RIAWELC",
        "https://www.kaggle.com/datasets（搜索 RIAWELC）",
        "射线焊缝缺陷：气孔、未熔合、裂纹、未焊透等。同样属于内部缺陷影像。",
    ),
    (
        "Roboflow Universe：welding defect",
        "https://universe.roboflow.com（搜索 welding defect / weld seam）",
        "多数是表面焊缝缺陷，可直接导出 YOLO 格式，类别常见 porosity、crack、spatter。导出后把文件夹放进 data/raw/weld。",
    ),
    (
        "Kaggle：Welding Defect Dataset",
        "https://www.kaggle.com/datasets（搜索 welding defect）",
        "表面焊缝图，质量参差；适合先做小规模试验，注意核对类别定义。",
    ),
    (
        "NEU-DET（钢材表面缺陷）",
        "http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm",
        "钢板表面六类缺陷（crazing、inclusion、patches、pitted_surface、rolled-in_scale、scratches）。不是焊缝，可作为“钢材表面缺陷”对照实验。",
    ),
)


def show_leads() -> None:
    """打印数据集线索。"""
    print("公开焊缝数据集线索（下载前请核对授权与类别定义）：")
    for name, url, note in LEADS:
        print(f"\n- {name}\n  {url}\n  {note}")
    print("\n建议：先用 --demo 生成演示数据把流程跑通，再换成真实数据。")


def copy_into(src: Path, out: Path) -> dict:
    """把一个目录或 zip 放进原始数据目录。

    Args:
        src: 目录或 .zip。
        out: 目标目录，默认 data/raw/weld。

    Returns:
        统计：图片张数、输出目录。
    """
    if not src.exists():
        raise SystemExit(f"找不到 {src}")
    out.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        for item in src.iterdir():
            target = out / item.name
            if item.is_dir():
                shutil.copytree(item, target, dirs_exist_ok=True)
            else:
                shutil.copy2(item, target)
    else:
        with zipfile.ZipFile(src) as archive:
            archive.extractall(out)
    images = [p for p in out.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")]
    return {"images": len(images), "out": str(out)}


def check(out: Path) -> dict:
    """看看原始数据里有什么。"""
    if not out.exists():
        return {"images": 0, "out": str(out), "note": "目录不存在"}
    images = [p for p in out.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")]
    sizes: dict[str, int] = {}
    for path in images[:200]:
        try:
            with Image.open(path) as image:
                key = f"{image.width}×{image.height}"
        except OSError:
            key = "读不开"
        sizes[key] = sizes.get(key, 0) + 1
    return {"images": len(images), "out": str(out), "sizes": sizes}


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="焊缝数据线索与导入")
    parser.add_argument("--list", action="store_true", help="列出公开数据集线索")
    parser.add_argument("--copy", metavar="PATH", help="把目录或 zip 放进 data/raw/weld")
    parser.add_argument("--demo", type=int, metavar="N", help="生成 N 张演示数据")
    parser.add_argument("--check", action="store_true", help="看看原始数据里有什么")
    parser.add_argument("--out", default="data/raw/weld", help="原始数据目录")
    args = parser.parse_args()
    out = Path(args.out)
    if args.list or not any((args.copy, args.demo, args.check)):
        show_leads()
    if args.copy:
        result = copy_into(Path(args.copy), out)
        print(f"已导入 {result['images']} 张图：{result['out']}")
        print("下一步：uv run odp data new weld --format voc（YOLO 格式改成 --format yolo）")
    if args.demo:
        import sys

        sys.path.insert(0, str(Path(__file__).parent))
        from make_demo_weld import build

        result = build(out, args.demo)
        print(f"已生成演示数据：{result['images']} 张、{result['objects']} 个缺陷")
    if args.check:
        result = check(out)
        print(f"原始数据：{result['images']} 张（{result['out']}）")
        for size, count in (result.get("sizes") or {}).items():
            print(f"  {size}: {count} 张")


if __name__ == "__main__":
    main()
