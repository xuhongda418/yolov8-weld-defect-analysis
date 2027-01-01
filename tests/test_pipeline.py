"""一条线跑到底：原始数据 → 质检 → 清洗 → 划分 → 导出 → 版本。

这是整条数据链路唯一需要整体验证的地方：单看每个模块都对，串起来也可能出错。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from odplatform.common import fileio, paths
from odplatform.data import pipeline
from odplatform.data.core import version as versions


def draw_weld(path: Path, index: int) -> tuple[int, int]:
    """画一张有焊缝和缺陷的图。"""
    width, height = 320, 120
    image = Image.new("RGB", (width, height), (80, 80, 80))
    canvas = ImageDraw.Draw(image)
    canvas.rectangle((0, 40, width, 80), fill=(120, 120, 118))
    cx = 40 + index * 45
    canvas.ellipse((cx - 6, 54, cx + 6, 66), fill=(30, 30, 30))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=90)
    return width, height


def voc(path: Path, name: str, width: int, height: int, box: tuple[int, int, int, int]) -> str:
    """一份 VOC 标注。"""
    x1, y1, x2, y2 = box
    return f"""<annotation>
  <filename>{name}.jpg</filename>
  <size><width>{width}</width><height>{height}</height><depth>3</depth></size>
  <object><name>porosity</name><difficult>0</difficult>
    <bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>
  </object>
</annotation>
"""


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """初好工作区、放好 6 张带标注的图、写好配置。"""
    monkeypatch.setenv("ODP_HOME", str(tmp_path))
    paths.ensure_workspace(tmp_path)
    raw = tmp_path / "data" / "raw" / "weld"
    for index in range(6):
        name = f"site01_{index:04d}"
        width, height = draw_weld(raw / "JPEGImages" / "site01" / f"{name}.jpg", index)
        cx = 40 + index * 45
        text = voc(raw / "Annotations" / "site01" / f"{name}.xml", name, width, height, (cx - 6, 54, cx + 6, 66))
        target = raw / "Annotations" / "site01" / f"{name}.xml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    fileio.write_yaml(
        tmp_path / "configs" / "datasets" / "weld.yaml",
        {
            "name": "weld",
            "format": "voc",
            "task": "detect",
            "classes": ["porosity"],
            "display_names": {"porosity": "气孔"},
            "source": {"dir": "weld", "missing_label": "no_objects"},
            "split": {"method": "stratified", "ratios": [0.6, 0.2, 0.2], "seed": 0, "min_per_class": 1},
            "weld": {"sections": 8, "geometry": {"mm_per_px": 0.05}},
        },
    )
    return tmp_path


def test_prepare_creates_version(workspace: Path) -> None:
    """第一次 prepare：生成版本、导出 YOLO、写出报告。"""
    result = pipeline.prepare("weld")
    assert result["created"] is True
    found = versions.find_version("weld", result["version"])
    assert found.label.startswith("weld@")
    assert found.data_yaml().is_file()
    data = fileio.read_yaml(found.data_yaml())
    assert data["names"] == ["porosity"]
    assert data["nc"] == 1
    assert (found.dir / "manifest.jsonl").is_file()
    assert (found.dir / "split.json").is_file()
    assert versions.verify(found) == []
    report = workspace / "runs" / result["ref"] / "report.json"
    assert report.is_file()


def test_prepare_reuses_same_version(workspace: Path) -> None:
    """同样的数据、同样的设置，第二次直接复用，不重复生成。"""
    first = pipeline.prepare("weld")
    second = pipeline.prepare("weld")
    assert second["created"] is False
    assert second["version"] == first["version"]
    assert len(versions.list_versions("weld")) == 1


def test_prepare_changes_version_when_settings_change(workspace: Path) -> None:
    """改了焊缝设置，版本编号就变——这是“设置也进指纹”的意义。"""
    first = pipeline.prepare("weld")
    path = workspace / "configs" / "datasets" / "weld.yaml"
    data = fileio.read_yaml(path)
    data["weld"]["sections"] = 12
    fileio.write_yaml(path, data)
    second = pipeline.prepare("weld")
    assert second["version"] != first["version"]
    assert second["created"] is True


def test_check_writes_report(workspace: Path) -> None:
    """只质检也会留下报告，方便反复改。"""
    result = pipeline.check("weld")
    assert result["ref"].startswith("weld/data/")
    assert (workspace / "runs" / result["ref"] / "report.json").is_file()
    assert result["report"].errors == 0


def test_export_labels_are_yolo(workspace: Path) -> None:
    """导出的标签是 cls cx cy w h，五列、归一化。"""
    result = pipeline.prepare("weld")
    found = versions.find_version("weld", result["version"])
    labels = list((found.export_dir() / "labels").rglob("*.txt"))
    assert labels
    line = labels[0].read_text(encoding="utf-8").strip().split()
    assert len(line) == 5
    assert line[0] == "0"
    assert all(0.0 <= float(value) <= 1.0 for value in line[1:])
