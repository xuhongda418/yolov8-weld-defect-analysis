"""焊缝领域层：ROI、位置、区段、高发区段、判级、帕累托、展开图。

这一层是本系统的“专业部分”，算式对不上，后面的统计全是错的，所以测得细一点。
"""

from __future__ import annotations

from PIL import Image, ImageDraw

from odplatform.data.core.model import Box
from odplatform.weld import geometry, heatmap, quality, render, roi, sections, transforms
from odplatform.weld.unwrap import bounds, locate, section_of, side_of


def test_axis_position_and_section() -> None:
    """横向焊缝：t 沿 x，lateral 沿 y。"""
    area = roi.ROI(0, 100, 1000, 200, "test")
    position = locate(
        Box(90, 190, 110, 210),
        roi=area,
        sections=10,
        orientation="horizontal",
        lateral_bounds=(0.33, 0.67),
        scale=geometry.scale_of(0.05),
    )
    assert position.t == 0.1
    assert position.section == 2
    assert position.side == "middle"
    assert position.length_mm == 5.0
    assert position.offset_mm == 0.0
    assert position.side_text == "中部"


def test_section_and_side_bounds() -> None:
    """边界值不能落空：0 归第一段，1 归最后一段。"""
    assert section_of(0.0, 10) == 1
    assert section_of(0.999, 10) == 10
    assert section_of(1.0, 10) == 10
    assert side_of(0.1, (0.33, 0.67)) == "left"
    assert side_of(0.5, (0.33, 0.67)) == "middle"
    assert side_of(0.9, (0.33, 0.67)) == "right"
    assert [row["index"] for row in bounds(4)] == [1, 2, 3, 4]


def test_vertical_weld() -> None:
    """竖向焊缝：t 沿 y。"""
    area = roi.ROI(0, 0, 200, 1000, "test")
    position = locate(Box(10, 495, 30, 505), roi=area, sections=5, orientation="vertical")
    assert position.t == 0.5
    assert position.section == 3


def record(parts: list[int], cls: str = "porosity") -> dict:
    """造一条焊缝的分析记录。"""
    defects = [
        {
            "cls": cls,
            "conf": 0.8,
            "area_mm2": 1.0,
            "position": {"section": index, "side": "middle"},
        }
        for index in parts
    ]
    return {"weld_length_mm": 1000.0, "weld_area_mm2": 100000.0, "defects": defects, "batch": "B1"}


def test_section_summary_and_hot_spot() -> None:
    """区段统计给出数量、密度，并挑出真正集中的那一段。"""
    rows = [record([6, 6, 6, 6, 6, 1, 2])]
    summary = sections.summarize(rows, sections=10, classes=["porosity"])
    assert summary["totals"]["count"] == 7
    assert summary["sections"][5]["count"] == 5
    assert summary["sections"][5]["density"] > summary["sections"][0]["density"]
    hot = sections.hot_spots(summary["sections"])
    assert hot and hot[0]["index"] == 6


def test_even_distribution_has_no_hot_spot() -> None:
    """大家一样多的时候不能硬说某一段高发。"""
    summary = sections.summarize([record([1, 2, 3, 4, 5])], sections=10, classes=["porosity"])
    hot = sections.hot_spots(summary["sections"])
    assert len(hot) <= 1


def test_heatmap_matrix() -> None:
    """热力图的行是批次，列是区段。"""
    grid = heatmap.matrix([record([1, 1, 3])], sections=5, row_key="batch")
    assert grid["rows"] == ["B1"]
    assert grid["values"] == [[2, 0, 1, 0, 0]]
    assert grid["max"] == 2
    assert "<svg" in heatmap.to_svg(grid)


def test_grade_and_pareto() -> None:
    """判级取第一个满足的等级；帕累托按数量从多到少累计。"""
    grades = [
        {"name": "A", "max_count": 0, "max_area_ratio": 0.0, "text": "合格"},
        {"name": "B", "max_count": 2, "max_area_ratio": 0.005, "text": "轻微"},
        {"name": "D", "max_count": 9999, "max_area_ratio": 1.0, "text": "严重"},
    ]
    assert quality.grade_of(0, 0.0, grades)["name"] == "A"
    assert quality.grade_of(2, 0.004, grades)["name"] == "B"
    assert quality.grade_of(3, 0.0001, grades)["name"] == "D"
    rows = quality.pareto({"porosity": 8, "crack": 2})
    assert [row["cls"] for row in rows] == ["porosity", "crack"]
    assert rows[0]["cumulative"] == 0.8
    assert rows[-1]["cumulative"] == 1.0


def test_quality_summary() -> None:
    """缺陷率 = 有缺陷的焊缝 / 全部焊缝。"""
    rows = [record([1]), record([]), record([3, 3])]
    result = quality.summarize(rows, classes=["porosity"], grades=[{"name": "A", "max_count": 0, "max_area_ratio": 0.0}])
    assert result["welds"] == 3
    assert result["defective"] == 2
    assert round(result["defect_rate"], 4) == round(2 / 3, 4)
    assert result["by_class"]["porosity"]["count"] == 3


def test_auto_roi_finds_band() -> None:
    """自动 ROI 能找到画面中间那条亮焊缝。"""
    image = Image.new("RGB", (400, 300), (60, 60, 60))
    ImageDraw.Draw(image).rectangle((0, 110, 400, 190), fill=(150, 150, 150))
    area = roi.find(image, "auto", {"orientation": "horizontal"})
    assert area.source.startswith("auto")
    assert area.y <= 110 and area.y2 >= 190
    assert area.height < 300


def test_fixed_roi_and_margin() -> None:
    """写死的比例框按比例换算。"""
    image = Image.new("RGB", (200, 100))
    area = roi.find(image, "fixed", {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.6})
    assert (area.x, area.y, area.width, area.height) == (20.0, 20.0, 100.0, 60.0)


def test_transforms_keep_size() -> None:
    """预处理链只改像素，不改尺寸。"""
    image = Image.new("RGB", (120, 80), (90, 90, 90))
    result = transforms.apply_chain(image, [("clahe", {"clip": 2.0, "grid": 4}), ("denoise", {"k": 3})])
    assert result.size == image.size


def test_unfold_svg_marks_every_defect() -> None:
    """展开图里每个缺陷都要有落点。"""
    rows = record([1, 5]).copy()
    rows["weld_id"] = "weld-001"
    for index, defect in enumerate(rows["defects"]):
        defect["position"].update({"t": 0.1 + index * 0.5, "lateral": 0.4, "side_text": "中部"})
    svg = render.unfold_svg(rows, sections=10)
    assert svg.count("<circle") == 2
    assert "weld-001" in svg
