"""焊缝缺陷展开分布图与报告页面。

展开图把一条焊缝拉直成一条轴：横轴是沿焊缝的位置，纵轴是缺陷所在的左右位置，
每个点是一个缺陷。一眼就能看出缺陷是集中在某一段，还是散在两边。
"""

from __future__ import annotations

from html import escape

from odplatform.common.draw import PALETTE
from odplatform.weld.unwrap import SIDE_TEXT


def unfold_svg(record: dict, *, sections: int, width: int = 780) -> str:
    """一条焊缝的展开分布图。

    Args:
        record: 一条分析记录（含 defects 的 position）。
        sections: 区段数。
        width: 图的宽度。

    Returns:
        一段 SVG 字符串。
    """
    height = 168
    left, right = 54, width - 16
    span = right - left
    top, bottom = 30, 96
    count = max(2, int(sections))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%">']
    parts.append(f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>')
    title = record.get("weld_id") or record.get("image") or "焊缝"
    parts.append(
        f'<text x="0" y="14" font-size="13" fill="#18222E" font-family="sans-serif">{escape(str(title))}</text>'
    )
    for i in range(count):
        x = left + span * i / count
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom + 22}" stroke="#E4EAF0"/>')
        parts.append(
            f'<text x="{x + span / count / 2:.1f}" y="{bottom + 36}" font-size="10" fill="#51647C" text-anchor="middle">'
            f"{i + 1}</text>"
        )
    parts.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#91A1B2"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{right}" y2="{top}" stroke="#D2DAE1"/>')
    for label, y in (("左侧", top + (bottom - top) / 3), ("中部", (top + bottom) / 2), ("右侧", bottom - (bottom - top) / 3)):
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" font-size="10" fill="#51647C" text-anchor="end">{label}</text>'
        )
    classes = []
    for defect in record.get("defects") or ():
        position = defect.get("position") or {}
        t = float(position.get("t") or 0.0)
        lateral = float(position.get("lateral") or 0.5)
        cls = str(defect.get("cls"))
        if cls not in classes:
            classes.append(cls)
        color = PALETTE[classes.index(cls) % len(PALETTE)]
        x = left + span * t
        y = top + (bottom - top) * lateral
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="rgb{color}" fill-opacity="0.85">'
            f'<title>{escape(cls)} 置信度 {float(defect.get("conf") or 0):.2f}，'
            f'第 {position.get("section")} 段，{position.get("side_text")}</title></circle>'
        )
    legend_x = left
    for i, cls in enumerate(classes):
        color = PALETTE[i % len(PALETTE)]
        parts.append(f'<rect x="{legend_x}" y="{height - 20}" width="10" height="10" fill="rgb{color}"/>')
        parts.append(
            f'<text x="{legend_x + 14}" y="{height - 11}" font-size="11" fill="#18222E">{escape(cls)}</text>'
        )
        legend_x += 92
    parts.append(
        f'<text x="{right}" y="{height - 11}" font-size="10" fill="#51647C" text-anchor="end">'
        f"区段 {count} 段 · {SIDE_TEXT['left']}/{SIDE_TEXT['middle']}/{SIDE_TEXT['right']}</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


STYLE = """body{font:15px/1.7 "Microsoft YaHei","PingFang SC",sans-serif;max-width:900px;margin:32px auto;padding:0 20px;color:#18222E}
h1{font-size:26px}h2{font-size:20px;margin-top:34px;border-left:5px solid #1D62DD;padding-left:10px}
table{border-collapse:collapse;width:100%;margin:10px 0}th,td{border-bottom:1px solid #D2DAE1;text-align:left;padding:6px 10px}th{background:#F0F4F7}
.k{display:inline-block;margin-right:26px}.k b{font-size:22px;display:block}small{color:#51647C}"""


def table(head: list[str], rows: list[list]) -> str:
    """一张表。"""

    def line(tag: str, cells: list) -> str:
        return "<tr>" + "".join(f"<{tag}>{escape(str(c))}</{tag}>" for c in cells) + "</tr>"

    return f"<table>{line('th', head)}{''.join(line('td', r) for r in rows)}</table>"


def report_html(
    *,
    title: str,
    quality: dict,
    sections_result: dict,
    heat_svg: str,
    pareto_svg: str,
    records: list[dict],
    sections: int,
    display_names: dict[str, str] | None = None,
    limit: int = 12,
) -> str:
    """把质量统计、区段统计、热力图、帕累托图和展开图拼成一份报告。"""
    names = display_names or {}
    cards = "".join(
        f'<span class="k"><b>{value}</b>{label}</span>'
        for label, value in (
            ("焊缝数", quality.get("welds", 0)),
            ("含缺陷焊缝", quality.get("defective", 0)),
            ("缺陷率", f"{float(quality.get('defect_rate') or 0):.1%}"),
            ("缺陷总数", quality.get("defects", 0)),
            ("缺陷面积率", f"{float((quality.get('areas') or {}).get('ratio') or 0):.3%}"),
        )
    )
    grade_rows = [
        [row["name"], row.get("text", ""), row["welds"], f"{float(row['share']):.1%}"]
        for row in quality.get("grades") or []
    ]
    class_rows = [
        [names.get(row["cls"], row["cls"]), row["count"], f"{float(row['share']):.1%}", f"{float(row['cumulative']):.1%}", row["area_mm2"]]
        for row in quality.get("pareto") or []
    ]
    section_rows = [
        [row["index"], row["count"], " · ".join(f"{names.get(k, k)} {v}" for k, v in row["classes"].items() if v) or "—", f"{float(row['density']):.2f}", f"{float(row['area_mm2']):.1f}"]
        for row in (sections_result.get("sections") or [])
    ]
    hot = sections_result.get("hot") or []
    hot_text = "、".join(f"第 {h['index']} 段" for h in hot) or "没有明显的高发区段"
    top_classes = "、".join(
        f"{row['name']}({row['count']})" for row in (quality.get("pareto") or [])[:3]
    ) or "无"
    unfold = "".join(
        unfold_svg(record, sections=sections) for record in records[:limit]
    )
    return f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>{escape(title)}</title><style>{STYLE}</style>
<h1>{escape(title)}</h1>
<p>{cards}</p>
<h2>结论</h2><ul>
<li>缺陷率 {float(quality.get("defect_rate") or 0):.1%}，不合格（C 级及以下）{sum(r["welds"] for r in quality.get("grades") or [] if r["name"] not in ("A", "B"))} 条。</li>
<li>高发区段：{escape(hot_text)}。沿焊缝方向共分 {sections} 段。</li>
<li>主要缺陷：{top_classes}。</li>
</ul>
<h2>缺陷等级分布</h2>{table(["等级", "说明", "焊缝数", "占比"], grade_rows)}
<h2>缺陷类型帕累托</h2>{pareto_svg}{table(["类别", "数量", "占比", "累计", "面积/毫米²"], class_rows)}
<h2>区段分布</h2>{table(["区段", "缺陷数", "分类", "密度（处/米）", "面积/毫米²"], section_rows)}
<h3>缺陷区段热力图</h3>{heat_svg}
<h2>展开分布图（前 {min(limit, len(records))} 条）</h2>{unfold or "<p>没有可展示的焊缝。</p>"}
<p><small>数字由程序算，来源见运行目录里的 analysis.json 与 sections.json。</small></p>
</html>"""
