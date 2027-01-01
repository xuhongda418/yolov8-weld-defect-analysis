"""数据分析与质检报告：一个版本长什么样、查出了什么、怎么处理的。

用法：``odp data report weld``。报告是一次普通的运行，写在运行目录里，浏览器打开即可，也能打印成 PDF。
数字全部来自样本清单、划分和生成版本时留下的 report.json，不重新读图。
"""

from __future__ import annotations

import html
from collections import Counter
from math import sqrt
from pathlib import Path

from odplatform.common import fileio, paths
from odplatform.common.errors import NotFoundError
from odplatform.common.run import start_run
from odplatform.data.core import version as versions
from odplatform.data.validate.report import ACTION_TEXT, SEVERITY_TEXT

PARTS = {
    "train": ("训练集", "#1D62DD"),
    "val": ("验证集", "#0B8055"),
    "test": ("测试集", "#BF5204"),
}
SIZES = (("小于 32×32", 0, 32), ("32～96", 32, 96), ("大于 96×96", 96, 1e9))
GRID = 16
GREY = "#51647C"

STYLE = """body{font:15px/1.7 "Microsoft YaHei","PingFang SC",sans-serif;max-width:900px;margin:32px auto;padding:0 20px;color:#18222E}
h1{font-size:28px}h2{font-size:21px;margin-top:36px;border-left:5px solid #1D62DD;padding-left:10px}h3{font-size:16px;margin:22px 0 6px}
table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #D2DAE1;text-align:left;padding:6px 10px}th{background:#F0F4F7}
.g{display:grid;grid-template-columns:3fr 2fr;gap:28px}svg{width:100%}svg text{font-size:14px}li{margin:6px 0}i{display:inline-block;width:12px;height:12px;margin:0 5px 0 14px}"""


def analyze(found: versions.DatasetVersion) -> dict:
    """把样本清单和划分统计成报告要用的数字。"""
    samples = found.samples()
    where = found.split().assignment
    classes = found.classes
    objects = [(sample, obj) for sample in samples for obj in sample.objects]
    heat = [[0] * GRID for _ in range(GRID)]
    for sample, obj in objects:
        if not sample.width or not sample.height:
            continue
        x = min(GRID - 1, max(0, int((obj.box.x1 + obj.box.x2) / 2 / sample.width * GRID)))
        y = min(GRID - 1, max(0, int((obj.box.y1 + obj.box.y2) / 2 / sample.height * GRID)))
        heat[y][x] += 1
    side = [sqrt(max(0.0, obj.box.width * obj.box.height)) for _, obj in objects]
    return {
        "images": {part: sum(where.get(s.id) == part for s in samples) for part in PARTS},
        "classes": {
            cls: {part: sum(o.cls == cls and where.get(s.id) == part for s, o in objects) for part in PARTS}
            for cls in classes
        },
        "empty": sum(1 for s in samples if not s.objects),
        "per_image": dict(sorted(Counter(min(len(s.objects), 10) for s in samples).items())),
        "sizes": {name: sum(1 for value in side if low <= value < high) for name, low, high in SIZES},
        "shapes": dict(Counter(f"{s.width}×{s.height}" for s in samples).most_common(5)),
        "heat": heat,
    }


def findings(data: dict) -> list[str]:
    """由规则得出的结论：每条都写明数字和建议。"""
    total = {cls: sum(parts.values()) for cls, parts in data["classes"].items()}
    if not total:
        return ["没有目标，先确认标注读进来了。"]
    out: list[str] = []
    most, least = max(total, key=total.get), min(total, key=total.get)
    if total[most] >= total[least] * 5:
        out.append(
            f"类别不均衡：{most} 有 {total[most]} 个，{least} 只有 {total[least]} 个，"
            f"相差 {total[most] / max(1, total[least]):.0f} 倍。补充 {least} 的样本，评估时看每一类的 AP。"
        )
    for cls, parts in data["classes"].items():
        for part in ("val", "test"):
            if parts[part] < 10:
                out.append(f"{PARTS[part][0]}里 {cls} 只有 {parts[part]} 个，这一类的指标波动会很大。")
    objects = sum(total.values())
    small = data["sizes"][SIZES[0][0]]
    if objects and small > objects * 0.4:
        out.append(
            f"小目标占 {small / objects:.0%}：考虑加大输入尺寸，或者切图推理，并单独报告小目标的 AP。"
        )
    images = sum(data["images"].values())
    if images and data["empty"] > images * 0.5:
        out.append(f"没有目标的图占 {data['empty'] / images:.0%}：训练会变慢，考虑限制背景图。")
    return out or ["没有发现明显的问题。"]


def bars(rows: list[tuple[str, list[tuple[float, str]]]]) -> str:
    """横向条形图：每行由几段组成。"""
    top = max((sum(v for v, _ in seg) for _, seg in rows), default=1) or 1
    out = []
    for index, (name, seg) in enumerate(rows):
        x, y = 150, index * 34
        out.append(f'<text x="0" y="{y + 20}">{html.escape(str(name))}</text>')
        for value, color in seg:
            width = value / top * 430
            out.append(f'<rect x="{x:.1f}" y="{y + 4}" width="{width:.1f}" height="22" fill="{color}"/>')
            x += width
        out.append(f'<text x="{x + 8:.1f}" y="{y + 20}">{sum(v for v, _ in seg):g}</text>')
    return f'<svg viewBox="0 0 660 {len(rows) * 34 + 4}">{"".join(out)}</svg>'


def heatmap(grid: list[list[int]]) -> str:
    """目标中心在画面里的分布。"""
    top = max(max(row) for row in grid) or 1
    cells = "".join(
        f'<rect x="{x * 20}" y="{y * 14}" width="20" height="14" fill="#C63A5E" fill-opacity="{n / top:.2f}"/>'
        for y, row in enumerate(grid)
        for x, n in enumerate(row)
    )
    return f'<svg viewBox="0 0 320 224"><rect width="320" height="224" fill="#EEF2F5"/>{cells}</svg>'


def table(head: list[str], rows: list[list]) -> str:
    """一张表。"""

    def line(tag: str, cells: list) -> str:
        return "<tr>" + "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in cells) + "</tr>"

    return f"<table>{line('th', head)}{''.join(line('td', r) for r in rows)}</table>"


def quality(found: versions.DatasetVersion) -> str:
    """质检那一半：来自生成这个版本时留下的 report.json。"""
    info = found.info.get("quality") or {}
    path = paths.get_workspace() / str(info.get("report") or "")
    if not info.get("report") or not path.is_file():
        return "<p>生成这个版本时的质检报告已经不在了。</p>"
    report = fileio.read_json(path)
    issues = report.get("issues") or []
    if not issues:
        return "<p>检查全部通过，没有发现问题。</p>"
    count = Counter((i["severity"], i["check"], i.get("action", "")) for i in issues)
    rows = [[SEVERITY_TEXT[s], c, n, ACTION_TEXT[a]] for (s, c, a), n in sorted(count.items())]
    detail = [[SEVERITY_TEXT[i["severity"]], i.get("sample", "—"), i["message"]] for i in issues[:30]]
    text = f"<p>一共 {len(issues)} 个问题，自动处理了 {info.get('cleaned', 0)} 处，丢弃了 {info.get('dropped_samples', 0)} 张图。</p>"
    return text + table(["级别", "检查项", "数量", "处理办法"], rows) + "<h3>明细（最多 30 条）</h3>" + table(["级别", "图片", "说明"], detail)


def render(found: versions.DatasetVersion, data: dict) -> str:
    """拼成一份能单独打开的网页。"""
    key = "".join(f'<i style="background:{c}"></i>{t}' for t, c in PARTS.values())
    by_class = [(cls, [(n, PARTS[part][1]) for part, n in parts.items()]) for cls, parts in data["classes"].items()]
    return f"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><title>{found.dataset} 数据报告</title><style>{STYLE}</style>
<h1>{found.dataset} 数据分析与质检报告</h1><p>版本 {found.label}，生成于 {found.created_at[:19].replace("T", " ")}</p>
<h2>结论</h2><ul>{"".join(f"<li>{html.escape(f)}</li>" for f in findings(data))}</ul>
<h2>数据分析</h2>{table(["", *(t for t, _ in PARTS.values()), "合计"], [["图片", *data["images"].values(), sum(data["images"].values())]])}
<h3>每一类有多少目标{key}</h3>{bars(by_class)}
<div class="g"><div><h3>目标有多大（像素）</h3>{bars([(k, [(n, GREY)]) for k, n in data["sizes"].items()])}
<h3>一张图里有几个目标</h3>{bars([(f"{k} 个" if k < 10 else "10 个以上", [(n, GREY)]) for k, n in data["per_image"].items()])}</div>
<div><h3>目标出现在画面哪里</h3>{heatmap(data["heat"])}<h3>图片尺寸</h3>{table(["尺寸", "张数"], [[k, n] for k, n in data["shapes"].items()])}</div></div>
<h2>数据质检</h2>{quality(found)}</html>"""


def build(dataset: str, version: str | None = None) -> str:
    """生成报告，返回相对工作区的路径。"""
    found = versions.find_version(dataset, version)
    with start_run("report", dataset=dataset) as run:
        run.add_input("dataset", found.label)
        data = analyze(found)
        fileio.write_json(run.path("report.json"), data)
        fileio.atomic_write_text(run.path("report.html"), render(found, data))
        run.note(findings=findings(data))
        return paths.display(run.path("report.html"))


def latest(dataset: str) -> Path:
    """最近一份报告的位置。

    Raises:
        NotFoundError: 还没生成过。
    """
    rows = sorted((paths.runs_dir() / dataset / "report").glob("*/report.html"))
    if not rows:
        raise NotFoundError(
            f"数据集 {dataset} 还没有数据报告",
            hint=f"执行 odp data report {dataset}",
        )
    return rows[-1]
