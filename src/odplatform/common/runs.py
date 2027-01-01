"""查询运行记录：列出、看详情、找最近一次、追溯来源。

只读，不改文件。所有查询都从这里走，``odp runs`` 和两个应用看到的是同一份事实。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from odplatform.common import fileio, paths
from odplatform.common.errors import NotFoundError
from odplatform.common.naming import STAGES, parse_ref

RUN_FILE = "run.json"


def _records() -> list[dict]:
    """扫描全部 run.json。越新的排在前面。"""
    root = paths.runs_dir()
    if not root.is_dir():
        return []
    rows = []
    for path in root.glob("*/*/*/run.json"):
        try:
            row = fileio.read_json(path)
        except (OSError, ValueError):
            continue
        row["_dir"] = path.parent.as_posix()
        rows.append(row)
    rows.sort(key=lambda r: (r.get("started_at") or "", r.get("run") or ""), reverse=True)
    return rows


def list_runs(
    *,
    dataset: str | None = None,
    stage: str | None = None,
    status: str | None = None,
) -> list[dict]:
    """列出运行记录，新的在前。"""
    rows = _records()
    if dataset:
        rows = [r for r in rows if r.get("dataset") == dataset]
    if stage:
        rows = [r for r in rows if r.get("stage") == stage]
    if status:
        rows = [r for r in rows if r.get("status") == status]
    return rows


def find_run(ref: str) -> dict:
    """按引用找一次运行。

    引用可以写成 ``weld/train/20261224-111423-08cd``，也可以只写编号或编号的前几位。

    Raises:
        NotFoundError: 找不到，或者前几位对上了好几次。
    """
    text = ref.strip().strip("/")
    if "/" in text:
        dataset, stage, run = parse_ref(text)
        candidates = [
            r
            for r in _records()
            if r.get("dataset") == dataset and r.get("stage") == stage and r["run"].startswith(run)
        ]
    else:
        candidates = [r for r in _records() if r["run"].startswith(text)]
        if len(candidates) > 1:
            stages = {r["stage"] for r in candidates}
            if len(stages) > 1:
                candidates = [r for r in candidates if r.get("stage") in STAGES][:1]
    if not candidates:
        raise NotFoundError(
            f"找不到运行“{ref}”",
            hint="编号写错了。用 odp runs list 查，前几位对上了好几次时多写几位",
        )
    if len(candidates) > 1:
        raise NotFoundError(
            f"编号“{ref}”对上了 {len(candidates)} 次",
            hint="多写几位，或者写成 数据集/阶段/编号",
        )
    return candidates[0]


def latest_run(dataset: str, stage: str, *, status: str = "succeeded") -> dict:
    """某个阶段最近一次成功的运行。

    Raises:
        NotFoundError: 一次都没有。
    """
    for row in list_runs(dataset=dataset, stage=stage, status=status):
        return row
    raise NotFoundError(
        f"数据集 {dataset} 还没有成功的 {stage} 运行",
        hint=f"先执行 odp {stage} 相关的指令",
    )


def runs_of(dataset: str, stage: str | None = None) -> list[dict]:
    """一个数据集（可选某个阶段）的全部运行，新的在前。"""
    return list_runs(dataset=dataset, stage=stage)


def load_artifact(run: dict, name: str) -> Any:
    """读一次运行留下的产物文件（JSON）。"""
    path = Path(run["_dir"]) / name
    if not path.is_file():
        raise NotFoundError(
            f"{run.get('ref')} 里没有 {name}",
            hint="这次运行可能没走到这一步，或者被清理了",
        )
    return fileio.read_json(path)


def lineage(run: dict) -> dict:
    """从一次运行往上追：模型、数据版本、原始指纹、配方。

    只用 run.json 里记下的引用，不去读别的东西，所以速度快，也不会被后来的改动影响。
    """
    tree: dict[str, Any] = {
        "ref": run.get("ref"),
        "stage": run.get("stage"),
        "status": run.get("status"),
        "started_at": run.get("started_at"),
        "children": [],
    }
    inputs = run.get("inputs") or {}
    for key, value in inputs.items():
        if key in ("model", "data_run") and isinstance(value, str) and "/" in value:
            try:
                child = find_run(value)
            except NotFoundError:
                tree["children"].append({"ref": value, "missing": True})
                continue
            tree["children"].append(lineage(child))
        else:
            tree["children"].append({"input": key, "value": value})
    return tree


def render_lineage(tree: dict, *, prefix: str = "") -> list[str]:
    """把追溯树画成几行文字。"""
    head = f"{tree.get('ref')}   {tree.get('stage')}   {tree.get('status')}   {tree.get('started_at')}"
    lines = [prefix + head]
    children = tree.get("children") or []
    for i, child in enumerate(children):
        last = i == len(children) - 1
        branch = "└── " if last else "├── "
        if "ref" in child:
            lines.extend(render_lineage(child, prefix=prefix + branch))
        else:
            lines.append(f"{prefix}{branch}{child.get('input')}: {child.get('value')}")
    return lines
