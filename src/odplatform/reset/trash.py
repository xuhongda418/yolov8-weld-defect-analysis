"""回收区：移进去、放回来、永久删除。

整个平台只有 ``empty`` 会真正删除内容，其余都是移动。先写清单再动手，
出错或按 Ctrl+C 就按清单全部放回原处。
"""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta
from pathlib import Path

from odplatform.common import fileio, paths
from odplatform.common.errors import NotFoundError, OdpError
from odplatform.common.naming import now, run_id, stamp
from odplatform.reset import plan as planner

MANIFEST = "manifest.json"


def batches() -> list[dict]:
    """回收区里有哪些批次，新的在前。"""
    root = paths.area_dir("trash")
    if not root.is_dir():
        return []
    rows = []
    for path in root.iterdir():
        manifest = path / MANIFEST
        if path.is_dir() and manifest.is_file():
            try:
                rows.append(fileio.read_json(manifest))
            except (OSError, ValueError):
                continue
    rows.sort(key=lambda r: r.get("id", ""), reverse=True)
    return rows


def find(batch_id: str) -> dict:
    """按编号找一批，编号可以只写前几位。"""
    matches = [row for row in batches() if str(row.get("id", "")).startswith(batch_id)]
    if not matches:
        raise NotFoundError(
            f"回收区里没有批次 {batch_id}",
            hint="用 odp trash list 查现有批次",
        )
    if len(matches) > 1:
        raise NotFoundError(f"编号 {batch_id} 对上了 {len(matches)} 批", hint="多写几位")
    return matches[0]


def move(plan: planner.Plan) -> dict:
    """把计划里的东西移进回收区。

    Returns:
        这一批的清单：编号、时间、范围、每一项去了哪里。

    Raises:
        OdpError: 搬到一半出错，已经搬的会按清单放回原处。
    """
    batch_id = run_id()
    root = paths.area_dir("trash") / batch_id
    root.mkdir(parents=True, exist_ok=True)
    record = {
        "id": batch_id,
        "created_at": stamp(),
        "range": plan.label,
        "files": plan.files,
        "size": plan.size,
        "items": [],
        "status": "moving",
    }
    fileio.write_json(root / MANIFEST, record)
    moved: list[dict] = []
    try:
        for index, item in enumerate(plan.items):
            target = root / f"{index:02d}-{item.area}" / item.path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(item.path), str(target))
            moved.append({"area": item.area, "from": paths.display(item.path), "to": str(target)})
    except BaseException as exc:
        for entry in reversed(moved):
            source = Path(entry["to"])
            destination = paths.get_workspace() / entry["from"]
            try:
                shutil.move(str(source), str(destination))
            except OSError:
                continue
        record["status"] = "rolled_back"
        fileio.write_json(root / MANIFEST, record)
        raise OdpError(
            f"清理到一半出错，已经按清单全部放回原处：{type(exc).__name__}",
            hint="工作区应该和清理前一样；如果还有残留，手工把它们移回去",
        ) from None
    record["items"] = moved
    record["status"] = "moved"
    fileio.write_json(root / MANIFEST, record)
    return record


def restore(batch_id: str) -> dict:
    """把一批放回原处。目标已存在时不覆盖。"""
    record = find(batch_id)
    restored, skipped = [], []
    for entry in record.get("items") or ():
        source = Path(entry["to"])
        destination = paths.get_workspace() / entry["from"]
        if destination.exists():
            skipped.append(entry["from"])
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.exists():
            shutil.move(str(source), str(destination))
            restored.append(entry["from"])
    record["status"] = "restored" if not skipped else "partly_restored"
    record["restored_at"] = stamp()
    fileio.write_json(paths.area_dir("trash") / record["id"] / MANIFEST, record)
    return {"id": record["id"], "restored": restored, "skipped": skipped}


def empty(*, older_than_days: int = 30, yes: bool = False) -> dict:
    """永久删除较早的批次。不加 yes 只演练。"""
    limit = now() - timedelta(days=max(0, older_than_days))
    chosen = []
    for record in batches():
        if record.get("status") not in ("moved", "restored", "partly_restored"):
            continue
        try:
            created = datetime.fromisoformat(str(record.get("created_at")))
        except ValueError:
            continue
        if created <= limit:
            chosen.append(record)
    total = sum(int(record.get("size") or 0) for record in chosen)
    if not yes:
        return {"dry_run": True, "batches": chosen, "size": total}
    for record in chosen:
        shutil.rmtree(paths.area_dir("trash") / record["id"], ignore_errors=True)
    return {"dry_run": False, "batches": chosen, "size": total, "deleted": len(chosen)}
