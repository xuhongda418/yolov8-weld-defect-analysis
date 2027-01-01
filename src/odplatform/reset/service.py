"""清理与回收的门面：三个动作 + 两处记录。

只做三件事：算计划、搬进回收区、记一行历史。真正的删除只在 empty 里发生。
"""

from __future__ import annotations

from odplatform.reset import history, plan as planner, trash


def plan(*, dataset: str | None = None, all: bool = False) -> planner.Plan:
    """算清理计划。"""
    return planner.build(dataset=dataset, all=all)


def run(*, dataset: str | None = None, all: bool = False, yes: bool = False) -> dict:
    """执行清理。不加 yes 只演练。"""
    prepared = plan(dataset=dataset, all=all)
    if prepared.empty:
        return {"dry_run": True, "plan": prepared, "items": 0}
    if not yes:
        return {"dry_run": True, "plan": prepared, "items": len(prepared.items)}
    record = trash.move(prepared)
    history.append(
        action="reset",
        scope=prepared.label,
        result=record["status"],
        batch=record["id"],
        files=record["files"],
        size=record["size"],
    )
    return {"dry_run": False, "plan": prepared, "record": record, "items": len(prepared.items)}


def list_trash() -> list[dict]:
    """回收区里的批次。"""
    return trash.batches()


def restore(batch_id: str) -> dict:
    """放回原处。"""
    result = trash.restore(batch_id)
    history.append(
        action="trash restore",
        scope=batch_id,
        result="restored" if not result["skipped"] else "partly_restored",
        items=len(result["restored"]),
        skipped=len(result["skipped"]),
    )
    return result


def empty(*, days: int = 30, yes: bool = False) -> dict:
    """永久删除较早的批次。"""
    result = trash.empty(older_than_days=days, yes=yes)
    if yes:
        history.append(
            action="trash empty",
            scope=f"{days} 天以前",
            result="deleted",
            batches=len(result["batches"]),
            size=result["size"],
        )
    return result
