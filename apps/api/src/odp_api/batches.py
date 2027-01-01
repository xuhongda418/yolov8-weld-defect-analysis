"""批量检测：一批图或者一个 zip，后台一个线程按顺序处理。

为什么一次只处理一张：检测是 CPU 密集的，同时跑几张只会互相抢核，页面上看到的进度还更慢；
排队处理的好处是每张图的耗时是可预测的，进度条就能一路往前走。
上传的文件先落进收件箱 ``var/api/inbox/<批次号>/``，处理完就删掉。
"""

from __future__ import annotations

import queue
import shutil
import sqlite3
import threading
import zipfile
from pathlib import Path
from typing import IO, Any

from odplatform.common import fileio, logs, paths
from odplatform.common.errors import NotFoundError, OdpError, UsageError
from odplatform.common.naming import run_id, safe_filename, stamp
from odplatform.data.core.image import FORMATS

from . import db, records, storage
from .config import MEGABYTE, Settings

#: 收件箱根目录名。
INBOX = "inbox"

#: 收件箱里的清单文件，记着第几张是哪个文件。
MANIFEST = "items.json"

#: 一次读多少字节。
CHUNK = 1024 * 1024

_QUEUE: queue.Queue[str] = queue.Queue()
_LOCK = threading.Lock()
_STARTED = False
_SETTINGS: Settings | None = None


def inbox_dir(batch_id: str) -> Path:
    """这一批的收件箱目录。"""
    return paths.var_dir("api", INBOX, batch_id)


def submit(
    settings: Settings,
    *,
    files: list[tuple[str, IO[bytes]]],
    archive: tuple[str, IO[bytes]] | None = None,
    batch: str = "",
    station: str = "",
) -> dict[str, Any]:
    """把一批文件收下来，排队等着处理。

    Args:
        settings: 启动设置，用来核对张数与体积上限。
        files: 一批图片，（文件名，可读的二进制流）。
        archive: 一个 zip，（文件名，可读的二进制流）；和 files 可以一起用。
        batch: 批次号，写进每条记录。
        station: 工位，写进每条记录。

    Returns:
        ``{"batch_id", "total"}``。

    Raises:
        UsageError: 一个可检测的文件都没有，或者超过张数/体积上限。
    """
    global _SETTINGS
    if not files and archive is None:
        raise UsageError(
            "这批里什么都没有",
            hint="表单字段用 files 传图片（可以一次多个），或者用 zip 传一个压缩包",
        )
    batch_id = run_id()
    folder = inbox_dir(batch_id)
    try:
        names = _stage(files, folder, settings)
        if archive is not None:
            names.extend(_unpack(archive, folder, settings, start=len(names)))
        if not names:
            raise UsageError(
                "这批里没有能检测的图片",
                hint=f"只收这些扩展名：{'、'.join(FORMATS)}",
            )
        fileio.write_json(folder / MANIFEST, {"files": names})
        with db.session() as conn:
            conn.execute(
                "INSERT INTO batches (id, created_at, batch, station, total, done, failed, status) "
                "VALUES (?, ?, ?, ?, ?, 0, 0, 'queued')",
                (batch_id, stamp(), batch, station, len(names)),
            )
            conn.executemany(
                "INSERT INTO batch_items (batch_id, idx, record_id, error) VALUES (?, ?, '', '')",
                [(batch_id, index) for index in range(1, len(names) + 1)],
            )
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    _SETTINGS = settings
    _ensure_worker()
    _QUEUE.put(batch_id)
    logs.info("批次 %s 入队：%d 张", batch_id, len(names))
    return {"batch_id": batch_id, "total": len(names)}


def get(conn: sqlite3.Connection, batch_id: str) -> dict[str, Any]:
    """批次进度。

    Raises:
        NotFoundError: 没有这个批次。
    """
    row = conn.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
    if row is None:
        raise NotFoundError(
            f"没有编号为 {batch_id} 的批次",
            hint="POST /api/v1/batches 提交一批，返回里就有 batch_id；进度按它查",
        )
    items = conn.execute(
        "SELECT idx, record_id, error FROM batch_items WHERE batch_id = ? ORDER BY idx",
        (batch_id,),
    ).fetchall()
    return {
        "id": str(row["id"]),
        "status": str(row["status"]),
        "total": int(row["total"]),
        "done": int(row["done"]),
        "failed": int(row["failed"]),
        "items": [
            {
                "idx": int(item["idx"]),
                "record_id": str(item["record_id"] or ""),
                "error": str(item["error"] or ""),
            }
            for item in items
        ],
    }


def _stage(files: list[tuple[str, IO[bytes]]], folder: Path, settings: Settings) -> list[str]:
    """把上传的文件写进收件箱，边写边核对上限。返回清单里的文件名列表。"""
    names: list[str] = []
    total = 0
    for name, stream in files:
        storage.suffix_of(name)  # 不是图片就在这里挡住
        _check_count(len(names) + 1, settings)
        target = folder / f"{len(names) + 1:04d}_{safe_filename(name, fallback='upload')}"
        size = _copy(stream, target, limit=settings.max_file_mb * MEGABYTE, name=name)
        total = _check_total(total + size, settings)
        names.append(target.name)
    return names


def _unpack(
    archive: tuple[str, IO[bytes]],
    folder: Path,
    settings: Settings,
    *,
    start: int = 0,
) -> list[str]:
    """解开 zip，把图按顺序写进收件箱。"""
    name, stream = archive
    try:
        with zipfile.ZipFile(stream) as bundle:
            members = [
                info
                for info in bundle.infolist()
                if not info.is_dir()
                and Path(info.filename).suffix.lower() in FORMATS
                and not info.filename.startswith("__MACOSX")
                and ".." not in Path(info.filename).parts
            ]
            _check_count(start + len(members), settings)
            planned = sum(info.file_size for info in members)
            if planned > settings.max_batch_mb * MEGABYTE:
                raise UsageError(
                    f"压缩包解开有 {planned / MEGABYTE:.0f} MB，超过一批上限 {settings.max_batch_mb} MB",
                    hint="拆成几批传，或者启动时用 --max-batch-mb 放宽",
                )
            names: list[str] = []
            for info in members:
                target = folder / f"{start + len(names) + 1:04d}_{safe_filename(Path(info.filename).name)}"
                with bundle.open(info) as source:
                    _copy(source, target, limit=settings.max_file_mb * MEGABYTE, name=info.filename)
                names.append(target.name)
            return names
    except zipfile.BadZipFile:
        raise UsageError(
            f"{name} 不是能打开的压缩包",
            hint="确认是 .zip，或者直接把图片用 files 传上来",
        ) from None


def _copy(stream: IO[bytes], target: Path, *, limit: int, name: str) -> int:
    """分块写盘。超过单张上限就报错，由调用方把整个收件箱删掉。"""
    fileio.ensure_dir(target.parent)
    size = 0
    with target.open("wb") as handle:
        while True:
            chunk = stream.read(CHUNK)
            if not chunk:
                break
            size += len(chunk)
            if size > limit:
                raise UsageError(
                    f"{name} 超过单张上限 {limit / MEGABYTE:.0f} MB",
                    hint="压小一点再传，或者启动时用 --max-file-mb 放宽",
                )
            handle.write(chunk)
    return size


def _check_count(count: int, settings: Settings) -> None:
    """一批最多几张图。"""
    if count > settings.max_files:
        raise UsageError(
            f"这批有 {count} 个文件，超过一批上限 {settings.max_files} 个",
            hint="拆成几批传，或者启动时用 --max-files 放宽",
        )


def _check_total(total: int, settings: Settings) -> int:
    """一批最多多少 MB。"""
    if total > settings.max_batch_mb * MEGABYTE:
        raise UsageError(
            f"这批已经 {total / MEGABYTE:.0f} MB，超过一批上限 {settings.max_batch_mb} MB",
            hint="拆成几批传，或者启动时用 --max-batch-mb 放宽",
        )
    return total


def _ensure_worker() -> None:
    """第一次提交时把后台线程拉起来，之后一直用这一个。"""
    global _STARTED
    with _LOCK:
        if _STARTED:
            return
        _STARTED = True
        threading.Thread(target=_worker, name="odp-api-batch", daemon=True).start()


def _worker() -> None:
    """后台线程：一次取一个批次，处理完再取下一个。"""
    while True:
        batch_id = _QUEUE.get()
        try:
            _run(batch_id)
        except Exception as exc:  # noqa: BLE001 - 整批失败也要把状态写回去，别卡在“运行中”
            logs.error("批次 %s 出错：%s", batch_id, exc)
            _finish(batch_id, "failed")
        finally:
            _QUEUE.task_done()


def _run(batch_id: str) -> None:
    """处理一个批次。一张图出错只记在它自己那一行，不影响后面的图。"""
    settings = _SETTINGS
    if settings is None:  # 只可能在进程刚起来时发生，正常走不到
        _finish(batch_id, "failed")
        return
    folder = inbox_dir(batch_id)
    manifest_file = folder / MANIFEST
    manifest = fileio.read_json(manifest_file) if manifest_file.is_file() else {}
    names = [str(name) for name in (manifest.get("files") or [])]
    done = failed = 0
    with db.session() as conn:
        meta = conn.execute(
            "SELECT batch, station FROM batches WHERE id = ?", (batch_id,)
        ).fetchone()
        batch = str(meta["batch"] or "") if meta else ""
        station = str(meta["station"] or "") if meta else ""
        conn.execute("UPDATE batches SET status = 'running' WHERE id = ?", (batch_id,))
        conn.commit()
        rows = conn.execute(
            "SELECT idx FROM batch_items WHERE batch_id = ? ORDER BY idx", (batch_id,)
        ).fetchall()
        for row in rows:
            index = int(row["idx"])
            name = names[index - 1] if 0 <= index - 1 < len(names) else ""
            path = folder / name if name else folder
            try:
                if not name or not path.is_file():
                    raise UsageError(
                        f"第 {index} 张的文件不见了",
                        hint="收件箱被清理过，这一批重新提交一次",
                    )
                detail = records.add(
                    conn,
                    settings,
                    data=path.read_bytes(),
                    filename=name,
                    batch=batch,
                    station=station,
                )
                conn.execute(
                    "UPDATE batch_items SET record_id = ?, error = '' WHERE batch_id = ? AND idx = ?",
                    (detail["id"], batch_id, index),
                )
                done += 1
            except OdpError as exc:
                _note_error(conn, batch_id, index, exc.message, exc.hint)
                failed += 1
            except Exception as exc:  # noqa: BLE001 - 一张图出意外不该拖垮整批
                _note_error(conn, batch_id, index, f"{type(exc).__name__}: {exc}", "看服务日志")
                failed += 1
            conn.execute(
                "UPDATE batches SET done = ?, failed = ? WHERE id = ?", (done, failed, batch_id)
            )
            conn.commit()
        conn.execute(
            "UPDATE batches SET status = 'done', done = ?, failed = ? WHERE id = ?",
            (done, failed, batch_id),
        )
        conn.commit()
    shutil.rmtree(folder, ignore_errors=True)
    logs.info("批次 %s 处理完：成功 %d，失败 %d", batch_id, done, failed)


def _note_error(conn: sqlite3.Connection, batch_id: str, index: int, message: str, hint: str) -> None:
    """把这一张的失败原因写进它自己那一行。"""
    text = f"{message}（{hint}）" if hint else message
    conn.execute(
        "UPDATE batch_items SET error = ? WHERE batch_id = ? AND idx = ?",
        (text, batch_id, index),
    )
    logs.warning("批次 %s 第 %d 张失败：%s", batch_id, index, message)


def _finish(batch_id: str, status: str) -> None:
    """整批结束（成功或失败）时把状态写回去。"""
    with db.session() as conn:
        conn.execute("UPDATE batches SET status = ? WHERE id = ?", (status, batch_id))
