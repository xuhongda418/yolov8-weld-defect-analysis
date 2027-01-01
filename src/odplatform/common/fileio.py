"""安全地读写文件。

所有落盘都走这里：先写临时文件再改名，写一半断电也不会留下半个文件。
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import yaml


def ensure_dir(path: Path) -> Path:
    """建目录（含父目录），已存在时什么都不做。"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def atomic_write_text(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    """原子写文本：同目录临时文件写完再改名。"""
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """原子写二进制。"""
    ensure_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def write_json(path: Path, data: Any, *, indent: int = 2) -> Path:
    """写 JSON，中文不转义。"""
    return atomic_write_text(
        path, json.dumps(data, ensure_ascii=False, indent=indent, default=_plain) + "\n"
    )


def read_json(path: Path) -> Any:
    """读 JSON。"""
    return json.loads(path.read_text(encoding="utf-8"))


def write_yaml(path: Path, data: Any) -> Path:
    """写 YAML，保持字段顺序，中文不转义。"""
    return atomic_write_text(
        path,
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False),
    )


def read_yaml(path: Path) -> Any:
    """读 YAML。文件为空时返回空字典。"""
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def read_jsonl(path: Path) -> Iterator[dict]:
    """一行一个 JSON，空行跳过。"""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, rows: Iterable[dict]) -> Path:
    """整体写一份 JSONL（先写临时文件）。"""
    return atomic_write_text(
        path, "".join(json.dumps(r, ensure_ascii=False, default=_plain) + "\n" for r in rows)
    )


def append_jsonl(path: Path, row: dict) -> Path:
    """往 JSONL 末尾追加一行，边算边写，进程被杀也不丢已写的部分。"""
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, default=_plain) + "\n")
    return path


def append_csv_row(path: Path, row: dict[str, Any], *, newline: bool = False) -> Path:
    """往 CSV 追加一行；文件不存在时先写表头。"""
    ensure_dir(path.parent)
    fresh = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if fresh:
            writer.writeheader()
        writer.writerow(row)
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    """读 CSV 成字典列表。"""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def copy_atomic(src: Path, dst: Path) -> Path:
    """复制文件，写完再改名。"""
    ensure_dir(dst.parent)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=dst.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return dst


def move(src: Path, dst: Path) -> Path:
    """移动文件或目录（同一磁盘上是改名，跨磁盘自动复制后删除）。"""
    ensure_dir(dst.parent)
    shutil.move(str(src), str(dst))
    return dst


def _plain(value: Any) -> Any:
    """JSON 序列化的兜底：Path、集合、带 to_dict 的对象。"""
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return str(value)
