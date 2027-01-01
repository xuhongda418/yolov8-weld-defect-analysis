"""工作区、运行记录、名称与表格。

这些是平台的公共语言，别的功能都靠它们说话。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from odplatform.cli.table import format_bytes, format_table, width
from odplatform.common import naming, paths, runs
from odplatform.common.errors import ConfigError, NotFoundError, WorkspaceError
from odplatform.common.run import start_run


@pytest.fixture()
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """一个干净的临时工作区。"""
    monkeypatch.setenv("ODP_HOME", str(tmp_path))
    paths.ensure_workspace(tmp_path)
    return tmp_path


def test_ensure_workspace_creates_areas(workspace: Path) -> None:
    """初始化会把区域和三类配置目录都建好，重复执行不报错。"""
    assert (workspace / paths.MARKER).is_file()
    for name in paths.AREAS:
        assert (workspace / paths.AREAS[name]).is_dir()
    for folder in paths.CONFIG_FOLDERS:
        assert (workspace / "configs" / folder).is_dir()
    assert paths.ensure_workspace(workspace) == []


def test_protected_areas(workspace: Path) -> None:
    """原始数据、配置、预训练权重、应用数据都在受保护区域里。"""
    assert paths.is_protected(workspace / "data" / "raw" / "weld" / "a.jpg")
    assert paths.is_protected(workspace / "configs" / "datasets" / "weld.yaml")
    assert paths.is_protected(workspace / "models" / "pretrained" / "yolov8n.pt")
    assert not paths.is_protected(workspace / "runs" / "weld")
    assert not paths.is_protected(workspace / "data" / "processed" / "weld")


def test_workspace_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """找不到工作区时报错，提示里说怎么改。"""
    monkeypatch.setenv("ODP_HOME", str(tmp_path / "nope"))
    with pytest.raises(WorkspaceError) as error:
        paths.get_workspace()
    assert "ODP_HOME" in error.value.hint


def test_names_and_run_ids() -> None:
    """名字规则与运行编号。"""
    assert naming.validate_name("weld-batch01") == "weld-batch01"
    with pytest.raises(ConfigError):
        naming.validate_name("Weld Batch")
    first = naming.run_id()
    second = naming.run_id()
    assert first != second
    assert naming.is_run_id(first)
    assert naming.parse_ref("weld/train/" + first) == ("weld", "train", first)
    with pytest.raises(Exception):
        naming.parse_ref("weld/" + first)


def test_run_records_are_written(workspace: Path) -> None:
    """一次运行无论成功还是失败，run.json 都会补全结局。"""
    with start_run("data", dataset="weld") as run:
        run.note(images=3)
    record = runs.find_run(run.ref)
    assert record["status"] == "succeeded"
    assert record["summary"]["images"] == 3
    assert record["finished_at"]

    with pytest.raises(RuntimeError):
        with start_run("data", dataset="weld") as failed:
            raise RuntimeError("故意失败")
    assert runs.find_run(failed.ref)["status"] == "failed"

    latest = runs.latest_run("weld", "data")
    assert latest["ref"] == run.ref
    rows = runs.list_runs(dataset="weld", stage="data")
    assert {row["status"] for row in rows} == {"succeeded", "failed"}
    assert any(row["ref"] == failed.ref and row["status"] == "failed" for row in rows)


def test_run_not_found(workspace: Path) -> None:
    """找不到运行时的提示是一条可照做的建议。"""
    with pytest.raises(NotFoundError) as error:
        runs.find_run("20200101-000000-0000")
    assert "odp runs list" in error.value.hint


def test_table_aligns_chinese() -> None:
    """中文按两格宽算，第二列在每一行都从同一列开始。"""
    assert width("气孔") == 4
    lines = format_table(["类别", "数量"], [["气孔", 3], ["crack", 12]])
    for line, cell in zip(lines, ["数量", "3", "12"], strict=True):
        assert line.endswith(cell)
        assert width(line[: -len(cell)]) == 7
    assert format_bytes(1536) == "1.5 KB"
