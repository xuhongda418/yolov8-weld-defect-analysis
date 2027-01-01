"""数据集版本：写版本、找版本、核对版本。

一个版本目录里放着：来历（dataset.json）、样本清单、划分、以及给训练框架直接用的导出。
编号是算出来的，不是起的；这个目录生成之后不再改动。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from odplatform.common import fileio, paths
from odplatform.common.errors import NotFoundError
from odplatform.common.naming import stamp
from odplatform.data.core import fingerprints, manifest
from odplatform.data.core.errors import VersionError
from odplatform.data.core.model import PARTS, Sample, Split

INFO = "dataset.json"
EXPORT = "export"


@dataclass
class DatasetVersion:
    """一个数据集版本。

    Attributes:
        dataset: 数据集名。
        version: 12 位版本编号。
        dir: 版本目录。
        info: dataset.json 的内容。
    """

    dataset: str
    version: str
    dir: Path
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """写日志用的名字：weld@3c92046fb42e。"""
        return f"{self.dataset}@{self.version}"

    @property
    def created_at(self) -> str:
        """生成时间。"""
        return str(self.info.get("created_at") or "")

    @property
    def settings(self) -> dict[str, Any]:
        """生成它时用的处理设置。"""
        return dict(self.info.get("settings") or {})

    @property
    def classes(self) -> list[str]:
        """类别表（顺序就是编号）。"""
        return list(self.settings.get("classes") or [])

    @property
    def counts(self) -> dict[str, int]:
        """每一份多少张。"""
        return dict(self.info.get("counts") or {})

    def path(self, *parts: str) -> Path:
        """版本目录下的一段路径。"""
        return self.dir.joinpath(*parts)

    def samples(self) -> list[Sample]:
        """读样本清单。"""
        path = self.dir / manifest.MANIFEST
        if not path.is_file():
            raise VersionError(
                f"版本 {self.label} 缺少样本清单",
                hint="这个版本被删过文件，重新执行 odp data prepare",
            )
        return manifest.read_manifest(path)

    def split(self) -> Split:
        """读划分。"""
        return manifest.read_split(self.dir / manifest.SPLIT)

    def export_dir(self) -> Path:
        """训练框架读的导出目录。"""
        return self.dir / EXPORT / "yolo"

    def data_yaml(self) -> Path:
        """data.yaml 的位置。"""
        return self.export_dir() / "data.yaml"

    def per_class(self) -> dict[str, dict[str, int]]:
        """类别 × 份 的目标数。"""
        where = self.split().assignment
        result = {c: {p: 0 for p in PARTS} for c in self.classes}
        for sample in self.samples():
            part = where.get(sample.id, "train")
            for obj in sample.objects:
                result.setdefault(obj.cls, {p: 0 for p in PARTS})[part] += 1
        return result

    def to_dict(self) -> dict[str, Any]:
        """写进 dataset.json 的样子。"""
        return self.info


def dataset_dir(dataset: str) -> Path:
    """数据集版本所在的目录。"""
    return paths.processed_dir(dataset)


def create_version(
    dataset: str,
    *,
    version: str,
    info: dict[str, Any],
    samples: list[Sample],
    split: Split,
) -> DatasetVersion:
    """把一份处理结果写成版本目录。"""
    directory = dataset_dir(dataset) / version
    directory.mkdir(parents=True, exist_ok=True)
    manifest.write_manifest(directory / manifest.MANIFEST, samples)
    manifest.write_split(directory / manifest.SPLIT, split)
    payload = dict(info)
    payload.setdefault("dataset", dataset)
    payload["version"] = version
    payload.setdefault("created_at", stamp())
    fileio.write_json(directory / INFO, payload)
    return DatasetVersion(dataset, version, directory, payload)


def list_versions(dataset: str) -> list[DatasetVersion]:
    """列出全部版本，新的在前。"""
    root = dataset_dir(dataset)
    if not root.is_dir():
        return []
    rows: list[DatasetVersion] = []
    for path in root.iterdir():
        info_path = path / INFO
        if path.is_dir() and info_path.is_file():
            try:
                info = fileio.read_json(info_path)
            except (OSError, ValueError):
                continue
            rows.append(DatasetVersion(dataset, path.name, path, info))
    rows.sort(key=lambda v: (v.created_at, v.version), reverse=True)
    return rows


def find_version(dataset: str, version: str | None = None) -> DatasetVersion:
    """按编号找版本；编号可以只写前几位，不写就是最新的一个。

    Raises:
        NotFoundError: 一个版本都没有，或者编号对不上。
    """
    versions = list_versions(dataset)
    if not versions:
        raise NotFoundError(
            f"数据集 {dataset} 还没有版本",
            hint=f"先执行 odp data prepare {dataset}",
        )
    if not version or version in ("latest", "LATEST"):
        return versions[0]
    matches = [v for v in versions if v.version.startswith(version)]
    if not matches:
        raise NotFoundError(
            f"数据集 {dataset} 里没有版本 {version}",
            hint=f"现有版本：{'、'.join(v.version for v in versions[:5])}",
        )
    if len(matches) > 1:
        raise NotFoundError(
            f"编号 {version} 对上了 {len(matches)} 个版本",
            hint="多写几位就能分清",
        )
    return matches[0]


def latest_label(dataset: str) -> str:
    """最新版本的引用；没有版本时返回空字符串（用于提示，不抛错）。"""
    versions = list_versions(dataset)
    return versions[0].label if versions else ""


def verify(version: DatasetVersion, *, deep: bool = False) -> list[str]:
    """核对版本后来有没有被动过。返回问题清单，空列表表示没问题。"""
    problems: list[str] = []
    if not (version.dir / INFO).is_file():
        return [f"缺少 {INFO}"]
    samples = version.samples()
    split = version.split()
    ids = {s.id for s in samples}
    if ids != set(split.assignment):
        missing = len(ids - set(split.assignment))
        extra = len(set(split.assignment) - ids)
        problems.append(f"样本清单与划分对不上：清单多 {missing} 个，划分多 {extra} 个")
    if not version.data_yaml().is_file():
        problems.append("缺少 export/yolo/data.yaml")
    else:
        data = fileio.read_yaml(version.data_yaml())
        if list(data.get("names") or []) != version.classes:
            problems.append("data.yaml 里的类别与版本记录不一致")
    expected = (version.info.get("fingerprints") or {}).get("export")
    if deep and expected:
        actual = fingerprints.short(fingerprint_of_export(version), 64)
        if actual != str(expected).replace("fp1:sha256:", ""):
            problems.append("export/ 里的文件与生成时不一致")
    return problems


def fingerprint_of_export(version: DatasetVersion) -> str:
    """导出目录的指纹。"""
    from odplatform.common import fingerprint

    return fingerprint.of_tree(version.export_dir())
