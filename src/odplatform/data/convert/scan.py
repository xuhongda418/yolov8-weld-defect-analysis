"""扫描原始数据：找出全部图片，给每张图一个身份。

身份就是图片在原始数据里的相对路径，去掉 images、labels、annotations、JPEGImages
这类只说明“这里放的是什么”的目录名。同一份原始数据里身份唯一，划分、质检、训练
都靠它把图、标注、划分对齐。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from odplatform.data.core import image
from odplatform.data.core.errors import AnnotationError, DataError
from odplatform.data.core.model import PARTS, Sample, SourceData
from odplatform.data.core.origin import part_of

#: 只说明“放的是什么”的目录名，算身份时整段去掉。大小写不敏感。
FILLERS = frozenset(
    {
        "images",
        "image",
        "imgs",
        "img",
        "jpgs",
        "jpegimages",
        "jpgimages",
        "pngimages",
        "labels",
        "label",
        "annotations",
        "annotation",
        "anns",
        "xml",
        "json",
    }
)


def identity(path: Path) -> str:
    """样本身份：去掉“放的是什么”的目录名，扩展名小写。

    Args:
        path: 相对原始数据目录的路径；给绝对路径也行，盘符会被忽略。

    Returns:
        正斜杠写法、扩展名小写的身份。

    Examples:
        ``JPEGImages/site01/cam2_0004.jpg`` → ``site01/cam2_0004.jpg``；
        ``train/images/a.jpg`` → ``train/a.jpg``。
    """
    parts = [p for p in path.parts if p and not p.endswith(":")]
    if not parts:
        return ""
    kept = [p for p in parts[:-1] if p.lower() not in FILLERS]
    name = Path(parts[-1])
    return "/".join([*kept, name.stem + name.suffix.lower()])


@dataclass
class Found:
    """一次扫描的结果。

    Attributes:
        root: 原始数据目录。
        images: 身份 → 图片路径，按身份排序。
        others: 除图片以外的文件（标注、类别表、data.yaml 等）。
        parts: 身份 → train/val/test，只记数据自带划分的那部分。
    """

    root: Path
    images: dict[str, Path]
    others: list[Path] = field(default_factory=list)
    parts: dict[str, str] = field(default_factory=dict)

    def where(self, path: Path) -> str:
        """一个文件相对原始数据目录的写法。"""
        try:
            return path.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    def read_text(self, path: Path) -> str:
        """读一份标注文本：UTF-8 优先，读不出来换 GBK。

        Args:
            path: 标注文件。

        Returns:
            文件的全部文字。

        Raises:
            AnnotationError: UTF-8 和 GBK 都读不出来。
        """
        data = path.read_bytes()
        for encoding in ("utf-8-sig", "gbk"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise AnnotationError(
            f"标注文件读不出来：{self.where(path)}",
            hint="用记事本或 VS Code 另存为 UTF-8 再跑一次",
        )


def scan(src: Path) -> Found:
    """把一个目录里的图与其余文件都列出来。

    Args:
        src: 原始数据目录，会往里递归。

    Returns:
        扫描结果。

    Raises:
        DataError: 目录不存在，或者里面一张图都没有。
        AnnotationError: 两张图算出了同一个身份。
    """
    root = src.expanduser().resolve()
    if not root.is_dir():
        raise DataError(
            f"找不到目录：{src}",
            hint="把图片和标注放进 data/raw/<数据集名>/，或者用 --source 指到已有的目录名",
        )
    images: dict[str, Path] = {}
    others: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if not image.is_image(path):
            others.append(path)
            continue
        key = identity(path.relative_to(root))
        if key in images:
            raise AnnotationError(
                f"两张图归到了同一个身份：{images[key].relative_to(root).as_posix()}"
                f" 与 {path.relative_to(root).as_posix()}",
                hint="重名时多写几级文件夹，让同名图分到不同目录里",
            )
        images[key] = path
    if not images:
        raise DataError(
            f"{root.as_posix()} 里没有图片",
            hint=f"认得这些扩展名：{'、'.join(image.FORMATS)}；确认 --source 指对了目录",
        )
    ordered = {key: images[key] for key in sorted(images)}
    parts = {sid: part for sid in ordered if (part := part_of(sid))}
    return Found(root, ordered, others, parts)


def _part_root(found: Found, sample: Sample) -> str:
    """一份样本所在的那层目录（相对原始数据根），例如 train/images。"""
    parent = Path(found.where(Path(sample.path))).parent.as_posix()
    tail = max(0, len(sample.id.split("/")) - 2)  # 身份里份名和文件名以外的层数
    segments = [seg for seg in parent.split("/") if seg not in ("", ".")]
    if tail and len(segments) >= tail:
        segments = segments[:-tail]
    return "/".join(segments)


def source_data(found: Found, samples: list[Sample], fmt: str) -> SourceData:
    """把读出来的样本和原始数据的位置装成一份 ``SourceData``。

    Args:
        found: 扫描结果。
        samples: 读取器读出来的样本。
        fmt: 原始格式名。

    Returns:
        带自带来历信息的数据：各份目录、自带划分、以及一句说明。
    """
    preset = {sample.id: part for sample in samples if (part := found.parts.get(sample.id))}
    roots: dict[str, str] = {}
    for part in PARTS:
        first = next((s for s in samples if preset.get(s.id) == part and s.path), None)
        if first is not None:
            roots[part] = _part_root(found, first)
    notes: list[str] = []
    if preset:
        counts = {part: 0 for part in PARTS}
        for part in preset.values():
            counts[part] = counts.get(part, 0) + 1
        detail = "、".join(f"{part} {counts[part]} 张" for part in PARTS if counts.get(part))
        notes.append(f"数据自带划分（{detail}），优先沿用，成绩才能和别人放在一起比")
    return SourceData(samples=list(samples), format=fmt, roots=roots, preset=preset, notes=notes)
