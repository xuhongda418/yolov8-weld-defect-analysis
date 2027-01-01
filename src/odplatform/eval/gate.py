"""评估前的四道核对：权重、数据、类别表、评的是哪一份数据。

任何一项不对就不评。理由很简单：权重被人换过、数据被动过、类别表顺序不对、
评的不是“没见过”的那一份，算出来的分数就不能写进报告，更不能拿来选阈值。

这里只把问题攒起来返回，不抛错；谁来抛、抛什么由 ``service`` 决定，
因为它还要把这些问题和“怎么改”一起交给用户。
"""

from __future__ import annotations

from odplatform.common.errors import OdpError
from odplatform.data.core import version as versions
from odplatform.data.core.version import DatasetVersion
from odplatform.models import catalog
from odplatform.models.catalog import ModelEntry

#: 交代情况、不拦人的那几条，用这个前缀开头。
NOTE = "说明："

#: 能评的份：训练没见过的是 val 和 test，train 评自己是自欺欺人。
PARTS = ("val", "test")


def check(
    entry: ModelEntry,
    *,
    part: str,
    data_label: str,
    allow_other_data: bool,
) -> list[str]:
    """核对这个模型和这份数据能不能放在一起评。

    Args:
        entry: 要评的模型。
        part: 评哪一份，val 或 test。
        data_label: 这次要评的数据，写法 ``数据集@版本``；空字符串表示训练时那一版。
        allow_other_data: 允许评和训练不是同一版的数据。

    Returns:
        问题清单，空列表表示四件事都对上了。``NOTE`` 开头的那几条只是交代
        （例如两份数据的 test 重叠了几张），不拦人，用 ``blocking`` 挑掉。
    """
    card = entry.card
    issues: list[str] = []

    agrees, why = catalog.weights_status(entry)
    if not agrees:
        issues.append(f"权重和 model.json 记的不一致：{why}")

    trained, problem = _load(card.dataset_name, card.dataset_version, what="训练时的数据版本")
    if problem:
        issues.append(problem)

    chosen, problem = _load(*_label(card, data_label), what="这次要评的数据")
    if problem:
        issues.append(problem)
    if chosen is not None and list(chosen.classes) != list(card.classes):
        issues.append(
            f"类别表对不上：模型是 {'、'.join(card.classes)}，"
            f"数据版本 {chosen.label} 是 {'、'.join(chosen.classes)}"
        )

    if chosen is not None and trained is not None:
        if chosen.dataset == trained.dataset and chosen.version == trained.version:
            if part not in PARTS:
                issues.append(
                    f"评的是训练那一版 {trained.label} 的 {part}："
                    f"训练集不能自己评自己，改成 {' 或 '.join(PARTS)}"
                )
        elif not allow_other_data:
            issues.append(
                f"这次要评的是 {chosen.label}，不是训练时的 {trained.label}；"
                "评别的数据要显式说明允许"
            )
        else:
            issues.append(
                f"{NOTE}评的是 {chosen.label}，不是训练时的 {trained.label}；"
                f"两份数据的 test 重叠 {overlap(trained, chosen)} 张"
            )
    return issues


def blocking(issues: list[str]) -> list[str]:
    """从 ``check`` 的返回里挑出真正不许评的那几条。"""
    return [text for text in issues if not text.startswith(NOTE)]


def overlap(left: DatasetVersion, right: DatasetVersion) -> int:
    """两份数据的 test 有几张是同一张图（按样本身份算）。

    Args:
        left: 第一份数据版本。
        right: 第二份数据版本。

    Returns:
        身份交集的张数；划分读不出来时算 0。
    """
    try:
        first = set(left.split().ids("test"))
        second = set(right.split().ids("test"))
    except OdpError:
        return 0
    return len(first & second)


def _label(card, data_label: str) -> tuple[str, str]:
    """把“数据集@版本”拆成（数据集，版本）；只写了版本就用训练时的数据集名。"""
    text = (data_label or "").strip()
    if not text:
        return card.dataset_name, card.dataset_version
    dataset, _, version = text.partition("@")
    if version:
        return dataset, version
    return card.dataset_name, dataset


def _load(
    dataset: str, version_text: str, *, what: str
) -> tuple[DatasetVersion | None, str | None]:
    """找一版数据并核对有没有被动过。

    Args:
        dataset: 数据集名。
        version_text: 版本编号，可以只写前几位。
        what: 问题文字里的称呼，例如“这次要评的数据”。

    Returns:
        （版本，问题）。找不到或被动过时问题不为空，版本可能是 None。
    """
    if not dataset or not version_text:
        # 版本留空在 find_version 里等于“取最新”，那会悄悄评到别的一版上去
        return None, f"{what}没记下来（{dataset or '数据集不明'}@{version_text or '版本不明'}）"
    try:
        found = versions.find_version(dataset, version_text)
    except OdpError as exc:
        return None, f"{what}找不到：{exc.message}（要的是 {dataset}@{version_text}）"
    try:
        problems = versions.verify(found)
    except OdpError as exc:
        return found, f"{what} {found.label} 读不出来：{exc.message}"
    if problems:
        return found, f"{what} {found.label} 被改动过：{'；'.join(problems)}"
    return found, None
