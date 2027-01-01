"""结构约束：分层不能倒着依赖，配置里的名字必须在代码里存在。

这几条测试比功能测试更重要：它们保证“以后加功能时不会把结构拆坏”。
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "odplatform"

#: 允许的依赖方向：左边可以 import 右边，反过来不行。
#: data/core 允许查 data/split 与 weld 的注册表——配置校验必须知道“有哪些方法/策略/预处理”，
#: 否则写错名字要等到跑起来才发现；models 允许用 data/core 的两个小结构（Box、图片读取）。
LAYERS = {
    "common": set(),
    "data/core": {"common", "data/split", "weld"},
    "data/convert": {"common", "data/core"},
    "data/split": {"common", "data/core"},
    "data/validate": {"common", "data/core"},
    "data": {"common", "data/core", "data/convert", "data/split", "data/validate"},
    "train": {"common", "data/core", "models"},
    "models": {"common", "data/core"},
    "eval": {"common", "data/core", "models"},
    "infer": {"common", "data/core", "models"},
    "weld": {"common", "data/core"},
    "reset": {"common"},
    "cli": {"common", "data", "data/core", "data/convert", "data/split", "data/validate", "train", "models", "eval", "infer", "weld", "reset"},
}


def imports(path: Path) -> set[str]:
    """一个文件里出现过的平台内部层名（data 下面细到子包）。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("odplatform"):
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names if alias.name.startswith("odplatform"))
    found: set[str] = set()
    for module in modules:
        parts = module.split(".")
        if len(parts) < 2:
            continue
        if parts[1] == "data" and len(parts) > 2:
            found.add(f"data/{parts[2]}")
        else:
            found.add(parts[1])
    return found


def layer_of(path: Path) -> str | None:
    """文件属于哪一层。"""
    rel = path.relative_to(SRC).with_suffix("")
    parts = rel.parts
    if parts[0] in ("common", "cli", "reset", "train", "models", "eval", "infer", "weld"):
        return parts[0]
    if parts[0] == "data" and len(parts) > 1:
        return f"data/{parts[1]}"
    return None


def test_layers_do_not_depend_upwards() -> None:
    """每一层只依赖允许的那几层。"""
    problems: list[str] = []
    for path in SRC.rglob("*.py"):
        layer = layer_of(path)
        if layer is None or layer not in LAYERS:
            continue
        allowed = LAYERS[layer] | {layer}
        for name in imports(path):
            if name in ("", layer):
                continue
            if name not in allowed:
                problems.append(f"{path.relative_to(SRC)}（{layer}）依赖了 {name}")
    assert not problems, "分层依赖倒置：\n" + "\n".join(problems)


def test_common_depends_on_nothing() -> None:
    """common 是地基：它不许认识别的层。"""
    for path in (SRC / "common").glob("*.py"):
        assert not (imports(path) - {"common"}), f"{path.name} 依赖了上层"


def test_registry_names_exist() -> None:
    """六张注册表都能导入，且各自有名字。"""
    from odplatform.data.convert import registry as readers
    from odplatform.data.split import registry as splitters
    from odplatform.data.validate import registry as checks
    from odplatform.infer import frames, output
    from odplatform.models import exporters, predictor
    from odplatform.train import registry as trainers
    from odplatform.weld import registry as weld

    readers.load()
    splitters.load()
    checks.load()
    trainers.load()
    weld.load()
    predictor.load()
    exporters.load()
    frames.load()
    output.load()

    assert readers.READERS.names
    assert splitters.SPLITTERS.names
    assert checks.CHECKS.names
    assert trainers.TRAINERS.names
    assert weld.ROI_STRATEGIES.names
    assert weld.TRANSFORMS.names
    assert predictor.PREDICTORS.names
    assert exporters.EXPORTERS.names
    assert frames.FRAME_SOURCES.names
    assert output.OUTPUTS.names


def test_check_classes_have_no_self_in_params() -> None:
    """注册表读类签名时要去掉 self，配置校验才不会被自己挡住。"""
    from odplatform.data.validate import registry as checks

    checks.load()
    for entry in checks.CHECKS:
        assert "self" not in entry.params, entry.name
