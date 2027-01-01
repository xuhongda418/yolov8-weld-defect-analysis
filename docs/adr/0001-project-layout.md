# ADR-0001：单一工作区 + 按阶段分目录

## 背景

数据版本、训练、评估、推理、焊缝分析各自产出文件。如果每处自己拼路径，很快会出现
「配置在 A、权重在 B、报告在 C」，清理时也不敢动，最后磁盘上堆满没人认识的东西。

## 决定

一个工作区，根目录放一个标记文件 `odp-workspace.yaml`；`paths.py` 是唯一知道目录结构的地方。

- 区域表 `AREAS`：`configs`、`data/raw`、`data/processed`、`runs`、`cache`、`models/pretrained`、
  `mlflow`、`var`、`.odp`（含回收区）。
- 运行目录一律是 `runs/<数据集>/<阶段>/<编号>/`，阶段名限定为
  `data / train / eval / infer / bench / weld / report / compare / review`。
- 原始数据、配置、预训练权重、应用数据列为保护区域；清理逻辑靠 `paths.is_protected` 判断，
  不靠各模块自己列表。

## 后果

- 找东西只有一条路径规则，`odp runs list` 能扫全平台。
- 清理范围可以被穷举，`--dataset` 与 `--all` 之所以安全，是因为区域是登记的。
- 新增一类产物时，先改 `paths.AREAS`，清理、显示、测试都会自动认识它。
- 代价：工作区不能随意挪动层级；跨磁盘时要先 `odp init` 再搬数据。

## 替代方案

- 全部塞进一个 `outputs/`：阶段混在一起，清理粒度做不到「只清一个数据集」。
- 用数据库记录路径：只读的离线环境（答辩机）打不开，且运行记录脱离文件不好查。
