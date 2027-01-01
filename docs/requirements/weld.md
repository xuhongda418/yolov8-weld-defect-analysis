# 需求与验收：焊缝表面缺陷检测与区段分布分析

本文件是验收清单。每条需求都写清「怎么算做完了」——能拿命令、文件或界面指出证据。
写法沿用 ODPlatform：需求只写可观察到的事实，不写实现细节。

## 1. 焊缝图像采集与预处理

| 项 | 要求 | 验收证据 |
| --- | --- | --- |
| 1.1 批量导入 | 一个目录里怎么摆都能读（VOC / COCO / YOLO / LabelMe） | `odp data new weld --format voc` 输出样本数与类别统计 |
| 1.2 单张 / 批量 | 单张走 Web「检测」，批量走 Web「批量」或 `odp infer run` | `runs/weld/infer/<编号>/detections.jsonl` 帧数等于图数 |
| 1.3 ROI | 自动、固定、人工三种；人工框放 `data/raw/weld/roi/<图片名>.json` | `odp weld analyze <编号>` 记录的 `roi.source` 为 `auto`/`fixed`/`manual` |
| 1.4 预处理 | 对比度增强（CLAHE）、去噪、锐化、伽马、缩放，按配置串起来 | `configs/datasets/weld.yaml` 的 `weld.preprocess`；`odp registry list transforms` |
| 1.5 规范输入 | 坐标统一成绝对像素、EXIF 转正、越界裁边 | `tests/test_pipeline.py::test_export_labels_are_yolo` |

## 2. 焊缝缺陷智能检测

| 项 | 要求 | 验收证据 |
| --- | --- | --- |
| 2.1 YOLOv8 | `trainer: ultralytics`，权重放 `models/pretrained/` | `odp train check weld-yolov8` 通过 |
| 2.2 三类缺陷 | 气孔 porosity、裂纹 crack、飞溅 spatter，编号顺序固定 | `odp data list weld` 与 `model.json` 的 `classes` |
| 2.3 输出 | 类别、框坐标、置信度 | `detections.jsonl` 每行 `{cls, conf, box}` |
| 2.4 绘制 | 原图上画框与中文标签，标签自动避让 | `runs/.../frames/`、Web 详情页右图 |
| 2.5 保存 | 结果可视化与结构化结果都落盘 | `outputs: [json, images]` 两处产物 |

## 3. 缺陷量化分析

| 项 | 要求 | 验收证据 |
| --- | --- | --- |
| 3.1 数量统计 | 单条焊缝的缺陷总数与分类数量 | `analysis.json` 的 `counts` |
| 3.2 面积与分布 | 缺陷面积、占焊缝面积比例 | `areas.total_mm2`、`area_ratio` |
| 3.3 像素换算 | `mm_per_px` 可配置，面积按平方换算 | `weld/geometry.py`；`tests/test_weld.py` |
| 3.4 缺陷清单 | 每条焊缝列出每个缺陷的类别、置信度、位置、面积 | `analysis.json` 的 `defects` |
| 3.5 分类统计 | 按类别给数量与面积 | `odp weld quality` 的帕累托表 |

## 4. 焊缝展开定位

| 项 | 要求 | 验收证据 |
| --- | --- | --- |
| 4.1 纵向坐标轴 | 沿焊缝方向的相对位置 `t ∈ [0,1]`，起点在焊缝一端 | `position.t` |
| 4.2 区段划分 | 等分 `weld.sections` 段，编号从 1 开始 | `position.section`、`sections[]` |
| 4.3 相对位置 | 沿焊缝到起点的实际距离（毫米） | `position.length_mm` |
| 4.4 左右判定 | 左侧 / 中部 / 右侧，按 `weld.lateral` 比例分 | `position.side`、`sides` |
| 4.5 展开图 | 一条焊缝一条轴，缺陷按位置落点，可单独打开 | `runs/weld/weld/<编号>/unfold/*.svg` |

## 5. 缺陷高发区段

| 项 | 要求 | 验收证据 |
| --- | --- | --- |
| 5.1 批次统计 | 同一批多条焊缝按区段汇总 | `odp weld sections` 的总表 |
| 5.2 数量与密度 | 每段数量、每米缺陷数（`处/米`） | `sections[].density` |
| 5.3 热力图 | 区段 × 批次（或工位、类别） | `runs/.../heatmap.html`、`heatmap.svg` |
| 5.4 高发识别 | 超过「平均 + 一个标准差」的段才算高发；各段一样多时不硬凑 | `hot[]`；`tests/test_weld.py::test_even_distribution_has_no_hot_spot` |
| 5.5 对比 | 不同批次 / 工位逐段对比 | `odp weld sections --by station` 的分组与 `compare` |

## 6. 焊接质量统计与追溯

| 项 | 要求 | 验收证据 |
| --- | --- | --- |
| 6.1 批次工位统计 | 记录里带 `batch`、`station`，可按其筛选 | `odp weld sections --batch B2401 --station 工位-01` |
| 6.2 缺陷率与等级 | 缺陷率 = 含缺陷焊缝 / 全部焊缝；A/B/C/D 判级 | `odp weld quality` 两张表 |
| 6.3 帕累托与报表 | 帕累托图 + 可打印 HTML 报告 | `pareto.svg`、`report.html` |
| 6.4 历史查询 | 按批次、工位、类别、日期翻历史并导出 CSV | Web「历史」页、`GET /records`、`/exports/records.csv` |
| 6.5 追溯 | 一条记录能追到当时的模型、阈值、数据版本 | Web「追溯」页、`GET /trace`、`odp runs show --lineage` |

## 7. 模型管理与样本回流

| 项 | 要求 | 验收证据 |
| --- | --- | --- |
| 7.1 版本管理 | 每次训练一份 `model.json`，权重留在原地，别名指向它 | `odp model list/show` |
| 7.2 更新与切换 | 起别名、切当前模型；导出 ONNX/TensorRT | `odp model alias/export`、Web「模型」页 |
| 7.3 效果对比 | 只有数据、份数、conf、imgsz 一致才放进同一张表 | `odp eval compare` |
| 7.4 人工复核 | 低置信度进队列，可改类别 / 改框 / 标为误报 | `odp weld review --collect/--fix`、Web「复核」页 |
| 7.5 回流 | 复核后的样本写成 YOLO 数据集，下次 `data prepare` 带上 | `data/raw/weld-review/`、`review.json` |

## 不做的事（写清楚边界）

- 不做缺陷的三维定位与深度估计；面积按图像平面计算。
- 不替代工艺评定：判级规则来自配置里的 `weld.grades`，需企业标准确认。
- 不做自动标注；复核只处理模型已给出的框。
- 演示训练器与演示预测器的输出不能作为实验结论。

## 验收方式

```bash
uv run pytest -q                 # 结构、公共层、划分、焊缝算法、数据链路
odp registry check weld          # 配置文件里的名字与参数
odp data check weld              # 数据质量
odp weld report                  # 打开生成的 report.html 逐条对照上面七张表
uv run odp-api                   # 在浏览器里点一遍：检测 → 批量 → 历史 → 统计 → 追溯 → 复核
```
