# 基于 YOLOv8 的钢材焊缝表面缺陷检测与区段分布分析系统

一套从「一批焊缝图片」走到「一份能交给质检的质量结论」的完整系统：数据版本、训练、评估、
推理、焊缝展开定位、区段统计、质量统计与追溯、模型版本与样本回流，全部按 ODPlatform 的工程
要求组织——配置描述实验、运行留下记录、注册表驱动实现、清理不会出事。

- 命令行：`odp`（十组子指令，覆盖数据到报表）
- Web 端：`odp-api` + `apps/web`（检测、批量、历史、统计、追溯、模型与复核）
- 领域层：`odplatform.weld`（ROI、预处理、展开坐标、区段、热力图、判级、帕累托、复核回流）

## 项目进度

每周更新本表；任务级实时状态见[进度看板](https://github.com/users/xuhongda418/projects/1)，周记录见 `docs/weekly.md`。

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 1 | 工程骨架：配置、运行记录、注册表、清理 | 代码完成，待联调验证 |
| 2 | 数据链路：读取器、划分、校验、版本指纹 | 代码完成，待联调验证 |
| 3 | 训练与评估：训练器、指标、阈值、错误分析 | 代码完成，待联调验证 |
| 4 | 推理与焊缝分析：ROI、展开、区段、热力图 | 代码完成，待联调验证 |
| 5 | 质量统计、追溯与报告输出 | 进行中 |
| 6 | Web 端联调与复核回流 | 进行中 |
| 7 | 真实数据训练、论文与答辩材料 | 未开始 |

## 七个功能模块落在哪

| 需求 | 命令行 | 代码 |
| --- | --- | --- |
| 1 焊缝图像采集与预处理（批量导入、ROI、增强去噪） | `odp data new/convert/check` | `data/convert`、`weld/roi.py`、`weld/transforms.py` |
| 2 焊缝缺陷智能检测（YOLOv8、三类缺陷、框与置信度） | `odp train run`、`odp infer run` | `train/trainers/yolo.py`、`models/predictors`、`infer` |
| 3 缺陷量化分析（数量、面积、像素↔毫米、清单） | `odp weld analyze` | `weld/geometry.py`、`weld/service.py` |
| 4 展开定位（纵向坐标轴、区段、左中右、展开图） | `odp weld analyze` | `weld/unwrap.py`、`weld/render.py` |
| 5 高发区段（区段统计、密度、热力图、高发识别、批次对比） | `odp weld sections/heatmap` | `weld/sections.py`、`weld/heatmap.py` |
| 6 质量统计与追溯（批次工位、缺陷率、等级、帕累托、历史查询） | `odp weld quality/report`、`odp runs` | `weld/quality.py`、`apps/api` |
| 7 模型管理与样本回流（版本、切换、复核、回流） | `odp model`、`odp weld review` | `models/catalog.py`、`weld/review.py` |

## 快速开始

```bash
# 1. 环境（Python 3.11+）
uv sync                                  # 只跑核心链路
uv sync --extra train --extra web         # 要真实训练与 Web 端时

# 2. 工作区（仓库本身就是工作区，已初始化；换目录时执行）
odp init

# 3. 数据：先要一份能跑的数据
uv run python tools/fetch_dataset.py --list     # 公开数据集线索（自行下载并核对授权）
uv run python tools/make_demo_weld.py --count 36 --clean   # 或者先用演示数据把流程跑通

# 4. 配置初稿 → 质检 → 生成版本
odp data new weld --format voc     # 已有 configs/datasets/weld.yaml 时跳过
odp data check weld
odp data prepare weld

# 5. 训练（演示训练器几秒出结果；真实训练换成 weld-yolov8）
odp train check weld-demo
odp train run weld-demo
odp model alias <训练编号> weld-prod

# 6. 评估 → 选阈值 → 写回模型说明
odp eval run weld-prod --part val
odp eval errors <评估编号> --apply-thresholds
odp eval run weld-prod --part test

# 7. 推理 → 焊缝分析 → 区段/质量/报告
odp infer run weld-folder
odp weld analyze <推理编号> --batch B2401
odp weld sections --by station
odp weld heatmap
odp weld quality
odp weld report            # runs/weld/weld/<编号>/report.html
odp data report weld       # 数据分析与质检报告

# 8. Web 端
cd apps/web && npm install && npm run build && cd ../..
uv run odp-api --web apps/web/dist --alarm-class crack
```

真实训练：`models/pretrained/` 放 `yolov8n.pt`，然后 `odp train check weld-yolov8` →
`odp train run weld-yolov8`。换类别、换工位、换区段数只改 `configs/datasets/weld.yaml`。

## 目录结构

```
odp-workspace.yaml        工作区标记（paths.py 靠它定位根目录）
configs/datasets/         数据集配置：类别、来源、划分、清洗、焊缝 ROI 与区段
configs/train/            训练配方：数据版本、训练器、架构、框架参数、追踪
configs/infer/            推理配置：模型、帧源、输出、模式
src/odplatform/
  common/                 工作区、运行记录、日志、计时、注册表、指纹、绘制、表格
  data/core/              统一表示（Box/Obj/Sample）、配置、清单、版本、指纹
  data/convert/           4 个读取器、3 个写出器、YOLO 导出
  data/split/             5 种划分，落到 split.json 才算数
  data/validate/          8 项检查（含焊缝专属 weld-roi）+ 按配置清洗
  train/                  配方、覆盖、预检、demo/ultralytics 训练器
  models/                 模型说明 model.json、预测器（demo/yolo/onnx/tensorrt）、导出、测速
  eval/                   COCO 口径指标、四道核对、阈值选择、五类错误、可比对比
  infer/                  5 个帧源、4 段流水线、中文绘制、4 类输出
  weld/                   ROI、预处理、展开坐标、区段、热力图、质量、复核、报告
  reset/                  清理计划、回收区、历史
  cli/                    odp 的全部子指令
apps/api/src/odp_api/     FastAPI + SQLite（记录、批次、统计、追溯、复核、导出）
apps/web/                 Vue 3 + TS 前端（7 个页面，SVG 自绘图表）
tools/                    演示数据生成、数据集线索与导入
tests/                    结构约束、公共层、划分、焊缝算法、数据链路
docs/                     需求与验收清单、架构决策记录（ADR）
```

## 工程约定（照 ODPlatform 的要求）

- **配置描述实验**：数据、训练、推理三层配置分开；程序只读配置，不改配置。
- **运行一定留记录**：每个会处理数据的指令都写 `runs/<数据集>/<阶段>/<编号>/`，
  里面有 `run.json`（结局、耗时、输入、摘要）、`run.log`、`config.yaml`（当时实际生效的配置）。
- **版本由内容算出来**：原始数据、处理设置、处理逻辑三样合成 12 位版本编号；
  编号一样，数据就一样。训练锁定版本，评估核对版本。
- **注册表驱动**：读取器、写出器、划分方法、检查项、训练器、预测器、导出器、帧源、输出、
  ROI 策略、预处理共 11 张表。`odp registry list` 看全部，`odp registry scaffold` 生成配置写法，
  `odp registry check weld` 一次列全配置里写错的名字。
- **清理出不了事故**：`odp reset --dataset weld` 先给清单，加 `--yes` 才移进回收区，
  `odp trash restore` 放回来；只有 `odp trash empty --yes` 会真删。原始数据、配置、权重、应用数据
  永远在保护名单里。
- **两类退出码**：能自己处理的错误打印「错误 / 提示」两行、退出码 1；命令写法不对退出码 2；
  Ctrl+C 退出码 130。

## 数据从哪来

`uv run python tools/fetch_dataset.py --list` 会列出 GDXray（Weld 系列）、RIAWELC、
Roboflow Universe 的焊接缺陷数据集、Kaggle 焊接缺陷数据集、NEU-DET 等线索。
前两个是**射线**焊缝内部缺陷，与本系统关注的**表面**缺陷不同，用之前先确认题目与授权。
拿到数据后放进 `data/raw/weld/`，`odp data new weld --format voc|yolo|coco|labelme` 生成配置初稿。

## 必须说明的边界

- `demo` 训练器与 `demo` 预测器只用于把流程跑通：**它们的指标是编的，框是启发式找的暗斑，
  不能当实验结论**。真实结论必须来自 `weld-yolov8` 配方 + 真实数据。
- `mm_per_px` 需要现场标定（量一个已知尺寸的标定块），否则面积与密度只有相对意义。
- 自动 ROI 是灰度投影的近似做法，工件或机位变化大时改用 `fixed` 或 `manual`。
- 阈值只能在验证集上选；评估用 0.001、推理用每类阈值，两件事别混。
