# ADR-0003：注册表 + 三层配置，配置里只写名字

## 背景

「换一种标注格式」「换一种划分方法」「换一个推理后端」都是常见需求。如果每处 `if kind == "voc"`，
代码会越改越长，配置里也会出现两套互相对不上的参数名（配置写 `ratio`、代码读 `ratios`）。

## 决定

- 11 张注册表：读取器、写出器、划分方法、检查项、训练器、预测器、导出器、帧源、输出、
  ROI 策略、预处理。每张表都是 `Registry(table, what)`，实现用 `@表.register("名字", description=…)` 登记。
- 参数从函数 / 类构造的签名里读，不在配置里重复声明；注册表读类签名时去掉 `self`。
- 写错名字时用 `difflib` 给相近写法；写错参数名时提示该实现支持哪些参数。
- 配置分三层：`configs/datasets`（数据与焊缝口径）、`configs/train`（配方）、`configs/infer`（推理）。
- `odp registry scaffold <表>` 直接生成能贴进配置的片段；`odp registry check <数据集>` 一次列出
  配置里所有对不上的名字与参数，退出码 2。

## 后果

- 加一种实现 = 新建一个文件 + 一行登记，别处不动。
- 配置里出现拼写错误会在 `registry check` 阶段暴露，而不是跑到半夜才炸。
- 反向依赖：`data/core/config.py` 允许查 `data/split` 与 `weld` 的注册表（为了校验），
  这是分层测试里唯一显式登记的例外。
- 代价：多一层间接，读代码时要先知道「名字指向哪个实现」；用 `description` 与 `odp registry list` 补上。

## 替代方案

- 直接 import：配置里就得写 Python 路径，非程序员改不了。
- 插件式入口点（entry points）：安装期才生效，开发与答辩机上都不方便。
