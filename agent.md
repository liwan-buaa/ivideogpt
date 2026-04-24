# AgiBot 192x256 训练与评估任务说明（Agent 执行规范）

## 1. 任务目标
在不影响当前正在运行流程的前提下，必须通过三类脚本完成 AgiBot 流程：`train_tokenizer_agibot.py`（训练 tokenizer）、`train_gpt_agibot.py`（训练 GPT）、以及 AgiBot 专用推理启动脚本（该三者均为必需实现路径，不是可选项）。

核心目标：
- 必须使用 `train_tokenizer_agibot.py` 与 `train_gpt_agibot.py` 承载 AgiBot 训练/评估逻辑；不得复用或改动现有 libero 主训练脚本来实现本任务。
- `train_tokenizer_agibot.py` 与 `train_gpt_agibot.py` 的改造目标必须明确为：支持 `192x256` 分辨率下的训练与推理（不是仅做 AgiBot 适配）。
- 使用 `work_dirs/Datasets/agibot_npz/train` 全量数据训练。
- 新增 AgiBot 专用配置目录与配置文件：`configs/ctx_vae192x256/`（注意目录名使用 `x`，不使用 `*`）。
- AgiBot 每个 episode 有 3 个视角；训练采样时每次从同一 episode 的 3 个视角中随机选 1 个视角。
- 推理评估阶段支持 3 视角可视化，输出对比 MP4 为 2x3 拼接（上排 GT 三视角，下排 Pred 三视角）。
- 预测未来帧长度固定为 57 帧（future length = 57）。
- 推理启动脚本必须以 `work_dirs/Datasets/agibot_npz/eval` 作为推理数据集输入。

---

## 2. 数据与采样要求

### 2.1 训练数据来源
- 仅使用：`work_dirs/Datasets/agibot_npz/train`
- 不使用 libero 的 99:1 自动切分逻辑。
- 本任务不要求在代码内再做 train/eval 划分（如需 eval 输入，后续可单独接入）。

### 2.2 多视角训练采样（3 视角）
训练时采样逻辑要求：
1. 先按 episode 采样。
2. 在该 episode 的 3 个视角文件中随机采样 1 个视角。
3. 后续 segment 抽取、tokenize、训练流程按单视角样本正常进行。

说明：
- 该策略目标是避免把同一时刻三视角同时塞进一个样本；而是把三视角当成同 episode 下的可替换观测。

---

## 3. 评估/推理要求

### 3.1 基础要求
- 在 `train_gpt_agibot.py` 中实现 AgiBot 专用评估流程（可沿用 `evaluate_libero_2view` 风格并改造）。
- 预测未来长度固定为 57 帧。
- 推理时数据集路径固定指向：`work_dirs/Datasets/agibot_npz/eval`。

### 3.2 可视化拼接要求（重点）
输出 MP4 采用 2x3 布局：
- 第一行：3 个视角 GT
- 第二行：3 个视角 Pred

即每一帧拼接方式：
- top row = `[gt_view1 | gt_view2 | gt_view3]`
- bottom row = `[pred_view1 | pred_view2 | pred_view3]`

### 3.3 输出风格
- 保存与 libero 评估一致风格的可视化与中间产物（目录组织与命名风格尽量统一）。
- 若存在尾窗不足目标长度，遵循当前项目已确认策略：对齐有效长度后再补齐到目标长度（本任务目标长度为 57）。

---

## 4. 序列长度要求
- 本任务要求“预测 57 帧”。
- 因此实际配置应满足：
  - `pred_len = segment_length - context_length = 57`
- 相关训练与评估参数必须保持一致，避免训练目标与推理目标不一致。

---

## 5. 允许修改的文件范围（严格）

仅允许修改以下文件：
1. `train_tokenizer_agibot.py`（必改）
2. `train_gpt_agibot.py`（必改）
3. `configs/ctx_vae192x256/` 下的配置文件（新增或修改，必需）
4. AgiBot 专用推理启动脚本：`scripts/evaluation/*agibot*.sh`（新增或修改，必需）

如实现必须新增少量 agibot 专用辅助文件，仅允许放在：
- `scripts/evaluation/`（仅 agibot 相关）
- 或 `work_dirs/scripts/`（仅 agibot 相关）

---

## 6. 禁止修改的文件范围（严格）

禁止修改以下内容：
- 任何 libero 现有训练/推理主文件（例如 `train_gpt.py`, `train_gpt_copy.py`, `train_tokenizer.py`）
- 现有通用数据加载核心文件（除非明确追加授权）
- 已在跑任务所依赖的配置和脚本
- 与本任务无关的其他仓库文件

---

## 7. 完成判定（Done Criteria）
满足以下条件视为完成：
1. 必须提供并使用三个脚本：`train_tokenizer_agibot.py`、`train_gpt_agibot.py`、AgiBot 专用推理启动脚本。
2. `train_tokenizer_agibot.py` 与 `train_gpt_agibot.py` 已完成并验证对 `192x256` 分辨率训练/推理的支持。
3. AgiBot 训练可以从 `work_dirs/Datasets/agibot_npz/train` 正常读数并训练。
4. 训练采样策略为“按 episode -> 随机选 1/3 视角”。
5. 推理脚本使用 `work_dirs/Datasets/agibot_npz/eval` 作为输入数据集。
6. 推理评估能产出 2x3 拼接 MP4（3 视角 GT + 3 视角 Pred）。
7. 预测未来长度固定为 57 帧，并在训练与评估中一致。
8. 未改动允许范围外文件。
