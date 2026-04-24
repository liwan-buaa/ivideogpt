# Text-Conditioned GPT 需求文档（离线文本 + 显式 train 列表）

## 1. 你的最终要求（固定）
1. 只做 `text_conditioned` 新功能。
2. 文本只走**离线预编码**，训练/评估期间不在线跑文本编码器。
3. 文本编码器固定：**BERT**，pooling 固定：**mean**。
4. instruction 取值规则固定：`instructions[0]`。
5. **暂不支持** `action_conditioned + text_conditioned` 同时开启。
6. `train_gpt` 训练样本必须按 `work_dirs/Datasets/90/annotations_train.json` 中列出的 episode 来决定（不再依赖默认 99:1 文件名切分）。

---

## 2. 目标
在不破坏现有无条件/动作条件代码路径的前提下，新增一条可独立使用的 `text_conditioned` 训练与评估路径。

---

## 3. 数据与对齐规则

### 3.1 视频数据
- 仍使用：`work_dirs/Datasets/libero_npz/90/*.npz`
- 单个样本文件命名：`TASK__EP__head.npz` / `TASK__EP__hand.npz`

### 3.2 文本标注（训练集约束）
- 训练列表来源：`work_dirs/Datasets/90/annotations_train.json`
- 从每条标注的 `actions` 路径解析 `TASK/EP/actions.npy`，转换为 `TASK__EP`
- 训练时只允许使用这些 `TASK__EP` 对应的 npz（head/hand）

### 3.3 文本来源
- 指令来自标注字段 `instructions`
- 固定使用：`instructions[0]`

---

## 4. 离线文本预编码（必须）

新增脚本：
- `work_dirs/scripts/process_data/libero_text_embed.py`

功能：
1. 读取 `annotations_train.json`（可选读取 `annotations_eval.json`）
2. 提取每个 `TASK__EP` 的文本：`instructions[0]`
3. 用 BERT 编码后做 mean pooling，得到 `[D]` 向量
4. 保存文本 embedding 文件

输出文件建议：
- `work_dirs/Datasets/libero_text_emb/train_text_emb.npz`
- `work_dirs/Datasets/libero_text_emb/eval_text_emb.npz`（如需要评估）
- `work_dirs/Datasets/libero_text_emb/meta.json`

`train_text_emb.npz` 格式：
- `episode_keys`: `str[N]`
- `text_embeds`: `float32[N, D]`

`meta.json` 必含：
- `encoder_name_or_path`（BERT 路径）
- `pooling = mean`
- `instruction_rule = instructions[0]`
- `embedding_dim`

---

## 5. 代码改造范围
允许修改：
- `train_gpt.py`
- `ivideogpt/data/simple_dataloader.py`
- `ivideogpt/transformer/__init__.py`
- 新增：`ivideogpt/transformer/text_model.py`

不允许：
- 删除现有 `action_conditioned` 和无条件功能

---

## 6. train_gpt.py 需要新增的参数
- `--text_conditioned`（bool）
- `--text_emb_train_path`（str）
- `--text_emb_eval_path`（str，可选）
- `--text_missing_ok`（bool，默认 false）
- `--train_annotations_path`（str，默认 `work_dirs/Datasets/90/annotations_train.json`）

参数约束：
- 若 `--text_conditioned` 与 `--action_conditioned` 同时为 true：直接报错并退出（按你要求，暂不支持）

---

## 7. dataloader 改造要求（关键）

### 7.1 新增 train episode 白名单过滤
在 `dataset_name == "90"` 路径中，新增参数：
- `train_annotations_path`

行为：
1. 读取 `annotations_train.json`
2. 解析出训练 episode key 集合（`TASK__EP`）
3. 初始化样本时，仅保留 key 在该集合内的 episode
4. 训练集不再使用默认 `i % 100 != 0` 的 split 逻辑

### 7.2 文本 embedding 加载
新增可选参数：
- `load_text=False`
- `text_emb_path=None`
- `text_missing_ok=False`

返回样式：
- text 模式：`images, text_emb`
- 非 text 模式保持原样

---

## 8. 模型改造（text wrapper）
新增：`ivideogpt/transformer/text_model.py`
- 类名：`HeadModelWithText`
- 输入：`text_embeds [B, D]`
- 用 `Linear(D -> hidden_size)` 做投影
- 注入 token embeddings 后再调用底层 LLM
- `forward` 与 `generate` 都支持 `text_embeds`

并在 `ivideogpt/transformer/__init__.py` 导出。

---

## 9. 训练入口接线
在 `train_gpt.py` 中：
1. `--text_conditioned` 时，dataloader 传入 `load_text=True`、`text_emb_train_path`。
2. 训练循环从 batch 取出 `text_embeds`。
3. `model_input['text_embeds'] = text_embeds`。
4. 评估路径同样传入 `text_embeds`（若启用 eval）。

---

## 10. 启动命令形态（text-conditioned）
```bash
python train_gpt.py \
  --exp_name libero_transformer_text_cond \
  --output_dir /shared/lw/log_trm \
  --seed 0 --mixed_precision bf16 \
  --vqgan_type ctx_vqgan \
  --pretrained_model_name_or_path /data/liwan/iVideoGPT/log_vqgan/<tokenizer>/unwrapped_model \
  --config_name configs/llama/config.json \
  --text_conditioned \
  --text_emb_train_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_text_emb/train_text_emb.npz \
  --text_emb_eval_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_text_emb/eval_text_emb.npz \
  --train_annotations_path /data/liwan/iVideoGPT/work_dirs/Datasets/90/annotations_train.json \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 1 --learning_rate 1e-4 --lr_scheduler_type cosine \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz \
  --oxe_data_mixes_type libero --resolution 128 --dataloader_num_workers 8 \
  --video_stepsize 1 --segment_length 83 --context_length 2 \
  --weight_decay 0.01 --llama_attn_drop 0.1 --embed_no_wd \
  --max_train_steps 100005 --max_eval_iters 2 --validation_steps 20000
```

---

## 11. 验收标准
1. `--text_conditioned` 单独开启可跑通。
2. 训练集 episode 覆盖与 `annotations_train.json` 一致。
3. 若同时开 `--action_conditioned --text_conditioned`，程序明确报错。
4. 不开 `--text_conditioned` 时，现有流程不回归。

---

## 12. 还缺什么
1. BERT 本地路径最终确认（例如 `/shared/wzy/Checkpoints/bert-base-uncased`）。
2. 是否需要单独 `annotations_eval.json` 驱动评估集过滤（建议需要）。
