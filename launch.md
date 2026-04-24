## 1) Tokenizer 启动命令

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch train_tokenizer.py \
  --exp_name libero_tokenizer_scratch --output_dir log_vqgan --seed 0 --mixed_precision bf16 \
  --model_type ctx_vqgan \
  --train_batch_size 2 --gradient_accumulation_steps 1 --disc_start 1000005 \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz \
  --oxe_data_mixes_type libero --resolution 128 --dataloader_num_workers 8 \
  --rand_select --video_stepsize 1 --segment_horizon 16 --segment_length 8 --context_length 1 \
  --max_train_steps 200005
```

### 参数解释

- `accelerate launch`：用 Accelerate 启动训练（支持单卡/多卡）。
- `train_tokenizer.py`：训练 tokenizer（VQ 编码器/解码器）。
- `--exp_name libero_tokenizer_scratch`：实验名，出现在输出目录名后缀。
- `--output_dir log_vqgan`：输出根目录。
- `--seed 0`：随机种子。
- `--mixed_precision bf16`：混合精度为 bf16。
- `--model_type ctx_vqgan`：使用上下文型 VQ 模型。
- `--train_batch_size 16`：每卡训练 batch size。
- `--gradient_accumulation_steps 1`：梯度累计步数。
- `--disc_start 1000005`：判别器启用步数阈值（大于总步数时基本等价于不启用 GAN 分支）。
- `--dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz`：数据根目录。
- `--oxe_data_mixes_type libero`：使用 `dataset_mixes.py` 里 `libero` 对应的数据项。
- `--resolution 64`：训练分辨率。
- `--dataloader_num_workers 8`：数据加载 worker 数。
- `--rand_select`：在 horizon 内随机选取时间片段。
- `--video_stepsize 1`：时间采样步长。
- `--segment_horizon 16`：随机选择的候选时长窗口。
- `--segment_length 8`：实际输入片段长度。
- `--context_length 2`：上下文帧长度。
- `--max_train_steps 200000`：总训练步数。

## 2) Transformer 启动命令

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch train_gpt.py \
  --exp_name libero_transformer_scratch --output_dir /shared/lw/log_trm --seed 0 --mixed_precision bf16 \
  --vqgan_type ctx_vqgan \
  --pretrained_model_name_or_path /data/liwan/iVideoGPT/log_vqgan/2026-04-18-17:26:01-libero_tokenizer_scratch/checkpoint-200005/unwrapped_model \
  --config_name configs/llama/config.json --action_conditioned --action_dim 7 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 1 \
  --learning_rate 1e-4 --lr_scheduler_type cosine \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz \
  --oxe_data_mixes_type libero --resolution 128 --dataloader_num_workers 8 \
  --video_stepsize 1 --segment_length 83 --context_length 2 \
  --use_fvd --use_frame_metrics \
  --weight_decay 0.01 --llama_attn_drop 0.1 --embed_no_wd \
  --max_train_steps 100005
```

### 参数解释

- `accelerate launch`：用 Accelerate 启动训练。
- `train_gpt.py`：训练视频 token 预测 Transformer。
- `--exp_name libero_transformer_scratch`：实验名。
- `--output_dir log_trm`：输出根目录。
- `--seed 0`：随机种子。
- `--mixed_precision bf16`：混合精度 bf16。
- `--vqgan_type ctx_vqgan`：tokenizer 类型，需和前一阶段一致。
- `--pretrained_model_name_or_path .../unwrapped_model`：Tokenizer 路径（用于把图像转 token），不是 transformer 预训练权重。
- `--config_name configs/llama/config.json`：Transformer 结构配置。
- `--action_conditioned`：开启动作条件建模。
- `--action_dim 7`：动作维度。
- `--per_device_train_batch_size 16`：每卡训练 batch size。
- `--per_device_eval_batch_size 16`：每卡评估 batch size。
- `--gradient_accumulation_steps 1`：梯度累计步数。
- `--learning_rate 1e-4`：学习率。
- `--lr_scheduler_type cosine`：学习率调度器类型。
- `--num_warmup_steps 5000`：warmup 步数。
- `--dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz`：数据根目录。
- `--oxe_data_mixes_type libero`：数据 mix 名。
- `--resolution 64`：输入分辨率。
- `--dataloader_num_workers 8`：数据加载 worker 数。
- `--video_stepsize 1`：时间采样步长。
- `--segment_length 16`：训练片段长度。
- `--context_length 2`：上下文长度。
- `--use_fvd`：评估时计算 FVD（需要 `pretrained_models/i3d/i3d_torchscript.pt`）。
- `--use_frame_metrics`：评估时计算逐帧指标（PSNR/SSIM/LPIPS）。
- `--weight_decay 0.01`：权重衰减。
- `--llama_attn_drop 0.1`：LLaMA attention dropout。
- `--embed_no_wd`：Embedding/Norm 参数不做 weight decay。
- `--log_steps 100`：训练日志打印频率。
- `--validation_steps 5000`：验证频率。
- `--checkpointing_steps 5000`：checkpoint 保存频率。
- `--max_train_steps 100000`：总训练步数。

