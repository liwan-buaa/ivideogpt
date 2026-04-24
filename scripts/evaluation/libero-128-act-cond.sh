#!/usr/bin/env bash
set -euo pipefail

# 用法:
# 1) 默认 checkpoint:
#    bash scripts/evaluation/libero-128-act-cond.sh
# 2) 指定 transformer checkpoint:
#    bash scripts/evaluation/libero-128-act-cond.sh /path/to/checkpoint_100000
# 3) 指定 GPU:
#    CUDA_VISIBLE_DEVICES=0 bash scripts/evaluation/libero-128-act-cond.sh

TOKENIZER_PATH="/data/liwan/iVideoGPT/log_vqgan/2026-04-18-17:26:01-libero_tokenizer_scratch/checkpoint-200000/unwrapped_model"
DEFAULT_TRANSFORMER_PATH="/data/liwan/iVideoGPT/log_trm/2026-04-19-04:59:01-libero_transformer_scratch/checkpoints/checkpoint_100000"
TRANSFORMER_PATH="${1:-$DEFAULT_TRANSFORMER_PATH}"

accelerate launch --num_processes 1 train_gpt.py \
  --exp_name libero_128_act_cond_eval \
  --output_dir work_dirs/output \
  --seed 0 \
  --mixed_precision bf16 \
  --vqgan_type ctx_vqgan \
  --pretrained_model_name_or_path "${TOKENIZER_PATH}" \
  --pretrained_transformer_path "${TRANSFORMER_PATH}" \
  --config_name configs/llama/config.json \
  --action_conditioned --action_dim 7 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 1 \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz \
  --oxe_data_mixes_type libero --resolution 128 --dataloader_num_workers 8 \
  --video_stepsize 1 --segment_length 83 --context_length 2 \
  --eval_only \
  --eval_libero_2view \
  --eval_resume \
