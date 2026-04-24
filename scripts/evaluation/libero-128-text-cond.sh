#!/usr/bin/env bash
set -euo pipefail

# 用法:
# 1) 默认 checkpoint:
#    bash scripts/evaluation/libero-128-text-cond.sh
# 2) 指定 checkpoint:
#    bash scripts/evaluation/libero-128-text-cond.sh /path/to/checkpoint_xxx
# 3) 多卡:
#    NUM_PROCESSES=4 CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/evaluation/libero-128-text-cond.sh

TOKENIZER_PATH="/data/liwan/iVideoGPT/log_vqgan/2026-04-18-17:26:01-libero_tokenizer_scratch/checkpoint-200005/unwrapped_model"
DEFAULT_TRANSFORMER_PATH="/data/liwan/iVideoGPT/log_trm/2026-04-23-17:12:22-libero_transformer_text_cond/checkpoints/checkpoint_100000"
TRANSFORMER_PATH="${1:-$DEFAULT_TRANSFORMER_PATH}"

NUM_PROCESSES="${NUM_PROCESSES:-1}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-0}"

TEXT_EMB_TRAIN="/data/liwan/iVideoGPT/work_dirs/Datasets/libero_text_emb/train_text_emb.npz"
TEXT_EMB_EVAL="/data/liwan/iVideoGPT/work_dirs/Datasets/libero_text_emb/eval_text_emb.npz"
TRAIN_ANN="/data/liwan/iVideoGPT/work_dirs/Datasets/90/annotations_train.json"
EVAL_ANN="/data/liwan/iVideoGPT/work_dirs/Datasets/90/annotations_eval.json"

accelerate launch --num_processes "${NUM_PROCESSES}" --main_process_port "${MAIN_PROCESS_PORT}" train_gpt.py \
  --exp_name libero_128_text_cond_eval \
  --output_dir work_dirs/output \
  --seed 0 \
  --mixed_precision bf16 \
  --vqgan_type ctx_vqgan \
  --pretrained_model_name_or_path "${TOKENIZER_PATH}" \
  --pretrained_transformer_path "${TRANSFORMER_PATH}" \
  --config_name configs/llama/config.json \
  --text_conditioned \
  --text_emb_train_path "${TEXT_EMB_TRAIN}" \
  --text_emb_eval_path "${TEXT_EMB_EVAL}" \
  --train_annotations_path "${TRAIN_ANN}" \
  --eval_annotations_path "${EVAL_ANN}" \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 1 \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz \
  --oxe_data_mixes_type libero --resolution 128 --dataloader_num_workers 8 \
  --video_stepsize 1 --segment_length 83 --context_length 2 \
  --eval_only \
  --eval_libero_2view \
  --eval_resume
