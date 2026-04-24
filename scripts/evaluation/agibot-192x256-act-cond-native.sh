#!/usr/bin/env bash
set -euo pipefail

# 用法:
# 1) 默认 checkpoint:
#    bash scripts/evaluation/agibot-192x256-act-cond-native.sh
# 2) 指定 transformer checkpoint:
#    bash scripts/evaluation/agibot-192x256-act-cond-native.sh /path/to/checkpoint_100000
# 3) 指定 GPU / 进程数:
#    NUM_PROCESSES=1 CUDA_VISIBLE_DEVICES=0 bash scripts/evaluation/agibot-192x256-act-cond-native.sh

TOKENIZER_PATH="${TOKENIZER_PATH:-/data/liwan/iVideoGPT/log_vqgan_agibot_192x256/latest/checkpoint/unwrapped_model}"
DEFAULT_TRANSFORMER_PATH="${DEFAULT_TRANSFORMER_PATH:-/data/liwan/iVideoGPT/log_trm_agibot_192x256/latest/checkpoints/checkpoint_100000}"
TRANSFORMER_PATH="${1:-$DEFAULT_TRANSFORMER_PATH}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-auto}"

if [[ "${MAIN_PROCESS_PORT}" == "auto" ]]; then
  MAIN_PROCESS_PORT="$(
    python - <<'PY'
import socket
s = socket.socket()
s.bind(("127.0.0.1", 0))
print(s.getsockname()[1])
s.close()
PY
  )"
fi

accelerate launch --num_processes "${NUM_PROCESSES}" --main_process_port "${MAIN_PROCESS_PORT}" train_gpt_agibot_192x256.py \
  --exp_name agibot_192x256_eval \
  --output_dir work_dirs/output_agibot_eval \
  --seed 0 \
  --mixed_precision bf16 \
  --vqgan_type ctx_vqgan \
  --pretrained_model_name_or_path "${TOKENIZER_PATH}" \
  --pretrained_transformer_path "${TRANSFORMER_PATH}" \
  --config_name configs/llama/config.json \
  --action_conditioned --action_dim 16 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 1 \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/agibot_npz \
  --resolution 256 --frame_height 192 --frame_width 256 --dataloader_num_workers 8 \
  --video_stepsize 1 --segment_length 59 --context_length 2 \
  --eval_only \
  --eval_agibot_3view
