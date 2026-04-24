#!/usr/bin/env bash
set -euo pipefail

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

accelerate launch --num_processes "${NUM_PROCESSES}" --main_process_port "${MAIN_PROCESS_PORT}" train_tokenizer_agibot_192x256.py \
  --exp_name agibot_tokenizer_scratch --output_dir /shared/lw/agibot_tokenizer --seed 0 --mixed_precision bf16 \
  --model_type ctx_vqgan \
  --pretrained_model_name_or_path /data/liwan/iVideoGPT/log_vqgan_agibot_192x256/2026-04-23-08:00:50-agibot_tokenizer_scratch/checkpoint-95000/unwrapped_model \
  --train_batch_size 1 --gradient_accumulation_steps 1 --disc_start 1000005 \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/agibot_npz \
  --resolution 256 --frame_height 192 --frame_width 256 --dataloader_num_workers 16 \
  --rand_select --video_stepsize 1 --segment_horizon 12 --segment_length 8 --context_length 2 \
  --max_train_steps 105005
