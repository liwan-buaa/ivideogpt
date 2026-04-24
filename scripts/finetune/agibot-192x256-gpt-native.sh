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

if [[ -z "${TOKENIZER_PATH:-}" ]]; then
  TOKENIZER_CKPT="$(ls -dt log_vqgan_agibot_192x256/*/checkpoint-* 2>/dev/null | head -1 || true)"
  if [[ -z "${TOKENIZER_CKPT}" ]]; then
    echo "[ERROR] TOKENIZER_PATH is empty and no checkpoint found under log_vqgan_agibot_192x256"
    echo "Set TOKENIZER_PATH=/abs/path/to/.../unwrapped_model and rerun."
    exit 1
  fi
  TOKENIZER_PATH="${TOKENIZER_CKPT}/unwrapped_model"
fi

accelerate launch --num_processes "${NUM_PROCESSES}" --main_process_port "${MAIN_PROCESS_PORT}" train_gpt_agibot_192x256.py \
  --exp_name agibot_transformer_scratch --output_dir /shared1/lw/log_trm_agibot_192x256 --seed 0 --mixed_precision bf16 \
  --vqgan_type ctx_vqgan \
  --pretrained_model_name_or_path "${TOKENIZER_PATH}" \
  --config_name configs/llama/config.json --action_conditioned --action_dim 16 \
  --per_device_train_batch_size 16 --per_device_eval_batch_size 16 --gradient_accumulation_steps 1 \
  --learning_rate 1e-4 --lr_scheduler_type cosine --num_warmup_steps 5000 \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/agibot_npz \
  --resolution 256 --frame_height 192 --frame_width 256 --dataloader_num_workers 16 \
  --video_stepsize 1 --segment_length 59 --context_length 2 \
  --weight_decay 0.01 --llama_attn_drop 0.1 --embed_no_wd \
  --max_train_steps 100005
