#!/usr/bin/env bash
set -euo pipefail

NUM_PROCESSES="${NUM_PROCESSES:-1}"

accelerate launch --num_processes "${NUM_PROCESSES}" train_tokenizer_agibot.py \
  --exp_name agibot_tokenizer_scratch --output_dir log_vqgan_agibot_192x256 --seed 0 --mixed_precision bf16 \
  --model_type ctx_vqgan \
  --train_batch_size 16 --gradient_accumulation_steps 1 --disc_start 1000005 \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/agibot_npz \
  --resolution 256 --frame_height 192 --frame_width 256 --dataloader_num_workers 8 \
  --rand_select --video_stepsize 1 --segment_horizon 16 --segment_length 8 --context_length 2 \
  --max_train_steps 200000
