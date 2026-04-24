# /data/liwan/.cache/torch/hub
# pretrained_models/lpips/vgg.pth
pip install accelerate==0.30.1
pip install opencv-python
pip uninstall -y opencv-python numpy         
pip install "numpy==1.26.4" "opencv-python==4.10.0.84"
pip install --force-reinstall "huggingface_hub==0.25.2"
python -c "import torchvision.models as m; m.vgg16(weights=m.VGG16_Weights.IMAGENET1K_V1); from ivideogpt.vq_model.lpips import LPIPS; LPIPS();print('prefetch done')"
pip install piqa==1.3.2
pip install lpips==0.1.4
pip install peft==0.11.1
pip install datasets==2.19.2
pip uninstall -y aiohttp datasets
pip install "aiohttp==3.9.5" "datasets==2.19.2" "typing_extensions==4.12.2"
pip install tensorboard
下载i3d

CUDA_VISIBLE_DEVICES=4,5,6,7 accelerate launch train_tokenizer.py \
  --exp_name libero_tokenizer_scratch --output_dir log_vqgan --seed 0 --mixed_precision bf16 \
  --model_type ctx_vqgan \
  --train_batch_size 2 --gradient_accumulation_steps 1 --disc_start 1000005 \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz \
  --oxe_data_mixes_type libero --resolution 128 --dataloader_num_workers 8 \
  --rand_select --video_stepsize 1 --segment_horizon 16 --segment_length 8 --context_length 1 \
  --max_train_steps 200005


CUDA_VISIBLE_DEVICES=4,5,6,7 accelerate launch train_gpt.py \
  --exp_name libero_transformer_scratch --output_dir log_trm --seed 0 --mixed_precision bf16 \
  --vqgan_type ctx_vqgan \
  --pretrained_model_name_or_path /data/liwan/iVideoGPT/log_vqgan/2026-04-17-07:07:29-libero_tokenizer_scratch/checkpoint-10000/unwrapped_model \
  --config_name configs/llama/config.json --action_conditioned --action_dim 7 \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 1 \
  --learning_rate 1e-4 --lr_scheduler_type cosine --num_warmup_steps 5000 \
  --dataset_path /data/liwan/iVideoGPT/work_dirs/Datasets/libero_npz \
  --oxe_data_mixes_type libero --resolution 128 --dataloader_num_workers 8 \
  --video_stepsize 1 --segment_length 82 --context_length 1 \
  --use_fvd --use_frame_metrics \
  --weight_decay 0.01 --llama_attn_drop 0.1 --embed_no_wd \
  --log_steps 100 --validation_steps 5000 --checkpointing_steps 5000 \
  --max_train_steps 100005

  CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/evaluation/libero-64-act-cond.sh