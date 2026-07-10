#!/bin/bash

SCRIPT=schrodinger_main_3d_final.py

python -u $SCRIPT \
  --mode train \
  --gpu 1 \
  --train_data 
  --train_results_folder 
  --model_dim 64 \
  --cond_dim 32 \
  --channels 1 \
  --cond_channels 3 \
  --dim_mults 1 2 4 8 \
  --patch_z 32 \
  --patch_h 128 \
  --patch_w 128 \
  --timesteps 1000 \
  --sampling_timesteps 10 \
  --beta_max 0.3 \
  --train_batch_size 1 \
  --train_lr 8e-5 \
  --train_num_steps 50000 \
  --gradient_accumulate_every 8 \
  --ema_decay 0.995 \
  --num_samples 4 \
  --save_and_sample_every 1000 \
  --image_size 512 \
  --position_encoding \
  --amp
