#!/bin/bash

SCRIPT=/fs/ess/PAS3128/lingchen/code/i3sb/code/code_i3sb/code_20250226_2/schrodinger_main_3d_final.py

python -u $SCRIPT \
  --mode test \
  --gpu 1 \
  --train_data 
  --train_results_folder 
  --input_folder 
  --test_results_folder
  --load_step 50 \
  --patch_z 32 \
  --patch_h 128 \
  --patch_w 128 \
  --overlap_z 4 \
  --overlap_h 32 \
  --overlap_w 32 \
  --image_size 512 \
  --sampling_timesteps 10 \
  --clip_min -100 \
  --clip_max 200 \
  --norm_div 100.0 \
  --gaussian_sigma_scale 0.2 \
  --position_encoding