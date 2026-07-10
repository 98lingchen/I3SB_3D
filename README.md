# I3SB_3D

Official PyTorch implementation of:

**Mobile Head CT Noise Reduction Using Implicit Image-to-Image Schrödinger Bridge**

## Overview

This repository contains the implementation of a 3D Implicit Image-to-Image Schrödinger Bridge (I³SB) framework for mobile head CT denoising.

The proposed method formulates CT denoising as an image-to-image diffusion process. The noisy CT image is used as both the starting point and structural prior. The model operates on 3D image patches to reduce noise while preserving anatomical structures and tissue boundaries.





## Training

Run `bash schrodinger_main_3d_final.sh` to train the proposed I³SB model.

## Testing

Run `bash schrodinger_main_3d_final_test.sh` to test a trained model and generate denoised CT images.

## Pretrained Model

Pretrained Model The pretrained model and related files can be downloaded from [[Google Drive]](https://drive.google.com/file/d/1ZWR8bNa4hyJDdJ6laxXoibD-rUspBNqc/view?usp=sharing). Please place the downloaded files in the corresponding checkpoint directory before testing.

## Dataset

The datasets used in this study are subject to institutional restrictions and are not publicly available.

## Acknowledgments

Thanks for the open-source implementations of diffusion and Schrödinger Bridge models that inspired this work.

## Citation

Thanks for the published paper "Implicit Image-to-Image Schrödinger Bridge for Image Restoration".
