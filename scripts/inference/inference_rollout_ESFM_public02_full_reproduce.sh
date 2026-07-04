#!/bin/bash
# 使用 bash 解释器执行 rollout 推理脚本。

source ~/.bashrc
# 加载用户 bash 环境配置。

conda activate xichen_v1
# 激活 xichen_v1 conda 环境。

export CUDA_VISIBLE_DEVICES=0
# rollout 推理默认使用 1 张 GPU，避免输出顺序复杂化。

python inference_rollout.py \
  --config ./configs/config_ESFM_public02_full_reproduce.yaml \
  --dataset_config_path ./dataset_config_public02.yaml \
  --loss_config_path ./loss_config_public02.yaml \
  --mask_config_path ./masking_config_public02.yaml \
  --checkpoint ./checkpoints/esfm_public02_best.pt \
  --NUM_ROLLOUT_STEPS 56
# 上方命令使用 best checkpoint 执行 56 步 autoregressive rollout。
