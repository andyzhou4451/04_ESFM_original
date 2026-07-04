#!/bin/bash  # 使用 bash 解释器执行脚本

# SLURM SUBMIT SCRIPT  # 标记这是 SLURM 提交脚本

#SBATCH --nodes=1  # 申请 1 个节点
#SBATCH -p zs  # 使用 zs 分区
#SBATCH --ntasks-per-node=1  # 单卡训练只启动 1 个任务
#SBATCH --gres=gpu:1  # 只申请 1 张 GPU，符合单卡 H100 80GB 约束
#SBATCH --nodelist=gnode02  # 指定运行节点为 gnode02
#SBATCH --cpus-per-task=16  # 给单个训练进程分配 16 个 CPU 核心用于 DataLoader
#SBATCH --mem=250G  # 申请 250G 内存用于 ERA5 NPY 读取和索引缓存

source ~/.bashrc  # 加载用户 bash 环境配置

conda activate xichen_v1  # 激活 xichen_v1 conda 环境

export CUDA_VISIBLE_DEVICES=0  # 单卡训练只暴露第 0 张 GPU
export NCCL_DEBUG=INFO  # 打开 NCCL 日志，便于误开启 distributed 时排查问题
export NCCL_IB_DISABLE=1  # 单卡训练禁用 InfiniBand，避免网络配置影响本地训练
export NCCL_P2P_DISABLE=1  # 单卡训练不需要 GPU P2P 通信，保持兼容性优先
export NCCL_NSOCKS_PERTHREAD=2  # 设置每个线程的 socket 数量
export NCCL_SOCKET_NTHREADS=4  # 设置 NCCL socket 线程数量

# debugging flags (optional)  # 以下是可选调试参数
export PYTHONFAULTHANDLER=1  # Python 崩溃时打印详细堆栈信息

python train.py \
  --config ./configs/train_h100_80gb_single_gpu.yaml \
  --dataset_config_path ./dataset_config_public02.yaml \
  --loss_config_path ./loss_config_public02.yaml \
  --mask_config_path ./masking_config_public02.yaml \
  --device cuda:0
# 上方命令为单进程单 GPU 训练入口，不使用 torchrun，不启用 DDP
