#!/bin/bash  # 使用 bash 解释器执行单卡 H100 训练脚本

# SLURM SUBMIT SCRIPT  # 标记这是可提交到 Slurm 的单卡 H100 作业脚本

#SBATCH --nodes=1  # 申请 1 个计算节点
#SBATCH -p zs  # 使用 zs 分区，如集群分区不同请按实际修改
#SBATCH --ntasks-per-node=1  # 单卡训练只启动 1 个任务
#SBATCH --gres=gpu:1  # 只申请 1 张 GPU，满足单张 H100 80GB 训练约束
#SBATCH --nodelist=gnode02  # 指定运行节点为 gnode02，如不固定节点可删除本行
#SBATCH --cpus-per-task=16  # 为单个训练进程分配 16 个 CPU 核心，供 DataLoader worker 使用
#SBATCH --mem=250G  # 申请 250G CPU 内存，用于 ERA5 NPY 读取和缓存

source ~/.bashrc  # 加载用户 bash 环境配置，使 conda activate 可用

conda activate xichen_v1  # 激活用户指定的 xichen_v1 conda 环境

export CUDA_VISIBLE_DEVICES=0  # 单卡训练仅暴露第 0 张 GPU 给当前作业
export NCCL_DEBUG=INFO  # 保留 NCCL 日志变量，若误开 distributed 可用于排查，但单卡默认不初始化 NCCL
export NCCL_IB_DISABLE=1  # 单卡默认禁用 IB/RoCE，避免集群网络配置影响本地训练
export NCCL_P2P_DISABLE=1  # 单卡没有 GPU 间 P2P 通信需求，禁用后更保守
export NCCL_NSOCKS_PERTHREAD=2  # 保留用户模板中的 NCCL socket 参数
export NCCL_SOCKET_NTHREADS=4  # 保留用户模板中的 NCCL socket 线程参数

# debugging flags (optional)  # 以下是可选调试参数
export PYTHONFAULTHANDLER=1  # Python 崩溃时打印详细堆栈信息

python train.py \
  --config ./configs/train_h100_80gb_single_gpu.yaml \
  --dataset_config_path ./dataset_config_public02.yaml \
  --loss_config_path ./loss_config_public02.yaml \
  --mask_config_path ./masking_config_public02.yaml \
  --device cuda:0
# 上方命令使用单进程单 GPU 训练，不使用 torchrun，不启用 DDP
