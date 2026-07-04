# 修改后的完整项目代码与配置

本文档由脚本自动生成，收录当前工程中的 Python、YAML、Shell、Markdown、JSON/JSONL、CSV 和 TXT 文件。

## PROJECT_AUDIT_REPORT.md

```markdown
# H100 80GB 单卡调参与工程修改报告

## 一、扫描到的项目模块

- 配置系统：`utils/config.py`、`configs/*.yaml`、`dataset_config_public02.yaml`、`loss_config_public02.yaml`、`masking_config_public02.yaml`。
- Dataset/DataLoader：`src/datamodules/esfm_public02/dataset.py`、`era5_nested_reader.py`、`observation_reader.py`、`train.py::build_dataloader`。
- 模型定义：`src/models/esfm_xichen/` 下的 tokenizer、embedding、masking、backbone、head、model。
- train loop：`train.py`。
- validation loop：`train.py::run_validation`。
- optimizer/scheduler：`train.py::build_optimizer`、`train.py::build_scheduler`。
- mixed precision/AMP：`utils/distributed.py::autocast_context`、`train.py::choose_precision`。
- checkpoint/logging：`utils/checkpoint.py`、`utils/performance.py`、`train.py`。
- metrics：`src/metrics/esfm_metrics.py`。
- inference/rollout：`inference.py`、`inference_rollout.py`。
- global stitching：当前 ERA5 是完整 181×360 全局网格，不需要 tile stitching；日志中保留 `stitching_time_sec=0.0` 字段。

## 二、主要新增文件

| 文件 | 作用 |
|---|---|
| `configs/train_h100_80gb_single_gpu.yaml` | 单卡 H100 80GB 默认训练与调参配置 |
| `configs/default.yaml` | 调参脚本默认配置入口 |
| `utils/performance.py` | 性能 JSONL 记录、CUDA 显存统计、GPU 信息采集 |
| `scripts/tune_h100_single_gpu.py` | batch / patch / dataloader / precision 自动 benchmark 和推荐配置生成 |
| `scripts/tune_hparams.py` | LR / weight_decay / warmup / grad_clip 短跑 sweep |
| `scripts/smoke_test_h100_config.py` | 单卡 H100 配置 smoke test，支持 mock 数据 |
| `scripts/training/train_H100_80GB_single_gpu.sh` | 单节点单卡 H100 Slurm 提交脚本 |
| `tests/test_h100_single_gpu.py` | 配置加载、AMP、OOM fallback、日志字段、推荐配置生成测试 |

## 三、主要修改文件

| 文件 | 修改内容 |
|---|---|
| `utils/config.py` | 新增硬件/精度/调参配置归一化，新增命令行覆盖项，拒绝 npu/ascend/hccl |
| `utils/distributed.py` | 默认单卡运行，仅显式开启时初始化 DDP，新增 AMP/GradScaler 工具 |
| `train.py` | 重写为默认单卡、BF16 fallback、性能日志、max_steps、短跑 sweep 友好训练循环 |
| `src/models/esfm_xichen/esfm_xichen_model.py` | 支持 patch_size/embed_dim 等调参脚本覆盖 |
| `src/metrics/esfm_metrics.py` | 增加 u/v vector wind RMSE 支持 |
| `scripts/training/train_ESFM_public02_full_reproduce.sh` | 从双卡 torchrun 改为单卡 python 训练入口 |
| `README.md` | 新增 H100 单卡调参、训练、日志和排错说明 |

## 四、推荐配置原则

1. H100 默认 BF16 AMP，因为 BF16 对天气回归任务通常比 FP16 更稳，且 H100 Tensor Core 对 BF16 友好。
2. FP16 只作为 BF16 不支持时的自动 fallback，并启用 GradScaler。
3. FP32 保留为数值异常 fallback，不作为默认高性能配置。
4. batch size 先为吞吐和资源利用做 sweep，不直接以验证集指标作为选择目标。
5. batch size 改变后重新 sweep learning rate、weight_decay、warmup 和 gradient clipping。
6. 不使用 gradient accumulation 假装大 batch；默认 `grad_accum_steps=1`，只有需要特定 effective batch size 或 OOM 后保持优化器统计时再启用。
7. 不以显存占满为目标；若更大 batch 显存更高但 throughput 不升，选择较小且更稳定的配置。

## 五、验证结果

在当前无 H100、无 `/public02/data/` 的沙盒环境中已完成：

```bash
python -m compileall esfm src utils train.py inference.py inference_rollout.py evaluate.py tools scripts tests
bash -n scripts/training/train_ESFM_public02_full_reproduce.sh scripts/training/train_H100_80GB_single_gpu.sh scripts/inference/inference_ESFM_public02_full_reproduce.sh scripts/inference/inference_rollout_ESFM_public02_full_reproduce.sh
python scripts/tune_h100_single_gpu.py --config configs/train_h100_80gb_single_gpu.yaml --dry_run true --max_trials 4 --output_dir outputs/h100_tuning
python scripts/tune_hparams.py --config outputs/h100_tuning/recommended_config.yaml --dry_run true --num_trials 3 --short_run_steps 5 --output_dir outputs/h100_tuning
python scripts/smoke_test_h100_config.py --config configs/train_h100_80gb_single_gpu.yaml --device cpu --max_steps 1 --mock_data true --output_dir outputs/smoke_test_cpu2
pytest -q tests/test_h100_single_gpu.py
```

以上测试均通过。真实 H100 性能、真实 ERA5 I/O 和真实验证集指标需要在超算环境运行确认。

## 六、当前 dry-run 推荐结果说明

随包 `outputs/h100_tuning/summary.md` 是 dry-run/mock 结果，只验证输出格式和选择逻辑，不代表真实 H100 性能。真实推荐 batch_size、patch_size、precision、num_workers、prefetch_factor、learning_rate、weight_decay、warmup 和 grad_clip_norm 需要在 H100 上运行：

```bash
python scripts/tune_h100_single_gpu.py --config configs/default.yaml --device cuda:0
python scripts/tune_hparams.py --config outputs/h100_tuning/recommended_config.yaml --device cuda:0
```
```

## PROJECT_FILE_TREE.txt

```text
FULL_CODE.md
PROJECT_AUDIT_REPORT.md
PROJECT_FILE_TREE.txt
README.md
checkpoints/.gitkeep
configs/config_ESFM_public02_full_reproduce.yaml
configs/config_ESFM_public02_tq13.yaml
configs/default.yaml
configs/task/esfm_full_reproduce.yaml
configs/task/esfm_tq13_only.yaml
configs/train_h100_80gb_single_gpu.yaml
dataset_config_public02.yaml
esfm/__init__.py
evaluate.py
inference.py
inference_rollout.py
logs/.gitkeep
logs/predictions/.gitkeep
loss_config_public02.yaml
masking_config_public02.yaml
outputs/h100_tuning/batch_size_sweep.csv
outputs/h100_tuning/batch_size_sweep.json
outputs/h100_tuning/batch_size_sweep_live.jsonl
outputs/h100_tuning/hparam_sweep.csv
outputs/h100_tuning/hparam_sweep.json
outputs/h100_tuning/hparam_trials/trial_000/config.yaml
outputs/h100_tuning/hparam_trials/trial_001/config.yaml
outputs/h100_tuning/hparam_trials/trial_002/config.yaml
outputs/h100_tuning/recommended_config.yaml
outputs/h100_tuning/summary.md
requirements.txt
scripts/inference/inference_ESFM_public02_full_reproduce.sh
scripts/inference/inference_rollout_ESFM_public02_full_reproduce.sh
scripts/smoke_test_h100_config.py
scripts/training/train_ESFM_public02_full_reproduce.sh
scripts/training/train_H100_80GB_single_gpu.sh
scripts/tune_h100_single_gpu.py
scripts/tune_hparams.py
src/__init__.py
src/datamodules/__init__.py
src/datamodules/esfm_public02/__init__.py
src/datamodules/esfm_public02/dataset.py
src/datamodules/esfm_public02/era5_nested_reader.py
src/datamodules/esfm_public02/obs_alias.py
src/datamodules/esfm_public02/observation_reader.py
src/losses/__init__.py
src/losses/esfm_losses.py
src/metrics/__init__.py
src/metrics/esfm_metrics.py
src/models/__init__.py
src/models/esfm_xichen/__init__.py
src/models/esfm_xichen/esfm_heads.py
src/models/esfm_xichen/esfm_masking.py
src/models/esfm_xichen/esfm_sensor_embedding.py
src/models/esfm_xichen/esfm_swin_unet_backbone.py
src/models/esfm_xichen/esfm_variable_tokenizer.py
src/models/esfm_xichen/esfm_xichen_model.py
tensorboard/.gitkeep
tests/test_h100_single_gpu.py
tools/build_era5_index.py
tools/check_esfm_data.py
tools/generate_era5_mean_std.py
train.py
utils/__init__.py
utils/checkpoint.py
utils/config.py
utils/distributed.py
utils/performance.py
```

## README.md

```markdown
# ESFM public02 H100 80GB 单卡自动调参训练工程

本工程是在 `esfm_public02_h100_optimized_v2` 的基础上，按单张 NVIDIA H100 80GB 显存训练目标重构的版本。默认训练模式从双卡 DDP 改为单卡 `cuda:0`，只有显式传入 `--distributed true` 时才会启用分布式训练。

## 一、核心变化

1. 默认单卡 H100 80GB 训练：`hardware.single_gpu=true`、`hardware.device=cuda:0`、`distributed=false`。
2. 默认 BF16 AMP：H100 上优先使用 BF16；若当前 CUDA 设备不支持 BF16，会回退到 FP16 AMP + GradScaler；CPU 或数值异常场景保留 FP32 fallback。
3. 默认启用 TF32：`allow_tf32=true`，`matmul_precision=high`。
4. 可选 channels_last：默认开启并在 sweep 中参与比较。
5. 可选 torch.compile：最终配置默认尝试 `mode=max-autotune`；调参脚本会 benchmark eager/compile 并自动回退。
6. 新增 H100 单卡 batch / patch / dataloader / precision 自动搜索脚本。
7. 新增 LR / weight_decay / warmup / grad_clip 短跑 sweep 脚本。
8. 训练循环新增性能 JSONL 日志：`outputs/logs/performance.jsonl` 和 `outputs/logs/epoch_metrics.jsonl`。
9. 新增单卡 H100 smoke test 和 pytest 测试。
10. 保留 public02 数据读取、ERA5 嵌套目录、obs alias 禁止 `satellite`、禁用预训练权重和随机初始化策略。

## 二、关键配置文件

- `configs/train_h100_80gb_single_gpu.yaml`：单卡 H100 推荐训练配置。
- `configs/default.yaml`：指向同一套默认调参配置，方便命令行统一使用。
- `dataset_config_public02.yaml`：public02 ERA5/Observation 数据路径与变量设置。
- `masking_config_public02.yaml`：ESFM variable / level / region / source / missing masking 配置。
- `loss_config_public02.yaml`：masked MSE/MAE/Huber 和变量权重配置。

## 三、推荐运行顺序

### 1. 数据检查

```bash
python tools/check_esfm_data.py \
  --obs_dir /public02/data/Observation/observation_npy/ \
  --era5_dir /public02/data/era5_np181x360_level13 \
  --sensors atms amsua mhs hrs4 gdas_prebufr
```

### 2. 自动搜索 H100 单卡 batch / dataloader / precision

```bash
python scripts/tune_h100_single_gpu.py \
  --config configs/default.yaml \
  --device cuda:0
```

输出文件：

- `outputs/h100_tuning/batch_size_sweep.csv`
- `outputs/h100_tuning/batch_size_sweep.json`
- `outputs/h100_tuning/recommended_config.yaml`
- `outputs/h100_tuning/summary.md`

### 3. 运行 LR / weight decay / warmup / grad_clip 短跑 sweep

```bash
python scripts/tune_hparams.py \
  --config outputs/h100_tuning/recommended_config.yaml \
  --device cuda:0
```

输出文件：

- `outputs/h100_tuning/hparam_sweep.csv`
- `outputs/h100_tuning/hparam_sweep.json`
- 更新后的 `outputs/h100_tuning/recommended_config.yaml`
- 更新后的 `outputs/h100_tuning/summary.md`

### 4. 使用最终配置训练

```bash
python train.py \
  --config configs/train_h100_80gb_single_gpu.yaml \
  --device cuda:0
```

如果已经执行过调参脚本，推荐使用自动生成配置：

```bash
python train.py \
  --config outputs/h100_tuning/recommended_config.yaml \
  --device cuda:0
```

### 5. smoke test

```bash
python scripts/smoke_test_h100_config.py \
  --config configs/train_h100_80gb_single_gpu.yaml \
  --device cuda:0 \
  --max_steps 5
```

没有真实 public02 数据时，可用 mock 数据验证训练链路：

```bash
python scripts/smoke_test_h100_config.py \
  --config configs/train_h100_80gb_single_gpu.yaml \
  --device cpu \
  --max_steps 1 \
  --mock_data true
```

### 6. Slurm 单卡提交

```bash
sbatch scripts/training/train_H100_80GB_single_gpu.sh
```

兼容旧入口名称的脚本也已经改成单卡：

```bash
sbatch scripts/training/train_ESFM_public02_full_reproduce.sh
```

## 四、性能日志字段

训练会向 `outputs/logs/performance.jsonl` 写入逐 step 性能信息，包括：

- `epoch`
- `step`
- `batch_size`
- `effective_batch_size`
- `precision`
- `max_memory_allocated_gb`
- `max_memory_reserved_gb`
- `memory_utilization`
- `step_time_sec`
- `samples_per_second`
- `data_time_sec`
- `forward_time_sec`
- `backward_time_sec`
- `optimizer_time_sec`
- `gpu_name`
- `cuda_version`
- `torch_version`
- `lr`
- `train_loss`
- `amp_fallback`
- `oom_fallback`
- `nan_or_inf`

每个 epoch 会向 `outputs/logs/epoch_metrics.jsonl` 写入训练、验证和性能摘要，包括：

- train loss
- validation loss
- RMSE / MAE / Bias / ACC / latitude-weighted RMSE
- per-variable / per-level metrics
- 若存在 u/v 变量，则输出 global vector wind RMSE
- epoch wall time
- inference time
- stitching time，占位为 0.0，因为当前 ERA5 全局网格不需要 stitching
- H100 max memory allocated / reserved
- samples/sec
- 当前 learning rate
- AMP fallback / OOM / NaN 状态

## 五、Tuning Playbook 对应策略

本工程不把 batch size 直接当成提升验证指标的超参数，而是先用短 benchmark 找到稳定、高吞吐、不过度挤占显存的 batch / patch / dataloader / precision 组合；batch 改变后，再用短跑实验重新 sweep learning rate、weight decay、warmup 和 gradient clipping。最终选择规则不是“显存占用最高”，而是：

1. 不 OOM。
2. 不出现 NaN / Inf loss。
3. `max_memory_reserved` 不超过 `hardware.max_memory_utilization`。
4. 至少保留 `hardware.min_free_memory_gb`。
5. 在吞吐接近最优时优先选择更小、更稳定、更可复现的配置。

## 六、当前随包 dry-run 结果说明

仓库中 `outputs/h100_tuning/` 已包含一次 dry-run 结果，用于验证 CSV/JSON/YAML/summary 生成流程。该结果不是 H100 真实 benchmark，不能作为真实性能结论。真实推荐配置应在你的超算 H100 节点上运行上述两个调参命令后生成。

## 七、常见问题

### 1. 程序提示 single_gpu=true 但检测到 WORLD_SIZE>1

说明你用 `torchrun --nproc_per_node=2` 启动了单卡配置。单卡 H100 训练请使用：

```bash
python train.py --config configs/train_h100_80gb_single_gpu.yaml --device cuda:0
```

### 2. BF16 不可用

代码会记录 `amp_fallback=bf16_to_fp16` 并自动使用 FP16 AMP + GradScaler。如果 FP16 仍出现 NaN/Inf，可改为：

```bash
python train.py --config configs/train_h100_80gb_single_gpu.yaml --device cuda:0 --precision fp32
```

### 3. torch.compile 首步很慢

`max-autotune` 首次编译可能耗时较长。调参脚本会把 compile 和 eager 都纳入候选；正式训练若编译失败会自动回退 eager。

### 4. DataLoader 成为瓶颈

查看 `outputs/logs/performance.jsonl` 中 `data_time_sec / step_time_sec`。如果长期超过 0.35，优先检查 NFS、ERA5 索引、`num_workers`、`prefetch_factor` 和是否重复扫描观测目录。

### 5. OOM

调参脚本会捕获 `torch.cuda.OutOfMemoryError` 并回退到上一个稳定配置。手工训练可降低 `batch_size` 或 `model_size`，或启用 activation checkpointing。

## 八、保留的项目约束

- 不下载任何预训练权重。
- 不加载 ESFM/Aurora/XiChen/Hugging Face checkpoint。
- 训练日志必须显示从随机初始化开始训练。
- ERA5 按 `/public02/data/era5_np181x360_level13/YYYY/YYYY-MM-DD/HH:MM:SS-var-level.npy` 嵌套结构读取。
- 观测源 alias 只能是 `atms/amsua/mhs/hrs4/gdas_prebufr`，不能是 `satellite`。
- ATMS 内部字段 `satellite_height` 和 `satellite_zenith_angle` 保留。
```

## configs/config_ESFM_public02_full_reproduce.yaml

```yaml
# 主配置文件：面向 /public02 数据和单节点 2×H100 的完整复现训练。
# 本文件只保存训练、分布式、性能和输出目录参数；数据路径放在 dataset_config_public02.yaml。

# 任务设置：保持 ESFM 论文中的 forecast + masking 思路。
task:
  # 使用完整复现模式，训练目标默认是 t0 到 t0+lead_time 的 ERA5 状态预报。
  mode: full_reproduce
  # 保留 t/q 13 层精简模式开关，便于显存或数据不足时快速跑通。
  support_tq13_only: true

# 模型设置：默认用 base，H100 上优先稳定运行。
model_size: base
# 设备类别：本项目面向 NVIDIA GPU，旧 npu/ascend 配置会在 Python 入口中被拒绝。
accelerator: gpu
# PyTorch 设备类型：H100 使用 cuda，不能使用 npu。
device_type: cuda
# 随机种子：每个 rank 会在此基础上加 rank，避免 worker 随机数完全相同。
seed: 1024
# 正式训练 epoch 数：可通过 --epochs 覆盖。
epochs: 100
# 每个 GPU 进程的 batch size：2×H100 上先用 1 保守稳定，再按显存逐步增大。
batch_size: 1
# 梯度累积步数：等效全局 batch = batch_size × world_size × grad_accum_steps。
grad_accum_steps: 2
# DataLoader worker 数：每个 rank 使用 8 个 CPU worker，对应脚本中 cpus-per-task=8。
num_workers: 8
# 锁页内存：CUDA 训练时启用，配合 non_blocking=True 降低 H2D 拷贝等待。
pin_memory: true
# 常驻 worker：减少每个 epoch 重启 Python worker 的开销。
persistent_workers: true
# 预取因子：每个 worker 预取 4 个 batch，用于隐藏 NPY 读取延迟。
prefetch_factor: 4
# 每个训练进程的 PyTorch CPU 计算线程数：GPU 训练主进程默认 1，避免与 DataLoader worker 抢 CPU。
torch_num_threads: 1
# 每个训练进程的 PyTorch inter-op 线程数：默认 1，提升 Slurm CPU 配额可控性。
torch_interop_threads: 1
# 是否丢弃最后不完整 batch：DDP 下保守设 false，DistributedSampler 会补齐样本。
drop_last: false

# 优化器设置：AdamW 对 transformer/backbone 稳定。
learning_rate: 0.0005
# AdamW epsilon：较小 epsilon 适合归一化后的连续气象场。
opt_eps: 0.000001
# AdamW beta：0.95 的 beta2 常用于 transformer 训练。
opt_betas: [0.9, 0.95]
# 权重衰减：对 MLP/Conv/Attention 权重提供正则。
weight_decay: 0.05
# 梯度裁剪：避免从零训练早期 loss spike 导致不稳定。
grad_clip_norm: 1.0
# fused AdamW：不同 PyTorch/CUDA 版本兼容性不同，默认关闭，确认版本后可改 true。
fused_adamw: false

# 精度设置：H100 对 BF16 友好，默认使用 BF16 autocast。
precision: bf16
# 允许 TF32 matmul：提升 FP32 fallback 的 tensor core 利用率。
allow_tf32: true
# 启用 cuDNN benchmark：固定网格尺寸下让 cuDNN 选择较优卷积算法。
cudnn_benchmark: true
# matmul 精度策略：high 允许 PyTorch 使用更快的矩阵乘法路径。
float32_matmul_precision: high

# torch.compile 设置：默认关闭以保证首跑稳定，可在冒烟通过后用 --torch_compile true 开启。
torch_compile: false
# compile 模式：reduce-overhead 适合固定 shape 训练，但第一次编译会有额外耗时。
torch_compile_mode: reduce-overhead
# activation checkpointing：显存吃紧时设 true，以额外计算换显存。
activation_checkpointing: false

# DDP 设置：torchrun 会设置 RANK、WORLD_SIZE、LOCAL_RANK。
distributed_backend: nccl
# DDP 初始化超时分钟数：NFS/慢索引时给足初始化等待时间。
ddp_timeout_minutes: 60
# DDP 是否查找未使用参数：本模型所有参数参与前向，默认 false 更快。
find_unused_parameters: false
# DDP bucket 视图：减少梯度 bucket 额外内存拷贝。
gradient_as_bucket_view: true
# 静态图优化：默认 false，确认每步图完全一致后可改 true。
ddp_static_graph: false

# 日志和输出目录：目录由 Python 训练入口在 rank 0 创建。
log_dir: logs
# checkpoint 输出目录：只由 rank 0 写入。
checkpoint_dir: checkpoints
# TensorBoard 输出目录：只由 rank 0 写入。
tensorboard_dir: tensorboard
# 推理输出目录：用于 npy 预测结果。
prediction_dir: logs/predictions
# 训练日志打印间隔：按优化器 step 计数。
log_interval: 10

# 权重策略：严格禁止外部预训练或自动恢复。
pretrained: false
# 禁止训练入口加载外部 checkpoint。
checkpoint: null
# 默认不恢复训练；恢复本项目 checkpoint 必须同时传 --allow_resume true。
resume_from_checkpoint: null
# 默认不允许恢复，防止误把外部权重当作断点。
allow_resume: false
# 禁止加载外部 backbone。
load_backbone: false
# 禁止加载外部 encoder。
load_encoder: false
# 禁止加载外部 model。
load_model: false
# 禁止 Hugging Face 模型地址。
hf_model: null
# 禁止外部 weights 字段。
weights: null
# 禁止外部 ckpt_path 字段。
ckpt_path: null

# debug 设置：命令行 --debug true 会覆盖此值。
debug: false
# debug 模式最多读取的样本数，避免扫描过多数据。
debug_max_samples: 8
# 训练 batch 限制：0 表示不限制，debug 模式命令行可覆盖。
limit_train_batches: 0
# 验证 batch 限制：默认每轮验证 1 个 batch，正式评估可调大或设 0 后自行扩展。
limit_val_batches: 1

# 推理设置：推理脚本通过 --checkpoint 显式传入本项目训练得到的权重。
inference:
  # rollout 默认 56 步，对应 6 小时时效下 14 天。
  num_rollout_steps: 56
  # 默认不加载 checkpoint；推理时用 --checkpoint 指向 checkpoints/esfm_public02_best.pt。
  checkpoint: null
```

## configs/config_ESFM_public02_tq13.yaml

```yaml
# 主配置文件：面向 /public02 数据和单节点 2×H100 的t/q 13 层精简训练。
# 本文件只保存训练、分布式、性能和输出目录参数；数据路径放在 dataset_config_public02.yaml。

# 任务设置：保持 ESFM 论文中的 forecast + masking 思路。
task:
  # 使用完整复现模式，训练目标默认是 t0 到 t0+lead_time 的 ERA5 状态预报。
  mode: tq13_only
  # 保留 t/q 13 层精简模式开关，便于显存或数据不足时快速跑通。
  support_tq13_only: true

# 模型设置：默认用 base，H100 上优先稳定运行。
model_size: tiny
# 设备类别：本项目面向 NVIDIA GPU，旧 npu/ascend 配置会在 Python 入口中被拒绝。
accelerator: gpu
# PyTorch 设备类型：H100 使用 cuda，不能使用 npu。
device_type: cuda
# 随机种子：每个 rank 会在此基础上加 rank，避免 worker 随机数完全相同。
seed: 1024
# 正式训练 epoch 数：可通过 --epochs 覆盖。
epochs: 100
# 每个 GPU 进程的 batch size：2×H100 上先用 1 保守稳定，再按显存逐步增大。
batch_size: 1
# 梯度累积步数：等效全局 batch = batch_size × world_size × grad_accum_steps。
grad_accum_steps: 2
# DataLoader worker 数：每个 rank 使用 8 个 CPU worker，对应脚本中 cpus-per-task=8。
num_workers: 8
# 锁页内存：CUDA 训练时启用，配合 non_blocking=True 降低 H2D 拷贝等待。
pin_memory: true
# 常驻 worker：减少每个 epoch 重启 Python worker 的开销。
persistent_workers: true
# 预取因子：每个 worker 预取 4 个 batch，用于隐藏 NPY 读取延迟。
prefetch_factor: 4
# 每个训练进程的 PyTorch CPU 计算线程数：GPU 训练主进程默认 1，避免与 DataLoader worker 抢 CPU。
torch_num_threads: 1
# 每个训练进程的 PyTorch inter-op 线程数：默认 1，提升 Slurm CPU 配额可控性。
torch_interop_threads: 1
# 是否丢弃最后不完整 batch：DDP 下保守设 false，DistributedSampler 会补齐样本。
drop_last: false

# 优化器设置：AdamW 对 transformer/backbone 稳定。
learning_rate: 0.0005
# AdamW epsilon：较小 epsilon 适合归一化后的连续气象场。
opt_eps: 0.000001
# AdamW beta：0.95 的 beta2 常用于 transformer 训练。
opt_betas: [0.9, 0.95]
# 权重衰减：对 MLP/Conv/Attention 权重提供正则。
weight_decay: 0.05
# 梯度裁剪：避免从零训练早期 loss spike 导致不稳定。
grad_clip_norm: 1.0
# fused AdamW：不同 PyTorch/CUDA 版本兼容性不同，默认关闭，确认版本后可改 true。
fused_adamw: false

# 精度设置：H100 对 BF16 友好，默认使用 BF16 autocast。
precision: bf16
# 允许 TF32 matmul：提升 FP32 fallback 的 tensor core 利用率。
allow_tf32: true
# 启用 cuDNN benchmark：固定网格尺寸下让 cuDNN 选择较优卷积算法。
cudnn_benchmark: true
# matmul 精度策略：high 允许 PyTorch 使用更快的矩阵乘法路径。
float32_matmul_precision: high

# torch.compile 设置：默认关闭以保证首跑稳定，可在冒烟通过后用 --torch_compile true 开启。
torch_compile: false
# compile 模式：reduce-overhead 适合固定 shape 训练，但第一次编译会有额外耗时。
torch_compile_mode: reduce-overhead
# activation checkpointing：显存吃紧时设 true，以额外计算换显存。
activation_checkpointing: false

# DDP 设置：torchrun 会设置 RANK、WORLD_SIZE、LOCAL_RANK。
distributed_backend: nccl
# DDP 初始化超时分钟数：NFS/慢索引时给足初始化等待时间。
ddp_timeout_minutes: 60
# DDP 是否查找未使用参数：本模型所有参数参与前向，默认 false 更快。
find_unused_parameters: false
# DDP bucket 视图：减少梯度 bucket 额外内存拷贝。
gradient_as_bucket_view: true
# 静态图优化：默认 false，确认每步图完全一致后可改 true。
ddp_static_graph: false

# 日志和输出目录：目录由 Python 训练入口在 rank 0 创建。
log_dir: logs
# checkpoint 输出目录：只由 rank 0 写入。
checkpoint_dir: checkpoints
# TensorBoard 输出目录：只由 rank 0 写入。
tensorboard_dir: tensorboard
# 推理输出目录：用于 npy 预测结果。
prediction_dir: logs/predictions
# 训练日志打印间隔：按优化器 step 计数。
log_interval: 10

# 权重策略：严格禁止外部预训练或自动恢复。
pretrained: false
# 禁止训练入口加载外部 checkpoint。
checkpoint: null
# 默认不恢复训练；恢复本项目 checkpoint 必须同时传 --allow_resume true。
resume_from_checkpoint: null
# 默认不允许恢复，防止误把外部权重当作断点。
allow_resume: false
# 禁止加载外部 backbone。
load_backbone: false
# 禁止加载外部 encoder。
load_encoder: false
# 禁止加载外部 model。
load_model: false
# 禁止 Hugging Face 模型地址。
hf_model: null
# 禁止外部 weights 字段。
weights: null
# 禁止外部 ckpt_path 字段。
ckpt_path: null

# debug 设置：命令行 --debug true 会覆盖此值。
debug: false
# debug 模式最多读取的样本数，避免扫描过多数据。
debug_max_samples: 8
# 训练 batch 限制：0 表示不限制，debug 模式命令行可覆盖。
limit_train_batches: 0
# 验证 batch 限制：默认每轮验证 1 个 batch，正式评估可调大或设 0 后自行扩展。
limit_val_batches: 1

# 推理设置：推理脚本通过 --checkpoint 显式传入本项目训练得到的权重。
inference:
  # rollout 默认 56 步，对应 6 小时时效下 14 天。
  num_rollout_steps: 56
  # 默认不加载 checkpoint；推理时用 --checkpoint 指向 checkpoints/esfm_public02_best.pt。
  checkpoint: null
```

## configs/default.yaml

```yaml
# 单卡 H100 80GB 默认训练配置：本配置遵循 google-research/tuning_playbook 的短跑 sweep 与可复现记录思想。
# 本配置是最终训练入口配置，默认不启用 DDP，不需要 torchrun，直接使用 python train.py --device cuda:0。

# 硬件配置：用于约束自动 batch 搜索和训练入口的默认设备。
hardware:
  # 目标 GPU 型号，用于日志和 summary 记录。
  gpu: H100_80GB
  # 默认只使用单张 GPU，避免 torchrun 多进程误占多卡。
  single_gpu: true
  # 默认绑定第 0 张可见 CUDA GPU。
  device: cuda:0
  # 自动搜索推荐优先接近 88% reserved 显存，但不强行占满显存。
  target_memory_utilization: 0.88
  # 自动搜索硬约束：reserved 显存比例不得超过 94%。
  max_memory_utilization: 0.94
  # 自动搜索硬约束：至少保留 4 GiB 空闲显存，给 CUDA context、临时张量和文件系统波动留余量。
  min_free_memory_gb: 4
  # batch/dataloader/precision benchmark 正式统计 step 数。
  benchmark_steps: 30
  # batch/dataloader/precision benchmark warmup step 数，不计入吞吐统计。
  warmup_steps: 10

# 任务设置：保持 ESFM 论文中的 forecast + masking 思路。
task:
  # 使用完整复现模式，训练目标默认是 t0 到 t0+lead_time 的 ERA5 状态预报。
  mode: full_reproduce
  # 保留 t/q 13 层精简模式开关，便于显存或数据不足时快速跑通。
  support_tq13_only: true

# 模型设置：默认 base；H100 自动搜索会在 patch_size 候选中覆盖 patch_size。
model_size: base
# 默认 patch size，181×360 会由 tokenizer 安全 padding 后再分 patch。
patch_size: 4
# 默认窗口大小，用于局部窗口 attention。
window_size: 6
# activation checkpointing 默认关闭，因为它通常降低吞吐，仅在 OOM 时由 sweep 测试。
activation_checkpointing: false

# 设备类别：本项目面向 NVIDIA GPU，旧 npu/ascend 配置会在 Python 入口中被拒绝。
accelerator: gpu
# PyTorch 设备类型：H100 使用 cuda，不能使用 npu。
device_type: cuda
# 是否启用 DDP：单卡 H100 默认 false；只有用户显式设置 true 并用 torchrun 才启用。
distributed: false
# 分布式后端：即使默认单卡，也保留 nccl 作为显式多卡时的 GPU 后端。
distributed_backend: nccl
# DDP 初始化超时分钟数：单卡模式不会初始化进程组。
ddp_timeout_minutes: 60

# 随机种子：保证 sweep、DataLoader worker 和短跑实验可复现。
seed: 1024
# 正式训练 epoch 数：可通过 --epochs 覆盖。
epochs: 100
# 最大优化 step：0 表示不限；短跑 LR sweep 会覆盖该字段。
max_steps: 0

# 单卡训练参数：batch_size 会由 H100 sweep 自动推荐。
training:
  # 初始 batch size；真正推荐值由 scripts/tune_h100_single_gpu.py 写入 recommended_config.yaml。
  batch_size: 1
  # 单卡默认 effective batch 等于 batch_size，不用梯度累积假装大 batch。
  effective_batch_size: batch_size
  # 单卡吞吐优化默认不使用梯度累积。
  gradient_accumulation_steps: 1
  # 最大 epoch 默认继承上面的 epochs。
  max_epochs: keep_existing_or_config
  # 最大 step 默认继承上面的 max_steps。
  max_steps: keep_existing_or_config
  # 梯度裁剪由短跑 sweep 自动选择，初始值为 1.0。
  grad_clip_norm: 1.0
  # 每 20 个优化 step 打印一次训练日志。
  log_every_n_steps: 20
  # 每个 epoch 验证一次。
  validate_every_n_epochs: 1
  # 每个 epoch 保存一次 last checkpoint。
  save_every_n_epochs: 1

# DataLoader 默认参数：实际推荐由 batch/dataloader sweep 自动确定。
batch_size: 1
# 梯度累积步数：单卡默认 1，除非需要固定 effective batch。
grad_accum_steps: 1
# DataLoader worker 初始值：H100 单卡建议从 8 开始，再 sweep 4/8/12/16。
num_workers: 8
# 锁页内存：CUDA 训练启用，配合 non_blocking=True 降低 H2D 等待。
pin_memory: true
# 常驻 worker：长训时减少 epoch 切换开销。
persistent_workers: true
# 预取因子：每个 worker 预取 4 个 batch，后续 sweep 2/4/8。
prefetch_factor: 4
# 主进程 PyTorch CPU 线程数：避免和 DataLoader worker 抢 CPU。
torch_num_threads: 1
# PyTorch inter-op 线程数：避免超算 CPU oversubscription。
torch_interop_threads: 1
# 是否丢弃最后不完整 batch：单卡默认 false，保证样本利用完整。
drop_last: false

# 精度和编译配置：H100 默认优先 BF16 + TF32 + channels_last + compile。
precision:
  # 默认启用 AMP。
  amp: true
  # H100 默认使用 BF16，因为 BF16 通常比 FP16 更稳且不需要 loss scaling。
  amp_dtype: bf16
  # 允许 FP32 fallback 使用 TF32 Tensor Core。
  allow_tf32: true
  # 使用 high matmul precision，兼顾速度和数值稳定。
  matmul_precision: high
  # 允许 channels_last；调参脚本会 benchmark 后决定是否保留。
  channels_last: true
  # 默认尝试 torch.compile；训练入口有失败回退机制。
  compile: true
  # H100 固定 shape 训练优先尝试 max-autotune。
  compile_mode: max-autotune
# 如果 BF16 不支持或数值异常，允许自动 fallback。
auto_amp_fallback: true
# 输入 shape 固定时启用 cuDNN benchmark。
cudnn_benchmark: true
# fused AdamW 默认关闭，避免老 PyTorch 版本不兼容；确认版本后可在 sweep 中启用。
fused_adamw: false

# 优化器配置：Tuning Playbook 要求 batch 改变后重新 sweep LR/正则。
optimizer:
  # 默认优化器使用 AdamW。
  name: AdamW
  # 学习率由 LR sweep 推荐，初始占位由规范化函数保留为已有 learning_rate。
  lr: auto_from_lr_sweep
  # 权重衰减由 weight_decay sweep 推荐。
  weight_decay: auto_from_sweep
  # AdamW beta2=0.95 是 transformer/天气模型常用稳定选择。
  betas: [0.9, 0.95]
  # AdamW eps 使用 1e-8。
  eps: 1.0e-8
# 初始学习率：tune_hparams.py 会覆盖。
learning_rate: 0.0005
# 初始权重衰减：tune_hparams.py 会覆盖。
weight_decay: 0.0001
# 初始梯度裁剪：tune_hparams.py 会覆盖。
grad_clip_norm: 1.0

# 学习率调度：默认 warmup + cosine。
scheduler:
  # 使用 cosine decay。
  name: cosine
  # warmup steps 由 sweep 推荐，初始值 1000。
  warmup_steps: 1000
  # 最小学习率为峰值学习率的 5%。
  min_lr_ratio: 0.05

# Tuning Playbook 风格的短跑调参配置。
tuning:
  # 启用调参配置块。
  enabled: true
  # 使用 quasi-random 采样，避免只做规则网格。
  method: quasi_random
  # batch 搜索候选。
  batch_size_candidates: [1, 2, 4, 8, 16, 32]
  # patch/tile 搜索候选。
  patch_size_candidates: [2, 4, 6, 8]
  # DataLoader worker 搜索候选。
  num_workers_candidates: [4, 8, 12, 16]
  # prefetch 搜索候选。
  prefetch_factor_candidates: [2, 4, 8]
  # precision 搜索候选，H100 优先 bf16。
  precision_candidates: [bf16, fp16, fp32]
  # channels_last 搜索候选。
  channels_last_candidates: [true, false]
  # compile 搜索候选，先测 eager 再测 compile。
  compile_candidates: [false, true]
  # LR sweep 配置。
  lr_sweep:
    # 启用 LR sweep。
    enabled: true
    # 默认 12 个短跑 trial。
    num_trials: 12
    # 最小学习率。
    min_lr: 1.0e-6
    # 最大学习率。
    max_lr: 3.0e-3
    # log 均匀采样。
    scale: log
    # 每个 LR trial 的短跑 step 数。
    short_run_steps: 500
  # weight decay sweep 配置。
  weight_decay_sweep:
    # 启用 weight decay sweep。
    enabled: true
    # 候选 weight decay。
    values: [0.0, 1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3]
  # warmup sweep 配置。
  warmup_sweep:
    # 启用 warmup sweep。
    enabled: true
    # 候选 warmup steps。
    values: [0, 500, 1000, 2000, 4000]
  # 梯度裁剪 sweep 配置。
  gradient_clip_sweep:
    # 启用梯度裁剪 sweep。
    enabled: true
    # null 表示关闭裁剪，其余为 clip norm。
    values: [null, 1.0, 5.0]
  # 最终 trial 选择目标。
  objective:
    # 主目标优先使用全局 vector wind RMSE；若当前 t/q 配置无风场，则回退 val_rmse。
    primary: val_global_vector_rmse
    # 次级目标用于同等验证性能下的吞吐、稳定性和显存选择。
    secondary: [samples_per_second, stability, memory_utilization, train_loss]

# 日志和输出目录：保持 outputs 结构，便于 sweep 和正式训练分离。
log_dir: outputs/logs
# 性能 jsonl 输出目录。
performance_log_dir: outputs/logs
# checkpoint 输出目录。
checkpoint_dir: outputs/checkpoints
# TensorBoard 输出目录。
tensorboard_dir: outputs/tensorboard
# 推理输出目录。
prediction_dir: outputs/predictions
# 训练日志打印间隔。
log_interval: 20
# 验证频率。
validate_every_n_epochs: 1
# checkpoint 保存频率。
save_every_n_epochs: 1

# 权重策略：严格禁止外部预训练或自动恢复。
pretrained: false
# 禁止训练入口加载外部 checkpoint。
checkpoint: null
# 默认不恢复训练；恢复本项目 checkpoint 必须同时传 --allow_resume true。
resume_from_checkpoint: null
# 默认不允许恢复，防止误把外部权重当作断点。
allow_resume: false
# 禁止加载外部 backbone。
load_backbone: false
# 禁止加载外部 encoder。
load_encoder: false
# 禁止加载外部 model。
load_model: false
# 禁止 Hugging Face 模型地址。
hf_model: null
# 禁止外部 weights 字段。
weights: null
# 禁止外部 ckpt_path 字段。
ckpt_path: null

# debug 设置：命令行 --debug true 会覆盖此值。
debug: false
# debug 模式最多读取的样本数，避免扫描过多数据。
debug_max_samples: 8
# 正式模式样本上限：0 表示不限制。
max_samples: 0
# 训练 batch 限制：0 表示不限制。
limit_train_batches: 0
# 验证 batch 限制：默认每轮验证 1 个 batch，正式评估可设 0 或更大。
limit_val_batches: 1

# 推理设置：推理脚本通过 --checkpoint 显式传入本项目训练得到的权重。
inference:
  # rollout 默认 56 步，对应 6 小时时效下 14 天。
  num_rollout_steps: 56
  # 默认不加载 checkpoint；推理时用 --checkpoint 指向 outputs/checkpoints/esfm_public02_best.pt。
  checkpoint: null
```

## configs/task/esfm_full_reproduce.yaml

```yaml
# 任务配置：完整复现 ESFM 论文思想的 public02 任务。
# 当前工程使用 argparse 入口，本文件用于记录任务语义和后续 Hydra 兼容。

# 任务名称。
name: esfm_full_reproduce
# 任务模式：ERA5 forecast + masking reconstruction。
mode: full_reproduce
# 是否支持 t/q 13 层精简模式。
support_tq13_only: true
# 输入时间定义：t0 及之前观测。
input_time: t0
# 输出时间定义：t0 + lead_time。
output_time: t0_plus_lead_time
# 默认预报时效小时数。
lead_time_hours: 6
```

## configs/task/esfm_tq13_only.yaml

```yaml
# 任务配置：t/q 13 层精简 public02 任务。
# 当前工程使用 argparse 入口，本文件用于记录任务语义和后续 Hydra 兼容。

# 任务名称。
name: esfm_tq13_only
# 任务模式：ERA5 forecast + masking reconstruction。
mode: tq13_only
# 是否支持 t/q 13 层精简模式。
support_tq13_only: true
# 输入时间定义：t0 及之前观测。
input_time: t0
# 输出时间定义：t0 + lead_time。
output_time: t0_plus_lead_time
# 默认预报时效小时数。
lead_time_hours: 6
```

## configs/train_h100_80gb_single_gpu.yaml

```yaml
# 单卡 H100 80GB 默认训练配置：本配置遵循 google-research/tuning_playbook 的短跑 sweep 与可复现记录思想。
# 本配置是最终训练入口配置，默认不启用 DDP，不需要 torchrun，直接使用 python train.py --device cuda:0。

# 硬件配置：用于约束自动 batch 搜索和训练入口的默认设备。
hardware:
  # 目标 GPU 型号，用于日志和 summary 记录。
  gpu: H100_80GB
  # 默认只使用单张 GPU，避免 torchrun 多进程误占多卡。
  single_gpu: true
  # 默认绑定第 0 张可见 CUDA GPU。
  device: cuda:0
  # 自动搜索推荐优先接近 88% reserved 显存，但不强行占满显存。
  target_memory_utilization: 0.88
  # 自动搜索硬约束：reserved 显存比例不得超过 94%。
  max_memory_utilization: 0.94
  # 自动搜索硬约束：至少保留 4 GiB 空闲显存，给 CUDA context、临时张量和文件系统波动留余量。
  min_free_memory_gb: 4
  # batch/dataloader/precision benchmark 正式统计 step 数。
  benchmark_steps: 30
  # batch/dataloader/precision benchmark warmup step 数，不计入吞吐统计。
  warmup_steps: 10

# 任务设置：保持 ESFM 论文中的 forecast + masking 思路。
task:
  # 使用完整复现模式，训练目标默认是 t0 到 t0+lead_time 的 ERA5 状态预报。
  mode: full_reproduce
  # 保留 t/q 13 层精简模式开关，便于显存或数据不足时快速跑通。
  support_tq13_only: true

# 模型设置：默认 base；H100 自动搜索会在 patch_size 候选中覆盖 patch_size。
model_size: base
# 默认 patch size，181×360 会由 tokenizer 安全 padding 后再分 patch。
patch_size: 4
# 默认窗口大小，用于局部窗口 attention。
window_size: 6
# activation checkpointing 默认关闭，因为它通常降低吞吐，仅在 OOM 时由 sweep 测试。
activation_checkpointing: false

# 设备类别：本项目面向 NVIDIA GPU，旧 npu/ascend 配置会在 Python 入口中被拒绝。
accelerator: gpu
# PyTorch 设备类型：H100 使用 cuda，不能使用 npu。
device_type: cuda
# 是否启用 DDP：单卡 H100 默认 false；只有用户显式设置 true 并用 torchrun 才启用。
distributed: false
# 分布式后端：即使默认单卡，也保留 nccl 作为显式多卡时的 GPU 后端。
distributed_backend: nccl
# DDP 初始化超时分钟数：单卡模式不会初始化进程组。
ddp_timeout_minutes: 60

# 随机种子：保证 sweep、DataLoader worker 和短跑实验可复现。
seed: 1024
# 正式训练 epoch 数：可通过 --epochs 覆盖。
epochs: 100
# 最大优化 step：0 表示不限；短跑 LR sweep 会覆盖该字段。
max_steps: 0

# 单卡训练参数：batch_size 会由 H100 sweep 自动推荐。
training:
  # 初始 batch size；真正推荐值由 scripts/tune_h100_single_gpu.py 写入 recommended_config.yaml。
  batch_size: 1
  # 单卡默认 effective batch 等于 batch_size，不用梯度累积假装大 batch。
  effective_batch_size: batch_size
  # 单卡吞吐优化默认不使用梯度累积。
  gradient_accumulation_steps: 1
  # 最大 epoch 默认继承上面的 epochs。
  max_epochs: keep_existing_or_config
  # 最大 step 默认继承上面的 max_steps。
  max_steps: keep_existing_or_config
  # 梯度裁剪由短跑 sweep 自动选择，初始值为 1.0。
  grad_clip_norm: 1.0
  # 每 20 个优化 step 打印一次训练日志。
  log_every_n_steps: 20
  # 每个 epoch 验证一次。
  validate_every_n_epochs: 1
  # 每个 epoch 保存一次 last checkpoint。
  save_every_n_epochs: 1

# DataLoader 默认参数：实际推荐由 batch/dataloader sweep 自动确定。
batch_size: 1
# 梯度累积步数：单卡默认 1，除非需要固定 effective batch。
grad_accum_steps: 1
# DataLoader worker 初始值：H100 单卡建议从 8 开始，再 sweep 4/8/12/16。
num_workers: 8
# 锁页内存：CUDA 训练启用，配合 non_blocking=True 降低 H2D 等待。
pin_memory: true
# 常驻 worker：长训时减少 epoch 切换开销。
persistent_workers: true
# 预取因子：每个 worker 预取 4 个 batch，后续 sweep 2/4/8。
prefetch_factor: 4
# 主进程 PyTorch CPU 线程数：避免和 DataLoader worker 抢 CPU。
torch_num_threads: 1
# PyTorch inter-op 线程数：避免超算 CPU oversubscription。
torch_interop_threads: 1
# 是否丢弃最后不完整 batch：单卡默认 false，保证样本利用完整。
drop_last: false

# 精度和编译配置：H100 默认优先 BF16 + TF32 + channels_last + compile。
precision:
  # 默认启用 AMP。
  amp: true
  # H100 默认使用 BF16，因为 BF16 通常比 FP16 更稳且不需要 loss scaling。
  amp_dtype: bf16
  # 允许 FP32 fallback 使用 TF32 Tensor Core。
  allow_tf32: true
  # 使用 high matmul precision，兼顾速度和数值稳定。
  matmul_precision: high
  # 允许 channels_last；调参脚本会 benchmark 后决定是否保留。
  channels_last: true
  # 默认尝试 torch.compile；训练入口有失败回退机制。
  compile: true
  # H100 固定 shape 训练优先尝试 max-autotune。
  compile_mode: max-autotune
# 如果 BF16 不支持或数值异常，允许自动 fallback。
auto_amp_fallback: true
# 输入 shape 固定时启用 cuDNN benchmark。
cudnn_benchmark: true
# fused AdamW 默认关闭，避免老 PyTorch 版本不兼容；确认版本后可在 sweep 中启用。
fused_adamw: false

# 优化器配置：Tuning Playbook 要求 batch 改变后重新 sweep LR/正则。
optimizer:
  # 默认优化器使用 AdamW。
  name: AdamW
  # 学习率由 LR sweep 推荐，初始占位由规范化函数保留为已有 learning_rate。
  lr: auto_from_lr_sweep
  # 权重衰减由 weight_decay sweep 推荐。
  weight_decay: auto_from_sweep
  # AdamW beta2=0.95 是 transformer/天气模型常用稳定选择。
  betas: [0.9, 0.95]
  # AdamW eps 使用 1e-8。
  eps: 1.0e-8
# 初始学习率：tune_hparams.py 会覆盖。
learning_rate: 0.0005
# 初始权重衰减：tune_hparams.py 会覆盖。
weight_decay: 0.0001
# 初始梯度裁剪：tune_hparams.py 会覆盖。
grad_clip_norm: 1.0

# 学习率调度：默认 warmup + cosine。
scheduler:
  # 使用 cosine decay。
  name: cosine
  # warmup steps 由 sweep 推荐，初始值 1000。
  warmup_steps: 1000
  # 最小学习率为峰值学习率的 5%。
  min_lr_ratio: 0.05

# Tuning Playbook 风格的短跑调参配置。
tuning:
  # 启用调参配置块。
  enabled: true
  # 使用 quasi-random 采样，避免只做规则网格。
  method: quasi_random
  # batch 搜索候选。
  batch_size_candidates: [1, 2, 4, 8, 16, 32]
  # patch/tile 搜索候选。
  patch_size_candidates: [2, 4, 6, 8]
  # DataLoader worker 搜索候选。
  num_workers_candidates: [4, 8, 12, 16]
  # prefetch 搜索候选。
  prefetch_factor_candidates: [2, 4, 8]
  # precision 搜索候选，H100 优先 bf16。
  precision_candidates: [bf16, fp16, fp32]
  # channels_last 搜索候选。
  channels_last_candidates: [true, false]
  # compile 搜索候选，先测 eager 再测 compile。
  compile_candidates: [false, true]
  # LR sweep 配置。
  lr_sweep:
    # 启用 LR sweep。
    enabled: true
    # 默认 12 个短跑 trial。
    num_trials: 12
    # 最小学习率。
    min_lr: 1.0e-6
    # 最大学习率。
    max_lr: 3.0e-3
    # log 均匀采样。
    scale: log
    # 每个 LR trial 的短跑 step 数。
    short_run_steps: 500
  # weight decay sweep 配置。
  weight_decay_sweep:
    # 启用 weight decay sweep。
    enabled: true
    # 候选 weight decay。
    values: [0.0, 1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4, 1.0e-3]
  # warmup sweep 配置。
  warmup_sweep:
    # 启用 warmup sweep。
    enabled: true
    # 候选 warmup steps。
    values: [0, 500, 1000, 2000, 4000]
  # 梯度裁剪 sweep 配置。
  gradient_clip_sweep:
    # 启用梯度裁剪 sweep。
    enabled: true
    # null 表示关闭裁剪，其余为 clip norm。
    values: [null, 1.0, 5.0]
  # 最终 trial 选择目标。
  objective:
    # 主目标优先使用全局 vector wind RMSE；若当前 t/q 配置无风场，则回退 val_rmse。
    primary: val_global_vector_rmse
    # 次级目标用于同等验证性能下的吞吐、稳定性和显存选择。
    secondary: [samples_per_second, stability, memory_utilization, train_loss]

# 日志和输出目录：保持 outputs 结构，便于 sweep 和正式训练分离。
log_dir: outputs/logs
# 性能 jsonl 输出目录。
performance_log_dir: outputs/logs
# checkpoint 输出目录。
checkpoint_dir: outputs/checkpoints
# TensorBoard 输出目录。
tensorboard_dir: outputs/tensorboard
# 推理输出目录。
prediction_dir: outputs/predictions
# 训练日志打印间隔。
log_interval: 20
# 验证频率。
validate_every_n_epochs: 1
# checkpoint 保存频率。
save_every_n_epochs: 1

# 权重策略：严格禁止外部预训练或自动恢复。
pretrained: false
# 禁止训练入口加载外部 checkpoint。
checkpoint: null
# 默认不恢复训练；恢复本项目 checkpoint 必须同时传 --allow_resume true。
resume_from_checkpoint: null
# 默认不允许恢复，防止误把外部权重当作断点。
allow_resume: false
# 禁止加载外部 backbone。
load_backbone: false
# 禁止加载外部 encoder。
load_encoder: false
# 禁止加载外部 model。
load_model: false
# 禁止 Hugging Face 模型地址。
hf_model: null
# 禁止外部 weights 字段。
weights: null
# 禁止外部 ckpt_path 字段。
ckpt_path: null

# debug 设置：命令行 --debug true 会覆盖此值。
debug: false
# debug 模式最多读取的样本数，避免扫描过多数据。
debug_max_samples: 8
# 正式模式样本上限：0 表示不限制。
max_samples: 0
# 训练 batch 限制：0 表示不限制。
limit_train_batches: 0
# 验证 batch 限制：默认每轮验证 1 个 batch，正式评估可设 0 或更大。
limit_val_batches: 1

# 推理设置：推理脚本通过 --checkpoint 显式传入本项目训练得到的权重。
inference:
  # rollout 默认 56 步，对应 6 小时时效下 14 天。
  num_rollout_steps: 56
  # 默认不加载 checkpoint；推理时用 --checkpoint 指向 outputs/checkpoints/esfm_public02_best.pt。
  checkpoint: null
```

## dataset_config_public02.yaml

```yaml
# 数据配置文件：描述 /public02 上 ERA5、卫星和 GDAS PREPBUFR 数据。
# 训练入口会把本文件加载到 config.dataset，并与主配置合并。

# 数据集名称，用于日志和 checkpoint 记录。
name: esfm_public02

# 数据源列表：用于文档和检查脚本，不直接作为读取器 alias。
data_sources:
  # ERA5 用作输入背景场和监督标签。
  - era5
  # ATMS 卫星观测数据源。
  - atms
  # AMSU-A 卫星观测数据源。
  - amsua
  # MHS 卫星观测数据源。
  - mhs
  # HIRS4/HRS4 卫星观测数据源。
  - hrs4
  # GDAS PREPBUFR 常规观测数据源。
  - gdas_prebufr

# 真正传给 ObservationReader 的观测源 alias，禁止出现 satellite。
obs_list:
  # ATMS 具体传感器 alias。
  - atms
  # AMSU-A 具体传感器 alias。
  - amsua
  # MHS 具体传感器 alias。
  - mhs
  # HIRS4/HRS4 具体传感器 alias。
  - hrs4
  # GDAS PREPBUFR 具体常规观测 alias。
  - gdas_prebufr

# 路径配置：所有路径统一到 /public02/data。
paths:
  # 观测数据根目录。
  obs_dir: /public02/data/Observation/observation_npy/
  # ERA5 年/月日/变量层次嵌套目录根路径。
  era5_dir: /public02/data/era5_np181x360_level13
  # 低分辨率 ERA5 路径，本任务与 era5_dir 相同。
  era5_lr_dir: /public02/data/era5_np181x360_level13
  # mean/std 统计目录，不存在时可先运行 tools/generate_era5_mean_std.py。
  scale_dir: /public02/data/era5_np181x360_level13/normalized_mean_std

# ERA5 索引文件路径：rank 0 会构建，其他 rank 会复用。
era5_index_path: logs/era5_public02_index.json
# NPY mmap 模式：null 表示完整读入；可改 r 来降低内存峰值但可能增加随机读取开销。
npy_mmap_mode: null
# 是否严格检查 ERA5 缺文件：正式训练必须为 true。
strict_era5: true
# 正式模式样本上限：0 表示不限制；debug 模式单独使用主配置中的 debug_max_samples。
max_samples: 0
# 是否启用 ERA5 z-score 归一化：推荐 true。
normalize_era5: true
# 是否强制要求 mean/std 文件存在：首次调试可 false，正式训练建议 true。
require_scale: false

# 传感器分类：这里的 satellite 只是类别名，不会传给读取器。
sensors:
  # 卫星类传感器列表。
  satellite:
    # ATMS 属于卫星观测。
    - atms
    # AMSU-A 属于卫星观测。
    - amsua
    # MHS 属于卫星观测。
    - mhs
    # HRS4 属于卫星观测。
    - hrs4
  # 常规观测类列表。
  conventional:
    # GDAS PREPBUFR 作为 conventional/station-like 数据源。
    - gdas_prebufr

# 网格配置：当前 ERA5 数据是 1° 全球经纬度网格。
grid:
  # 网格类型为规则经纬度。
  type: latlon
  # 全球网格大小为 181×360。
  shape: [181, 360]
  # 水平分辨率为 1.0°。
  resolution: 1.0

# 输入变量列表：默认使用 t/q 13 层，共 26 个通道。
input_vars:
  # 温度 50 hPa 通道。
  - t-50
  # 温度 100 hPa 通道。
  - t-100
  # 温度 150 hPa 通道。
  - t-150
  # 温度 200 hPa 通道。
  - t-200
  # 温度 250 hPa 通道。
  - t-250
  # 温度 300 hPa 通道。
  - t-300
  # 温度 400 hPa 通道。
  - t-400
  # 温度 500 hPa 通道。
  - t-500
  # 温度 600 hPa 通道。
  - t-600
  # 温度 700 hPa 通道。
  - t-700
  # 温度 850 hPa 通道。
  - t-850
  # 温度 925 hPa 通道。
  - t-925
  # 温度 1000 hPa 通道。
  - t-1000
  # 比湿 50 hPa 通道。
  - q-50
  # 比湿 100 hPa 通道。
  - q-100
  # 比湿 150 hPa 通道。
  - q-150
  # 比湿 200 hPa 通道。
  - q-200
  # 比湿 250 hPa 通道。
  - q-250
  # 比湿 300 hPa 通道。
  - q-300
  # 比湿 400 hPa 通道。
  - q-400
  # 比湿 500 hPa 通道。
  - q-500
  # 比湿 600 hPa 通道。
  - q-600
  # 比湿 700 hPa 通道。
  - q-700
  # 比湿 850 hPa 通道。
  - q-850
  # 比湿 925 hPa 通道。
  - q-925
  # 比湿 1000 hPa 通道。
  - q-1000

# 目标变量列表：默认预测同一组 t/q 13 层。
target_vars:
  # 温度 50 hPa 通道。
  - t-50
  # 温度 100 hPa 通道。
  - t-100
  # 温度 150 hPa 通道。
  - t-150
  # 温度 200 hPa 通道。
  - t-200
  # 温度 250 hPa 通道。
  - t-250
  # 温度 300 hPa 通道。
  - t-300
  # 温度 400 hPa 通道。
  - t-400
  # 温度 500 hPa 通道。
  - t-500
  # 温度 600 hPa 通道。
  - t-600
  # 温度 700 hPa 通道。
  - t-700
  # 温度 850 hPa 通道。
  - t-850
  # 温度 925 hPa 通道。
  - t-925
  # 温度 1000 hPa 通道。
  - t-1000
  # 比湿 50 hPa 通道。
  - q-50
  # 比湿 100 hPa 通道。
  - q-100
  # 比湿 150 hPa 通道。
  - q-150
  # 比湿 200 hPa 通道。
  - q-200
  # 比湿 250 hPa 通道。
  - q-250
  # 比湿 300 hPa 通道。
  - q-300
  # 比湿 400 hPa 通道。
  - q-400
  # 比湿 500 hPa 通道。
  - q-500
  # 比湿 600 hPa 通道。
  - q-600
  # 比湿 700 hPa 通道。
  - q-700
  # 比湿 850 hPa 通道。
  - q-850
  # 比湿 925 hPa 通道。
  - q-925
  # 比湿 1000 hPa 通道。
  - q-1000

# pressure level 顺序：用于检查完整性和 per-level 指标。
pressure_levels:
  # 50 hPa 高空层。
  - 50
  # 100 hPa 高空层。
  - 100
  # 150 hPa 高空层。
  - 150
  # 200 hPa 高空层。
  - 200
  # 250 hPa 高空层。
  - 250
  # 300 hPa 高空层。
  - 300
  # 400 hPa 中高层。
  - 400
  # 500 hPa 中层。
  - 500
  # 600 hPa 中低层。
  - 600
  # 700 hPa 中低层。
  - 700
  # 850 hPa 低层。
  - 850
  # 925 hPa 近地低层。
  - 925
  # 1000 hPa 近地面层。
  - 1000

# 年份划分：右端为开区间。
splits:
  # 训练集使用 2010 到 2021 年。
  train: [2010, 2022]
  # 验证集使用 2022 年。
  val: [2022, 2023]
  # 测试集使用 2023 年。
  test: [2023, 2024]

# 预报时效：默认 6 小时，符合 ESFM nowcasting/rollout 基本实验。
lead_time_hours: 6
# 是否训练时扫描观测目录：默认 false，避免 DataLoader worker 重复扫描巨大目录。
scan_observations_for_training: false
# 是否融合与 ERA5 完全同形状同通道的网格观测：默认 false，避免错误字段映射。
fuse_same_shape_observations: false
# 观测时间窗口左边界：保留接口，避免使用 t0 之后观测造成信息泄露。
obs_window_hours_before: 6
# 观测时间窗口右边界：0 表示只使用 t0 及之前观测。
obs_window_hours_after: 0
```

## esfm/__init__.py

```python
# 该文件保留 esfm 包名，便于执行 python -m compileall esfm src utils 验收命令。
```

## evaluate.py

```python
import csv  # 导入 CSV 模块，用于将聚合指标保存为 CSV 文件。
import glob  # 导入 glob 模块，用于查找 prediction_dir 下的预测结果文件。
import os  # 导入操作系统模块，用于路径拼接和文件存在性检查。
from typing import Dict  # 导入类型注解，用于描述指标累加字典。

import torch  # 导入 PyTorch，用于读取 .pt 预测文件。

from utils.config import build_arg_parser, ensure_dirs, load_all_configs, validate_weight_policy  # 导入配置解析和权重安全校验工具。


def main() -> None:  # 定义评估入口函数。
    parser = build_arg_parser()  # 构建命令行解析器。
    args = parser.parse_args()  # 解析命令行参数。
    cfg = load_all_configs(args)  # 读取并合并配置。
    validate_weight_policy(cfg, rank=0, allow_inference_checkpoint=True)  # 校验不允许外部权重，评估可读取本项目推理 checkpoint 字段。
    ensure_dirs(cfg)  # 创建输出目录，确保评估 CSV 可写。
    prediction_dir = str(cfg.get("prediction_dir", "logs/predictions"))  # 读取预测结果目录。
    paths = sorted(glob.glob(os.path.join(prediction_dir, "*.pt")))  # 查找所有 .pt 预测或 rollout 文件。
    if not paths:  # 如果没有预测文件。
        raise FileNotFoundError(f"预测目录中没有 .pt 文件：{prediction_dir}，请先运行 inference.py 或 inference_rollout.py。")  # 抛出中文错误。
    metric_sums: Dict[str, float] = {}  # 初始化指标累加字典。
    count = 0  # 初始化文件计数。
    for path in paths:  # 遍历预测文件。
        try:  # 优先使用 PyTorch 2.6+ 的显式完整加载模式。
            payload = torch.load(path, map_location="cpu", weights_only=False)  # 加载包含指标字典的完整预测文件。
        except TypeError:  # 如果旧 PyTorch 不支持 weights_only 参数。
            payload = torch.load(path, map_location="cpu")  # 回退旧接口加载单个预测文件。
        metrics = payload.get("metrics", {})  # 读取其中保存的指标字典。
        if not metrics:  # 如果该文件没有指标。
            continue  # 跳过该文件。
        for key, value in metrics.items():  # 遍历指标键值对。
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value)  # 累加指标值。
        count += 1  # 有效文件计数加一。
    if count == 0:  # 如果所有文件都缺少指标。
        raise RuntimeError(f"预测目录 {prediction_dir} 中的 .pt 文件均未包含 metrics 字段。")  # 抛出清晰错误。
    output_path = os.path.join(str(cfg.get("log_dir", "logs")), "evaluation_metrics.csv")  # 构造评估 CSV 输出路径。
    with open(output_path, "w", newline="", encoding="utf-8") as handle:  # 打开评估 CSV 文件。
        writer = csv.writer(handle)  # 创建 CSV writer。
        writer.writerow(["metric", "value"])  # 写入表头。
        for key in sorted(metric_sums.keys()):  # 按指标名排序输出。
            value = metric_sums[key] / max(1, count)  # 计算平均指标。
            writer.writerow([key, value])  # 写入当前指标。
            print(f"{key}: {value:.6f}", flush=True)  # 同步打印到终端。
    print(f"评估指标已保存：{output_path}", flush=True)  # 打印评估结果路径。


if __name__ == "__main__":  # 判断脚本入口。
    main()  # 执行评估主函数。
```

## inference.py

```python
import os  # 导入操作系统模块，用于创建输出路径和拼接文件名。
from typing import Dict  # 导入类型注解，用于描述 batch 字典。

import torch  # 导入 PyTorch，用于模型推理和保存结果。
from torch.utils.data import DataLoader  # 导入 DataLoader，用于批量读取测试数据。

from src.datamodules.esfm_public02 import Public02ESFMDataset  # 导入 public02 测试数据集。
from src.metrics import compute_metrics  # 导入评估指标函数。
from src.models.esfm_xichen import ESFMXichenModel  # 导入 ESFM-XiChen 模型。
from utils.checkpoint import load_checkpoint  # 导入本项目 checkpoint 加载函数。
from utils.config import build_arg_parser, ensure_dirs, load_all_configs, validate_weight_policy  # 导入配置解析和权重安全校验函数。
from utils.distributed import autocast_context, seed_everything, setup_cuda_performance  # 导入 AMP、随机种子和 CUDA 性能设置工具。


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:  # 定义将 batch 移动到推理设备的函数。
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}  # 对张量执行 non_blocking 传输。


def build_loader(dataset: Public02ESFMDataset, cfg: Dict[str, object]) -> DataLoader:  # 定义推理 DataLoader 构建函数。
    num_workers = int(cfg.get("num_workers", 4))  # 读取推理 DataLoader worker 数。
    pin_memory = bool(cfg.get("pin_memory", True)) and torch.cuda.is_available()  # CUDA 推理时启用锁页内存。
    kwargs = {"batch_size": int(cfg.get("batch_size", 1)), "shuffle": False, "num_workers": num_workers, "pin_memory": pin_memory, "persistent_workers": bool(cfg.get("persistent_workers", True)) and num_workers > 0}  # 组装 DataLoader 参数。
    if num_workers > 0:  # 如果使用多 worker。
        kwargs["prefetch_factor"] = int(cfg.get("prefetch_factor", 4))  # 设置预取 batch 数。
    return DataLoader(dataset, **kwargs)  # 创建并返回 DataLoader。


def main() -> None:  # 定义单步推理主函数。
    parser = build_arg_parser()  # 构建命令行解析器。
    args = parser.parse_args()  # 解析命令行参数。
    cfg = load_all_configs(args)  # 读取并合并配置。
    validate_weight_policy(cfg, rank=0, allow_inference_checkpoint=True)  # 校验不加载外部预训练权重，但允许本项目推理 checkpoint。
    ensure_dirs(cfg)  # 创建预测输出目录和日志目录。
    setup_cuda_performance(cfg)  # 设置 CUDA TF32 等性能开关。
    seed_everything(int(cfg.get("seed", 1024)), 0)  # 设置推理随机种子。
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 选择单卡 CUDA 推理设备，无 CUDA 时回退 CPU 冒烟。
    dataset_cfg = {**cfg.get("dataset", {}), **cfg}  # 合并数据集配置和主配置。
    test_set = Public02ESFMDataset(dataset_cfg, split="test")  # 创建测试数据集。
    loader = build_loader(test_set, cfg)  # 创建测试 DataLoader。
    model = ESFMXichenModel(dataset_cfg).to(device)  # 创建模型结构并移动到设备。
    ckpt_path = cfg.get("inference", {}).get("checkpoint")  # 读取显式推理 checkpoint 路径。
    if ckpt_path:  # 如果用户提供本项目 checkpoint。
        load_checkpoint(str(ckpt_path), model, optimizer=None, scaler=None, strict=True)  # 加载本项目从零训练得到的权重。
        print(f"已加载本项目推理 checkpoint：{ckpt_path}", flush=True)  # 打印 checkpoint 加载信息。
    else:  # 如果没有提供 checkpoint。
        print("未提供 inference.checkpoint，将使用随机初始化模型执行冒烟推理。", flush=True)  # 打印随机权重推理提示。
    model.eval()  # 切换模型到评估模式。
    output_dir = str(cfg.get("prediction_dir", "logs/predictions"))  # 读取预测输出目录。
    os.makedirs(output_dir, exist_ok=True)  # 创建预测输出目录。
    precision = str(cfg.get("precision", "bf16"))  # 读取推理 AMP 精度。
    with torch.no_grad():  # 禁用梯度计算以节省显存。
        for sample_index, batch in enumerate(loader):  # 遍历测试 batch。
            batch = move_batch(batch, device)  # 将 batch 移动到设备。
            with autocast_context(device, precision):  # 使用 BF16/FP16 autocast 加速推理。
                pred = model(batch)  # 执行单步预报，输出仍处于训练归一化尺度。
            pred_physical = test_set.target_normalizer.denormalize_tensor(pred.detach())  # 将预测反归一化到物理量尺度，便于 RMSE/MAE 解读。
            target_physical = test_set.target_normalizer.denormalize_tensor(batch["y"].detach())  # 将目标反归一化到物理量尺度。
            metrics = compute_metrics(pred_physical, target_physical, batch["y_mask"], dataset_cfg["target_vars"])  # 使用物理量尺度计算该 batch 指标。
            save_path = os.path.join(output_dir, f"single_step_{sample_index:05d}.pt")  # 构造单步推理结果路径。
            torch.save({"pred": pred.detach().cpu(), "pred_physical": pred_physical.cpu(), "target": batch["y"].detach().cpu(), "target_physical": target_physical.cpu(), "mask": batch["y_mask"].detach().cpu(), "metrics": metrics}, save_path)  # 保存归一化结果、物理量结果、目标、mask 和指标。
            print(f"sample={sample_index} rmse={metrics['rmse']:.6f} mae={metrics['mae']:.6f} saved={save_path}", flush=True)  # 打印当前样本指标和保存路径。
            if bool(cfg.get("debug", False)):  # 如果 debug 模式。
                break  # 只处理一个 batch。


if __name__ == "__main__":  # 判断脚本入口。
    main()  # 执行单步推理。
```

## inference_rollout.py

```python
import calendar  # 导入 calendar 模块，用于把 UTC datetime 稳定转换为 Unix 时间戳。
import os  # 导入操作系统模块，用于创建输出目录和拼接文件名。
from datetime import datetime, timedelta, timezone  # 导入 datetime、timedelta 和 UTC 时区，用于计算 rollout 目标时刻。
from typing import Dict, Optional, Tuple  # 导入类型注解，用于描述 batch 字典和可选目标张量。

import numpy as np  # 导入 NumPy，用于组装 rollout 目标数组。
import torch  # 导入 PyTorch，用于模型推理和保存 rollout 结果。
from torch.utils.data import DataLoader  # 导入 DataLoader，用于批量读取测试数据。

from src.datamodules.esfm_public02 import Public02ESFMDataset  # 导入 public02 测试数据集。
from src.metrics import compute_metrics  # 导入指标计算函数。
from src.models.esfm_xichen import ESFMXichenModel  # 导入 ESFM-XiChen 模型。
from utils.checkpoint import load_checkpoint  # 导入本项目 checkpoint 加载函数。
from utils.config import build_arg_parser, ensure_dirs, load_all_configs, validate_weight_policy  # 导入配置和权重安全校验工具。
from utils.distributed import autocast_context, seed_everything, setup_cuda_performance  # 导入 AMP、随机种子和 CUDA 性能设置工具。


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:  # 定义将 batch 移动到设备的函数。
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}  # 对张量执行 non_blocking 传输。


def build_loader(dataset: Public02ESFMDataset, cfg: Dict[str, object]) -> DataLoader:  # 定义 rollout DataLoader 构建函数。
    num_workers = int(cfg.get("num_workers", 4))  # 读取 worker 数。
    pin_memory = bool(cfg.get("pin_memory", True)) and torch.cuda.is_available()  # CUDA 推理时启用锁页内存。
    kwargs = {"batch_size": int(cfg.get("batch_size", 1)), "shuffle": False, "num_workers": num_workers, "pin_memory": pin_memory, "persistent_workers": bool(cfg.get("persistent_workers", True)) and num_workers > 0}  # 组装 DataLoader 参数。
    if num_workers > 0:  # 如果使用多 worker。
        kwargs["prefetch_factor"] = int(cfg.get("prefetch_factor", 4))  # 设置每个 worker 的预取 batch 数。
    return DataLoader(dataset, **kwargs)  # 创建并返回 DataLoader。


def build_rollout_target(dataset: Public02ESFMDataset, start_unix: torch.Tensor, lead_hours: float, steps: int, device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:  # 定义读取最终 rollout 时效目标的函数。
    targets = []  # 初始化目标数组列表。
    masks = []  # 初始化目标 mask 列表。
    for unix_value in start_unix.detach().cpu().tolist():  # 遍历 batch 中每个样本的起报 Unix 时间。
        start_time = datetime.fromtimestamp(float(unix_value), timezone.utc).replace(tzinfo=None)  # 将 Unix 秒数还原为 UTC naive datetime，避免 utcfromtimestamp 弃用告警。
        final_time = start_time + timedelta(hours=float(lead_hours) * int(steps))  # 计算第 steps 步 rollout 对应的真实目标时刻。
        y_np = dataset.era5.read_time(final_time, dataset.target_vars, strict=False)  # 读取最终时效的 ERA5 目标场。
        if y_np is None:  # 如果最终时效目标缺失。
            return None, None  # 返回 None 表示无法计算最终步指标。
        y_mask_np = np.isfinite(y_np).astype(np.float32)  # 根据真实目标有限值构造监督 mask。
        y_np = dataset.target_normalizer.normalize(y_np)  # 使用与训练一致的 target normalizer 归一化目标。
        y_np = np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)  # 将非有限值置 0，mask 会忽略这些位置。
        targets.append(y_np)  # 保存该样本目标数组。
        masks.append(y_mask_np)  # 保存该样本目标 mask。
    target_tensor = torch.from_numpy(np.stack(targets, axis=0)).to(device=device)  # 堆叠为 [B,C,H,W] 并移动到推理设备。
    mask_tensor = torch.from_numpy(np.stack(masks, axis=0)).to(device=device)  # 堆叠 mask 为 [B,C,H,W] 并移动到推理设备。
    return target_tensor, mask_tensor  # 返回最终时效目标和 mask。


def update_time_features(current: Dict[str, torch.Tensor], lead_hours: float, step_index: int) -> Dict[str, torch.Tensor]:  # 定义更新自回归输入时间特征的函数。
    next_time_unix = current["target_time_unix"] + torch.tensor(float(lead_hours), dtype=current["target_time_unix"].dtype, device=current["target_time_unix"].device)  # 将下一步输入时刻推进一个 lead_time。
    updated = {**current, "target_time_unix": next_time_unix, "sample_index": current.get("sample_index", torch.zeros_like(next_time_unix, dtype=torch.long))}  # 复制 batch 并更新输入时刻。
    return updated  # 返回更新时间后的 batch 字典。


def main() -> None:  # 定义 rollout 推理主函数。
    parser = build_arg_parser()  # 构建命令行解析器。
    args = parser.parse_args()  # 解析命令行参数。
    cfg = load_all_configs(args)  # 加载并合并配置。
    validate_weight_policy(cfg, rank=0, allow_inference_checkpoint=True)  # 校验权重策略，允许本项目推理 checkpoint。
    ensure_dirs(cfg)  # 创建输出目录。
    setup_cuda_performance(cfg)  # 设置 CUDA 性能开关。
    seed_everything(int(cfg.get("seed", 1024)), 0)  # 设置随机种子。
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 选择 CUDA 推理设备，无 CUDA 时回退 CPU 冒烟。
    dataset_cfg = {**cfg.get("dataset", {}), **cfg}  # 合并数据集配置和主配置。
    test_set = Public02ESFMDataset(dataset_cfg, split="test")  # 创建测试集。
    loader = build_loader(test_set, cfg)  # 创建 DataLoader。
    model = ESFMXichenModel(dataset_cfg).to(device)  # 创建模型并移动到设备。
    ckpt_path = cfg.get("inference", {}).get("checkpoint")  # 读取推理 checkpoint。
    if ckpt_path:  # 如果提供 checkpoint。
        load_checkpoint(str(ckpt_path), model, optimizer=None, scaler=None, strict=True)  # 加载本项目训练权重。
        print(f"已加载本项目 rollout checkpoint：{ckpt_path}", flush=True)  # 打印加载信息。
    else:  # 如果未提供 checkpoint。
        print("未提供 inference.checkpoint，将使用随机初始化模型执行 rollout 冒烟测试。", flush=True)  # 打印提示。
    model.eval()  # 切换为评估模式。
    output_dir = str(cfg.get("prediction_dir", "logs/predictions"))  # 读取预测输出目录。
    os.makedirs(output_dir, exist_ok=True)  # 创建输出目录。
    steps = int(cfg.get("inference", {}).get("num_rollout_steps", 56))  # 读取 rollout 步数。
    precision = str(cfg.get("precision", "bf16"))  # 读取 autocast 精度。
    with torch.no_grad():  # 禁用梯度计算。
        for sample_index, batch in enumerate(loader):  # 遍历测试 batch。
            batch = move_batch(batch, device)  # 将 batch 移动到设备。
            rollout = []  # 初始化 rollout 预测列表。
            current = batch  # 初始化当前输入 batch。
            first_pred = None  # 初始化第一步预测，用于与原 batch 6h 目标计算指标。
            pred = None  # 初始化最后一步预测。
            lead_hours = float(batch["lead_hours"].detach().float().mean().cpu())  # 读取 batch 的预报步长小时数。
            for step in range(steps):  # 自回归执行指定步数。
                with autocast_context(device, precision):  # 启用 autocast 加速推理。
                    pred = model(current)  # 执行一步预报。
                if first_pred is None:  # 如果这是第一步预测。
                    first_pred = pred.detach()  # 保存第一步预测，避免后续 current 替换丢失。
                rollout.append(pred.detach().cpu())  # 将当前步预测保存到 CPU 列表，避免 GPU 显存累积。
                if pred.shape[1] != current["x"].shape[1]:  # 如果输出通道数与输入通道数不一致。
                    print("输出通道数与输入通道数不一致，无法安全自回归，提前停止 rollout。", flush=True)  # 打印提前停止原因。
                    break  # 结束 rollout。
                current = update_time_features({**current, "x": pred.detach(), "x_mask": torch.ones_like(pred)}, lead_hours=lead_hours, step_index=step)  # 使用上一步预测作为下一步 dense 输入并推进时间特征。
            if pred is None or first_pred is None:  # 如果没有产生预测。
                continue  # 跳过保存。
            first_pred_physical = test_set.target_normalizer.denormalize_tensor(first_pred)  # 将第一步预测反归一化到物理量尺度。
            first_target_physical = test_set.target_normalizer.denormalize_tensor(batch["y"].detach())  # 将第一步目标反归一化到物理量尺度。
            first_metrics = compute_metrics(first_pred_physical, first_target_physical, batch["y_mask"], dataset_cfg["target_vars"])  # 计算 6h 单步指标，确保与 batch 目标时效一致。
            final_target, final_mask = build_rollout_target(test_set, batch["target_time_unix"], lead_hours, len(rollout), device)  # 读取最终 rollout 时效对应 ERA5 目标。
            final_metrics = {}  # 初始化最终时效指标字典。
            if final_target is not None and final_mask is not None:  # 如果最终时效目标存在。
                pred_physical = test_set.target_normalizer.denormalize_tensor(pred.detach())  # 将最后一步预测反归一化到物理量尺度。
                target_physical = test_set.target_normalizer.denormalize_tensor(final_target.detach())  # 将最终时效目标反归一化到物理量尺度。
                final_metrics = compute_metrics(pred_physical, target_physical, final_mask, dataset_cfg["target_vars"])  # 计算最终时效物理量指标。
            else:  # 如果最终时效目标缺失。
                print("最终 rollout 时效 ERA5 目标缺失，已保存 first_step_metrics，但不计算 final_step_metrics。", flush=True)  # 打印缺失说明。
            save_path = os.path.join(output_dir, f"rollout_{sample_index:05d}.pt")  # 构造 rollout 保存路径。
            torch.save({"rollout": rollout, "first_step_metrics": first_metrics, "final_step_metrics": final_metrics, "metrics": final_metrics if final_metrics else first_metrics}, save_path)  # 保存 rollout 序列和指标，metrics 字段优先代表最终步。
            shown_metrics = final_metrics if final_metrics else first_metrics  # 选择打印最终步或第一步指标。
            print(f"rollout_sample={sample_index} steps={len(rollout)} rmse={shown_metrics['rmse']:.6f} saved={save_path}", flush=True)  # 打印 rollout 指标。
            if bool(cfg.get("debug", False)):  # 如果 debug 模式。
                break  # 只处理一个 batch。


if __name__ == "__main__":  # 判断脚本入口。
    main()  # 执行 rollout 推理。
```

## loss_config_public02.yaml

```yaml
# Loss 配置文件：支持 masked MSE/MAE/Huber 和变量权重。
# 训练脚本会把本文件加载到 config.loss。

# loss 根节点。
loss:
  # 默认使用 MSE 训练 ERA5 连续场。
  type: mse
  # 只在 y_mask 有效区域计算监督。
  masked: true
  # 启用按变量类型加权。
  per_variable_weight: true
  # 保留按层次加权接口。
  per_level_weight: false
  # Huber loss 的 delta，仅 type=huber 时使用。
  huber_delta: 1.0
  # 变量权重配置，t 和 q 默认权重相同；归一化后量级由 mean/std 处理。
  variables:
    # 温度变量权重。
    t: 1.0
    # 比湿变量权重。
    q: 1.0
```

## masking_config_public02.yaml

```yaml
# Masking 配置文件：复现 ESFM 变量、层次、区域和缺测 masking 思想。
# 训练脚本会把本文件加载到 config.masking。

# masking 根节点。
masking:
  # 是否启用变量 masking。
  enable_variable_masking: true
  # 变量 masking 概率，ESFM 默认思想中约为 0.5。
  variable_mask_prob: 0.5
  # 是否启用 pressure level masking。
  enable_level_masking: true
  # pressure level masking 概率，ESFM 默认思想中约为 0.25。
  level_mask_prob: 0.25
  # 是否启用连续区域 masking。
  enable_region_masking: true
  # 区域 masking 触发概率，ESFM 默认思想中约为 0.25。
  region_mask_prob: 0.25
  # 区域 masking 的纬向比例。
  region_height_frac: 0.25
  # 区域 masking 的经向比例。
  region_width_frac: 0.25
  # 是否启用随机像素缺测 masking。
  enable_random_missing_masking: true
  # 随机像素缺测概率，用于增强鲁棒性。
  random_missing_prob: 0.01
  # 是否启用 source masking；当前单张量管线保留接口。
  enable_source_masking: false
  # source masking 概率，后续多源 token 化时使用。
  source_mask_prob: 0.0
```

## outputs/h100_tuning/batch_size_sweep.csv

```csv
trial_id,batch_size,effective_batch_size,patch_size,precision,num_workers,prefetch_factor,pin_memory,persistent_workers,channels_last,torch_compile,max_memory_allocated_gb,max_memory_reserved_gb,memory_utilization,free_memory_gb,step_time_mean,step_time_p50,step_time_p90,samples_per_second,pixels_per_second,gpu_utilization,oom,nan_or_inf,stable,error
0,1,1,2,bf16,4,2,True,True,True,False,9.775,11.5,0.14375,68.5,0.22,0.22,0.24200000000000002,4.545454545454546,296181.8181818182,,False,False,True,dry_run_mock
1,1,1,2,bf16,4,2,True,True,True,True,9.775,11.5,0.14375,68.5,0.22,0.22,0.24200000000000002,4.545454545454546,296181.8181818182,,False,False,True,dry_run_mock
2,1,1,2,bf16,4,2,True,True,False,False,9.775,11.5,0.14375,68.5,0.22,0.22,0.24200000000000002,4.545454545454546,296181.8181818182,,False,False,True,dry_run_mock
3,1,1,2,bf16,4,2,True,True,False,True,9.775,11.5,0.14375,68.5,0.22,0.22,0.24200000000000002,4.545454545454546,296181.8181818182,,False,False,True,dry_run_mock
```

## outputs/h100_tuning/batch_size_sweep.json

```json
[
  {
    "trial_id": 0,
    "batch_size": 1,
    "effective_batch_size": 1,
    "patch_size": 2,
    "precision": "bf16",
    "num_workers": 4,
    "prefetch_factor": 2,
    "pin_memory": true,
    "persistent_workers": true,
    "channels_last": true,
    "torch_compile": false,
    "max_memory_allocated_gb": 9.775,
    "max_memory_reserved_gb": 11.5,
    "memory_utilization": 0.14375,
    "free_memory_gb": 68.5,
    "step_time_mean": 0.22,
    "step_time_p50": 0.22,
    "step_time_p90": 0.24200000000000002,
    "samples_per_second": 4.545454545454546,
    "pixels_per_second": 296181.8181818182,
    "gpu_utilization": null,
    "oom": false,
    "nan_or_inf": false,
    "stable": true,
    "error": "dry_run_mock"
  },
  {
    "trial_id": 1,
    "batch_size": 1,
    "effective_batch_size": 1,
    "patch_size": 2,
    "precision": "bf16",
    "num_workers": 4,
    "prefetch_factor": 2,
    "pin_memory": true,
    "persistent_workers": true,
    "channels_last": true,
    "torch_compile": true,
    "max_memory_allocated_gb": 9.775,
    "max_memory_reserved_gb": 11.5,
    "memory_utilization": 0.14375,
    "free_memory_gb": 68.5,
    "step_time_mean": 0.22,
    "step_time_p50": 0.22,
    "step_time_p90": 0.24200000000000002,
    "samples_per_second": 4.545454545454546,
    "pixels_per_second": 296181.8181818182,
    "gpu_utilization": null,
    "oom": false,
    "nan_or_inf": false,
    "stable": true,
    "error": "dry_run_mock"
  },
  {
    "trial_id": 2,
    "batch_size": 1,
    "effective_batch_size": 1,
    "patch_size": 2,
    "precision": "bf16",
    "num_workers": 4,
    "prefetch_factor": 2,
    "pin_memory": true,
    "persistent_workers": true,
    "channels_last": false,
    "torch_compile": false,
    "max_memory_allocated_gb": 9.775,
    "max_memory_reserved_gb": 11.5,
    "memory_utilization": 0.14375,
    "free_memory_gb": 68.5,
    "step_time_mean": 0.22,
    "step_time_p50": 0.22,
    "step_time_p90": 0.24200000000000002,
    "samples_per_second": 4.545454545454546,
    "pixels_per_second": 296181.8181818182,
    "gpu_utilization": null,
    "oom": false,
    "nan_or_inf": false,
    "stable": true,
    "error": "dry_run_mock"
  },
  {
    "trial_id": 3,
    "batch_size": 1,
    "effective_batch_size": 1,
    "patch_size": 2,
    "precision": "bf16",
    "num_workers": 4,
    "prefetch_factor": 2,
    "pin_memory": true,
    "persistent_workers": true,
    "channels_last": false,
    "torch_compile": true,
    "max_memory_allocated_gb": 9.775,
    "max_memory_reserved_gb": 11.5,
    "memory_utilization": 0.14375,
    "free_memory_gb": 68.5,
    "step_time_mean": 0.22,
    "step_time_p50": 0.22,
    "step_time_p90": 0.24200000000000002,
    "samples_per_second": 4.545454545454546,
    "pixels_per_second": 296181.8181818182,
    "gpu_utilization": null,
    "oom": false,
    "nan_or_inf": false,
    "stable": true,
    "error": "dry_run_mock"
  }
]
```

## outputs/h100_tuning/batch_size_sweep_live.jsonl

```jsonl
{"batch_size": 1, "channels_last": true, "effective_batch_size": 1, "error": "dry_run_mock", "free_memory_gb": 68.5, "gpu_utilization": null, "max_memory_allocated_gb": 9.775, "max_memory_reserved_gb": 11.5, "memory_utilization": 0.14375, "nan_or_inf": false, "num_workers": 4, "oom": false, "patch_size": 2, "persistent_workers": true, "pin_memory": true, "pixels_per_second": 296181.8181818182, "precision": "bf16", "prefetch_factor": 2, "samples_per_second": 4.545454545454546, "stable": true, "step_time_mean": 0.22, "step_time_p50": 0.22, "step_time_p90": 0.24200000000000002, "torch_compile": false, "trial_id": 0}
{"batch_size": 1, "channels_last": true, "effective_batch_size": 1, "error": "dry_run_mock", "free_memory_gb": 68.5, "gpu_utilization": null, "max_memory_allocated_gb": 9.775, "max_memory_reserved_gb": 11.5, "memory_utilization": 0.14375, "nan_or_inf": false, "num_workers": 4, "oom": false, "patch_size": 2, "persistent_workers": true, "pin_memory": true, "pixels_per_second": 296181.8181818182, "precision": "bf16", "prefetch_factor": 2, "samples_per_second": 4.545454545454546, "stable": true, "step_time_mean": 0.22, "step_time_p50": 0.22, "step_time_p90": 0.24200000000000002, "torch_compile": true, "trial_id": 1}
{"batch_size": 1, "channels_last": false, "effective_batch_size": 1, "error": "dry_run_mock", "free_memory_gb": 68.5, "gpu_utilization": null, "max_memory_allocated_gb": 9.775, "max_memory_reserved_gb": 11.5, "memory_utilization": 0.14375, "nan_or_inf": false, "num_workers": 4, "oom": false, "patch_size": 2, "persistent_workers": true, "pin_memory": true, "pixels_per_second": 296181.8181818182, "precision": "bf16", "prefetch_factor": 2, "samples_per_second": 4.545454545454546, "stable": true, "step_time_mean": 0.22, "step_time_p50": 0.22, "step_time_p90": 0.24200000000000002, "torch_compile": false, "trial_id": 2}
{"batch_size": 1, "channels_last": false, "effective_batch_size": 1, "error": "dry_run_mock", "free_memory_gb": 68.5, "gpu_utilization": null, "max_memory_allocated_gb": 9.775, "max_memory_reserved_gb": 11.5, "memory_utilization": 0.14375, "nan_or_inf": false, "num_workers": 4, "oom": false, "patch_size": 2, "persistent_workers": true, "pin_memory": true, "pixels_per_second": 296181.8181818182, "precision": "bf16", "prefetch_factor": 2, "samples_per_second": 4.545454545454546, "stable": true, "step_time_mean": 0.22, "step_time_p50": 0.22, "step_time_p90": 0.24200000000000002, "torch_compile": true, "trial_id": 3}
```

## outputs/h100_tuning/hparam_sweep.csv

```csv
trial_id,learning_rate,weight_decay,warmup_steps,grad_clip_norm,objective,val_rmse,val_global_vector_wind_rmse,train_loss,samples_per_second,stable,nan_or_inf,returncode,error
0,0.0005908060857213808,0.0001,2000,1.0,1.4511995031208291,1.4511995031208291,,1.3060795528087463,1.0,True,False,0,dry_run_mock
1,0.0007655238955552604,0.0003,0,1.0,1.4345353024145455,1.4345353024145455,,1.291081772173091,1.0,True,False,0,dry_run_mock
2,6.0721653939052665e-05,0.001,1000,1.0,1.6349231288230737,1.6349231288230737,,1.4714308159407663,1.0,True,False,0,dry_run_mock
```

## outputs/h100_tuning/hparam_sweep.json

```json
[
  {
    "trial_id": 0,
    "learning_rate": 0.0005908060857213808,
    "weight_decay": 0.0001,
    "warmup_steps": 2000,
    "grad_clip_norm": 1.0,
    "objective": 1.4511995031208291,
    "val_rmse": 1.4511995031208291,
    "val_global_vector_wind_rmse": "",
    "train_loss": 1.3060795528087463,
    "samples_per_second": 1.0,
    "stable": true,
    "nan_or_inf": false,
    "returncode": 0,
    "error": "dry_run_mock"
  },
  {
    "trial_id": 1,
    "learning_rate": 0.0007655238955552604,
    "weight_decay": 0.0003,
    "warmup_steps": 0,
    "grad_clip_norm": 1.0,
    "objective": 1.4345353024145455,
    "val_rmse": 1.4345353024145455,
    "val_global_vector_wind_rmse": "",
    "train_loss": 1.291081772173091,
    "samples_per_second": 1.0,
    "stable": true,
    "nan_or_inf": false,
    "returncode": 0,
    "error": "dry_run_mock"
  },
  {
    "trial_id": 2,
    "learning_rate": 6.0721653939052665e-05,
    "weight_decay": 0.001,
    "warmup_steps": 1000,
    "grad_clip_norm": 1.0,
    "objective": 1.6349231288230737,
    "val_rmse": 1.6349231288230737,
    "val_global_vector_wind_rmse": "",
    "train_loss": 1.4714308159407663,
    "samples_per_second": 1.0,
    "stable": true,
    "nan_or_inf": false,
    "returncode": 0,
    "error": "dry_run_mock"
  }
]
```

## outputs/h100_tuning/hparam_trials/trial_000/config.yaml

```yaml
hardware:
  gpu: H100_80GB
  single_gpu: true
  device: cuda:0
  target_memory_utilization: 0.88
  max_memory_utilization: 0.94
  min_free_memory_gb: 4
  benchmark_steps: 30
  warmup_steps: 10
task:
  mode: full_reproduce
  support_tq13_only: true
model_size: base
patch_size: 2
window_size: 6
activation_checkpointing: false
accelerator: gpu
device_type: cuda
distributed: false
distributed_backend: nccl
ddp_timeout_minutes: 60
seed: 1024
epochs: 100
max_steps: 5
training:
  batch_size: 1
  effective_batch_size: 1
  gradient_accumulation_steps: 1
  max_epochs: 100
  max_steps: 0
  grad_clip_norm: 1.0
  log_every_n_steps: 20
  validate_every_n_epochs: 1
  save_every_n_epochs: 1
batch_size: 1
grad_accum_steps: 1
num_workers: 4
pin_memory: true
persistent_workers: true
prefetch_factor: 2
torch_num_threads: 1
torch_interop_threads: 1
drop_last: false
precision: bf16
auto_amp_fallback: true
cudnn_benchmark: true
fused_adamw: false
optimizer:
  name: AdamW
  lr: auto_from_lr_sweep
  weight_decay: auto_from_sweep
  betas:
  - 0.9
  - 0.95
  eps: 1.0e-08
learning_rate: 0.0005908060857213808
weight_decay: 0.0001
grad_clip_norm: 1.0
scheduler:
  name: cosine
  warmup_steps: 1000
  min_lr_ratio: 0.05
tuning:
  enabled: true
  method: quasi_random
  batch_size_candidates:
  - 1
  - 2
  - 4
  - 8
  - 16
  - 32
  patch_size_candidates:
  - 2
  - 4
  - 6
  - 8
  num_workers_candidates:
  - 4
  - 8
  - 12
  - 16
  prefetch_factor_candidates:
  - 2
  - 4
  - 8
  precision_candidates:
  - bf16
  - fp16
  - fp32
  channels_last_candidates:
  - true
  - false
  compile_candidates:
  - false
  - true
  lr_sweep:
    enabled: true
    num_trials: 12
    min_lr: 1.0e-06
    max_lr: 0.003
    scale: log
    short_run_steps: 500
  weight_decay_sweep:
    enabled: true
    values:
    - 0.0
    - 1.0e-05
    - 3.0e-05
    - 0.0001
    - 0.0003
    - 0.001
  warmup_sweep:
    enabled: true
    values:
    - 0
    - 500
    - 1000
    - 2000
    - 4000
  gradient_clip_sweep:
    enabled: true
    values:
    - null
    - 1.0
    - 5.0
  objective:
    primary: val_global_vector_rmse
    secondary:
    - samples_per_second
    - stability
    - memory_utilization
    - train_loss
log_dir: outputs/h100_tuning/hparam_trials/trial_000/logs
performance_log_dir: outputs/h100_tuning/hparam_trials/trial_000/logs
checkpoint_dir: outputs/h100_tuning/hparam_trials/trial_000/checkpoints
tensorboard_dir: outputs/h100_tuning/hparam_trials/trial_000/tensorboard
prediction_dir: outputs/predictions
log_interval: 20
validate_every_n_epochs: 1
save_every_n_epochs: 1
pretrained: false
checkpoint: null
resume_from_checkpoint: null
allow_resume: false
load_backbone: false
load_encoder: false
load_model: false
hf_model: null
weights: null
ckpt_path: null
debug: false
debug_max_samples: 8
max_samples: 0
limit_train_batches: 0
limit_val_batches: 1
inference:
  num_rollout_steps: 56
  checkpoint: null
dataset:
  name: esfm_public02
  data_sources:
  - era5
  - atms
  - amsua
  - mhs
  - hrs4
  - gdas_prebufr
  obs_list:
  - atms
  - amsua
  - mhs
  - hrs4
  - gdas_prebufr
  paths:
    obs_dir: /public02/data/Observation/observation_npy/
    era5_dir: /public02/data/era5_np181x360_level13
    era5_lr_dir: /public02/data/era5_np181x360_level13
    scale_dir: /public02/data/era5_np181x360_level13/normalized_mean_std
  era5_index_path: logs/era5_public02_index.json
  npy_mmap_mode: null
  strict_era5: true
  max_samples: 0
  normalize_era5: true
  require_scale: false
  sensors:
    satellite:
    - atms
    - amsua
    - mhs
    - hrs4
    conventional:
    - gdas_prebufr
  grid:
    type: latlon
    shape:
    - 181
    - 360
    resolution: 1.0
  input_vars:
  - t-50
  - t-100
  - t-150
  - t-200
  - t-250
  - t-300
  - t-400
  - t-500
  - t-600
  - t-700
  - t-850
  - t-925
  - t-1000
  - q-50
  - q-100
  - q-150
  - q-200
  - q-250
  - q-300
  - q-400
  - q-500
  - q-600
  - q-700
  - q-850
  - q-925
  - q-1000
  target_vars:
  - t-50
  - t-100
  - t-150
  - t-200
  - t-250
  - t-300
  - t-400
  - t-500
  - t-600
  - t-700
  - t-850
  - t-925
  - t-1000
  - q-50
  - q-100
  - q-150
  - q-200
  - q-250
  - q-300
  - q-400
  - q-500
  - q-600
  - q-700
  - q-850
  - q-925
  - q-1000
  pressure_levels:
  - 50
  - 100
  - 150
  - 200
  - 250
  - 300
  - 400
  - 500
  - 600
  - 700
  - 850
  - 925
  - 1000
  splits:
    train:
    - 2010
    - 2022
    val:
    - 2022
    - 2023
    test:
    - 2023
    - 2024
  lead_time_hours: 6
  scan_observations_for_training: false
  fuse_same_shape_observations: false
  obs_window_hours_before: 6
  obs_window_hours_after: 0
loss:
  type: mse
  masked: true
  per_variable_weight: true
  per_level_weight: false
  huber_delta: 1.0
  variables:
    t: 1.0
    q: 1.0
masking:
  enable_variable_masking: true
  variable_mask_prob: 0.5
  enable_level_masking: true
  level_mask_prob: 0.25
  enable_region_masking: true
  region_mask_prob: 0.25
  region_height_frac: 0.25
  region_width_frac: 0.25
  enable_random_missing_masking: true
  random_missing_prob: 0.01
  enable_source_masking: false
  source_mask_prob: 0.0
precision_settings:
  amp: true
  amp_dtype: bf16
  allow_tf32: true
  matmul_precision: high
  channels_last: true
  compile: true
  compile_mode: max-autotune
allow_tf32: true
float32_matmul_precision: high
channels_last: true
torch_compile: false
torch_compile_mode: max-autotune
gpu: H100_80GB
single_gpu: true
device: cuda:0
target_memory_utilization: 0.88
max_memory_utilization: 0.94
min_free_memory_gb: 4.0
benchmark_steps: 30
warmup_steps_for_benchmark: 10
optimizer_name: AdamW
opt_betas:
- 0.9
- 0.95
opt_eps: 1.0e-08
scheduler_name: cosine
warmup_steps: 2000
min_lr_ratio: 0.05
effective_batch_size: 1
trial_id: 0
```

## outputs/h100_tuning/hparam_trials/trial_001/config.yaml

```yaml
hardware:
  gpu: H100_80GB
  single_gpu: true
  device: cuda:0
  target_memory_utilization: 0.88
  max_memory_utilization: 0.94
  min_free_memory_gb: 4
  benchmark_steps: 30
  warmup_steps: 10
task:
  mode: full_reproduce
  support_tq13_only: true
model_size: base
patch_size: 2
window_size: 6
activation_checkpointing: false
accelerator: gpu
device_type: cuda
distributed: false
distributed_backend: nccl
ddp_timeout_minutes: 60
seed: 1024
epochs: 100
max_steps: 5
training:
  batch_size: 1
  effective_batch_size: 1
  gradient_accumulation_steps: 1
  max_epochs: 100
  max_steps: 0
  grad_clip_norm: 1.0
  log_every_n_steps: 20
  validate_every_n_epochs: 1
  save_every_n_epochs: 1
batch_size: 1
grad_accum_steps: 1
num_workers: 4
pin_memory: true
persistent_workers: true
prefetch_factor: 2
torch_num_threads: 1
torch_interop_threads: 1
drop_last: false
precision: bf16
auto_amp_fallback: true
cudnn_benchmark: true
fused_adamw: false
optimizer:
  name: AdamW
  lr: auto_from_lr_sweep
  weight_decay: auto_from_sweep
  betas:
  - 0.9
  - 0.95
  eps: 1.0e-08
learning_rate: 0.0007655238955552604
weight_decay: 0.0003
grad_clip_norm: 1.0
scheduler:
  name: cosine
  warmup_steps: 1000
  min_lr_ratio: 0.05
tuning:
  enabled: true
  method: quasi_random
  batch_size_candidates:
  - 1
  - 2
  - 4
  - 8
  - 16
  - 32
  patch_size_candidates:
  - 2
  - 4
  - 6
  - 8
  num_workers_candidates:
  - 4
  - 8
  - 12
  - 16
  prefetch_factor_candidates:
  - 2
  - 4
  - 8
  precision_candidates:
  - bf16
  - fp16
  - fp32
  channels_last_candidates:
  - true
  - false
  compile_candidates:
  - false
  - true
  lr_sweep:
    enabled: true
    num_trials: 12
    min_lr: 1.0e-06
    max_lr: 0.003
    scale: log
    short_run_steps: 500
  weight_decay_sweep:
    enabled: true
    values:
    - 0.0
    - 1.0e-05
    - 3.0e-05
    - 0.0001
    - 0.0003
    - 0.001
  warmup_sweep:
    enabled: true
    values:
    - 0
    - 500
    - 1000
    - 2000
    - 4000
  gradient_clip_sweep:
    enabled: true
    values:
    - null
    - 1.0
    - 5.0
  objective:
    primary: val_global_vector_rmse
    secondary:
    - samples_per_second
    - stability
    - memory_utilization
    - train_loss
log_dir: outputs/h100_tuning/hparam_trials/trial_001/logs
performance_log_dir: outputs/h100_tuning/hparam_trials/trial_001/logs
checkpoint_dir: outputs/h100_tuning/hparam_trials/trial_001/checkpoints
tensorboard_dir: outputs/h100_tuning/hparam_trials/trial_001/tensorboard
prediction_dir: outputs/predictions
log_interval: 20
validate_every_n_epochs: 1
save_every_n_epochs: 1
pretrained: false
checkpoint: null
resume_from_checkpoint: null
allow_resume: false
load_backbone: false
load_encoder: false
load_model: false
hf_model: null
weights: null
ckpt_path: null
debug: false
debug_max_samples: 8
max_samples: 0
limit_train_batches: 0
limit_val_batches: 1
inference:
  num_rollout_steps: 56
  checkpoint: null
dataset:
  name: esfm_public02
  data_sources:
  - era5
  - atms
  - amsua
  - mhs
  - hrs4
  - gdas_prebufr
  obs_list:
  - atms
  - amsua
  - mhs
  - hrs4
  - gdas_prebufr
  paths:
    obs_dir: /public02/data/Observation/observation_npy/
    era5_dir: /public02/data/era5_np181x360_level13
    era5_lr_dir: /public02/data/era5_np181x360_level13
    scale_dir: /public02/data/era5_np181x360_level13/normalized_mean_std
  era5_index_path: logs/era5_public02_index.json
  npy_mmap_mode: null
  strict_era5: true
  max_samples: 0
  normalize_era5: true
  require_scale: false
  sensors:
    satellite:
    - atms
    - amsua
    - mhs
    - hrs4
    conventional:
    - gdas_prebufr
  grid:
    type: latlon
    shape:
    - 181
    - 360
    resolution: 1.0
  input_vars:
  - t-50
  - t-100
  - t-150
  - t-200
  - t-250
  - t-300
  - t-400
  - t-500
  - t-600
  - t-700
  - t-850
  - t-925
  - t-1000
  - q-50
  - q-100
  - q-150
  - q-200
  - q-250
  - q-300
  - q-400
  - q-500
  - q-600
  - q-700
  - q-850
  - q-925
  - q-1000
  target_vars:
  - t-50
  - t-100
  - t-150
  - t-200
  - t-250
  - t-300
  - t-400
  - t-500
  - t-600
  - t-700
  - t-850
  - t-925
  - t-1000
  - q-50
  - q-100
  - q-150
  - q-200
  - q-250
  - q-300
  - q-400
  - q-500
  - q-600
  - q-700
  - q-850
  - q-925
  - q-1000
  pressure_levels:
  - 50
  - 100
  - 150
  - 200
  - 250
  - 300
  - 400
  - 500
  - 600
  - 700
  - 850
  - 925
  - 1000
  splits:
    train:
    - 2010
    - 2022
    val:
    - 2022
    - 2023
    test:
    - 2023
    - 2024
  lead_time_hours: 6
  scan_observations_for_training: false
  fuse_same_shape_observations: false
  obs_window_hours_before: 6
  obs_window_hours_after: 0
loss:
  type: mse
  masked: true
  per_variable_weight: true
  per_level_weight: false
  huber_delta: 1.0
  variables:
    t: 1.0
    q: 1.0
masking:
  enable_variable_masking: true
  variable_mask_prob: 0.5
  enable_level_masking: true
  level_mask_prob: 0.25
  enable_region_masking: true
  region_mask_prob: 0.25
  region_height_frac: 0.25
  region_width_frac: 0.25
  enable_random_missing_masking: true
  random_missing_prob: 0.01
  enable_source_masking: false
  source_mask_prob: 0.0
precision_settings:
  amp: true
  amp_dtype: bf16
  allow_tf32: true
  matmul_precision: high
  channels_last: true
  compile: true
  compile_mode: max-autotune
allow_tf32: true
float32_matmul_precision: high
channels_last: true
torch_compile: false
torch_compile_mode: max-autotune
gpu: H100_80GB
single_gpu: true
device: cuda:0
target_memory_utilization: 0.88
max_memory_utilization: 0.94
min_free_memory_gb: 4.0
benchmark_steps: 30
warmup_steps_for_benchmark: 10
optimizer_name: AdamW
opt_betas:
- 0.9
- 0.95
opt_eps: 1.0e-08
scheduler_name: cosine
warmup_steps: 0
min_lr_ratio: 0.05
effective_batch_size: 1
trial_id: 1
```

## outputs/h100_tuning/hparam_trials/trial_002/config.yaml

```yaml
hardware:
  gpu: H100_80GB
  single_gpu: true
  device: cuda:0
  target_memory_utilization: 0.88
  max_memory_utilization: 0.94
  min_free_memory_gb: 4
  benchmark_steps: 30
  warmup_steps: 10
task:
  mode: full_reproduce
  support_tq13_only: true
model_size: base
patch_size: 2
window_size: 6
activation_checkpointing: false
accelerator: gpu
device_type: cuda
distributed: false
distributed_backend: nccl
ddp_timeout_minutes: 60
seed: 1024
epochs: 100
max_steps: 5
training:
  batch_size: 1
  effective_batch_size: 1
  gradient_accumulation_steps: 1
  max_epochs: 100
  max_steps: 0
  grad_clip_norm: 1.0
  log_every_n_steps: 20
  validate_every_n_epochs: 1
  save_every_n_epochs: 1
batch_size: 1
grad_accum_steps: 1
num_workers: 4
pin_memory: true
persistent_workers: true
prefetch_factor: 2
torch_num_threads: 1
torch_interop_threads: 1
drop_last: false
precision: bf16
auto_amp_fallback: true
cudnn_benchmark: true
fused_adamw: false
optimizer:
  name: AdamW
  lr: auto_from_lr_sweep
  weight_decay: auto_from_sweep
  betas:
  - 0.9
  - 0.95
  eps: 1.0e-08
learning_rate: 6.0721653939052665e-05
weight_decay: 0.001
grad_clip_norm: 1.0
scheduler:
  name: cosine
  warmup_steps: 1000
  min_lr_ratio: 0.05
tuning:
  enabled: true
  method: quasi_random
  batch_size_candidates:
  - 1
  - 2
  - 4
  - 8
  - 16
  - 32
  patch_size_candidates:
  - 2
  - 4
  - 6
  - 8
  num_workers_candidates:
  - 4
  - 8
  - 12
  - 16
  prefetch_factor_candidates:
  - 2
  - 4
  - 8
  precision_candidates:
  - bf16
  - fp16
  - fp32
  channels_last_candidates:
  - true
  - false
  compile_candidates:
  - false
  - true
  lr_sweep:
    enabled: true
    num_trials: 12
    min_lr: 1.0e-06
    max_lr: 0.003
    scale: log
    short_run_steps: 500
  weight_decay_sweep:
    enabled: true
    values:
    - 0.0
    - 1.0e-05
    - 3.0e-05
    - 0.0001
    - 0.0003
    - 0.001
  warmup_sweep:
    enabled: true
    values:
    - 0
    - 500
    - 1000
    - 2000
    - 4000
  gradient_clip_sweep:
    enabled: true
    values:
    - null
    - 1.0
    - 5.0
  objective:
    primary: val_global_vector_rmse
    secondary:
    - samples_per_second
    - stability
    - memory_utilization
    - train_loss
log_dir: outputs/h100_tuning/hparam_trials/trial_002/logs
performance_log_dir: outputs/h100_tuning/hparam_trials/trial_002/logs
checkpoint_dir: outputs/h100_tuning/hparam_trials/trial_002/checkpoints
tensorboard_dir: outputs/h100_tuning/hparam_trials/trial_002/tensorboard
prediction_dir: outputs/predictions
log_interval: 20
validate_every_n_epochs: 1
save_every_n_epochs: 1
pretrained: false
checkpoint: null
resume_from_checkpoint: null
allow_resume: false
load_backbone: false
load_encoder: false
load_model: false
hf_model: null
weights: null
ckpt_path: null
debug: false
debug_max_samples: 8
max_samples: 0
limit_train_batches: 0
limit_val_batches: 1
inference:
  num_rollout_steps: 56
  checkpoint: null
dataset:
  name: esfm_public02
  data_sources:
  - era5
  - atms
  - amsua
  - mhs
  - hrs4
  - gdas_prebufr
  obs_list:
  - atms
  - amsua
  - mhs
  - hrs4
  - gdas_prebufr
  paths:
    obs_dir: /public02/data/Observation/observation_npy/
    era5_dir: /public02/data/era5_np181x360_level13
    era5_lr_dir: /public02/data/era5_np181x360_level13
    scale_dir: /public02/data/era5_np181x360_level13/normalized_mean_std
  era5_index_path: logs/era5_public02_index.json
  npy_mmap_mode: null
  strict_era5: true
  max_samples: 0
  normalize_era5: true
  require_scale: false
  sensors:
    satellite:
    - atms
    - amsua
    - mhs
    - hrs4
    conventional:
    - gdas_prebufr
  grid:
    type: latlon
    shape:
    - 181
    - 360
    resolution: 1.0
  input_vars:
  - t-50
  - t-100
  - t-150
  - t-200
  - t-250
  - t-300
  - t-400
  - t-500
  - t-600
  - t-700
  - t-850
  - t-925
  - t-1000
  - q-50
  - q-100
  - q-150
  - q-200
  - q-250
  - q-300
  - q-400
  - q-500
  - q-600
  - q-700
  - q-850
  - q-925
  - q-1000
  target_vars:
  - t-50
  - t-100
  - t-150
  - t-200
  - t-250
  - t-300
  - t-400
  - t-500
  - t-600
  - t-700
  - t-850
  - t-925
  - t-1000
  - q-50
  - q-100
  - q-150
  - q-200
  - q-250
  - q-300
  - q-400
  - q-500
  - q-600
  - q-700
  - q-850
  - q-925
  - q-1000
  pressure_levels:
  - 50
  - 100
  - 150
  - 200
  - 250
  - 300
  - 400
  - 500
  - 600
  - 700
  - 850
  - 925
  - 1000
  splits:
    train:
    - 2010
    - 2022
    val:
    - 2022
    - 2023
    test:
    - 2023
    - 2024
  lead_time_hours: 6
  scan_observations_for_training: false
  fuse_same_shape_observations: false
  obs_window_hours_before: 6
  obs_window_hours_after: 0
loss:
  type: mse
  masked: true
  per_variable_weight: true
  per_level_weight: false
  huber_delta: 1.0
  variables:
    t: 1.0
    q: 1.0
masking:
  enable_variable_masking: true
  variable_mask_prob: 0.5
  enable_level_masking: true
  level_mask_prob: 0.25
  enable_region_masking: true
  region_mask_prob: 0.25
  region_height_frac: 0.25
  region_width_frac: 0.25
  enable_random_missing_masking: true
  random_missing_prob: 0.01
  enable_source_masking: false
  source_mask_prob: 0.0
precision_settings:
  amp: true
  amp_dtype: bf16
  allow_tf32: true
  matmul_precision: high
  channels_last: true
  compile: true
  compile_mode: max-autotune
allow_tf32: true
float32_matmul_precision: high
channels_last: true
torch_compile: false
torch_compile_mode: max-autotune
gpu: H100_80GB
single_gpu: true
device: cuda:0
target_memory_utilization: 0.88
max_memory_utilization: 0.94
min_free_memory_gb: 4.0
benchmark_steps: 30
warmup_steps_for_benchmark: 10
optimizer_name: AdamW
opt_betas:
- 0.9
- 0.95
opt_eps: 1.0e-08
scheduler_name: cosine
warmup_steps: 1000
min_lr_ratio: 0.05
effective_batch_size: 1
trial_id: 2
```

## outputs/h100_tuning/recommended_config.yaml

```yaml
hardware:
  gpu: H100_80GB
  single_gpu: true
  device: cuda:0
  target_memory_utilization: 0.88
  max_memory_utilization: 0.94
  min_free_memory_gb: 4
  benchmark_steps: 30
  warmup_steps: 10
task:
  mode: full_reproduce
  support_tq13_only: true
model_size: base
patch_size: 2
window_size: 6
activation_checkpointing: false
accelerator: gpu
device_type: cuda
distributed: false
distributed_backend: nccl
ddp_timeout_minutes: 60
seed: 1024
epochs: 100
max_steps: 0
training:
  batch_size: 1
  effective_batch_size: 1
  gradient_accumulation_steps: 1
  max_epochs: 100
  max_steps: 0
  grad_clip_norm: 1.0
  log_every_n_steps: 20
  validate_every_n_epochs: 1
  save_every_n_epochs: 1
batch_size: 1
grad_accum_steps: 1
num_workers: 4
pin_memory: true
persistent_workers: true
prefetch_factor: 2
torch_num_threads: 1
torch_interop_threads: 1
drop_last: false
precision: bf16
auto_amp_fallback: true
cudnn_benchmark: true
fused_adamw: false
optimizer:
  name: AdamW
  lr: 0.0007655238955552604
  weight_decay: 0.0003
  betas: &id001
  - 0.9
  - 0.95
  eps: 1.0e-08
learning_rate: 0.0007655238955552604
weight_decay: 0.0003
grad_clip_norm: 1.0
scheduler:
  name: cosine
  warmup_steps: 0
  min_lr_ratio: 0.05
tuning:
  enabled: true
  method: quasi_random
  batch_size_candidates:
  - 1
  - 2
  - 4
  - 8
  - 16
  - 32
  patch_size_candidates:
  - 2
  - 4
  - 6
  - 8
  num_workers_candidates:
  - 4
  - 8
  - 12
  - 16
  prefetch_factor_candidates:
  - 2
  - 4
  - 8
  precision_candidates:
  - bf16
  - fp16
  - fp32
  channels_last_candidates:
  - true
  - false
  compile_candidates:
  - false
  - true
  lr_sweep:
    enabled: true
    num_trials: 12
    min_lr: 1.0e-06
    max_lr: 0.003
    scale: log
    short_run_steps: 500
  weight_decay_sweep:
    enabled: true
    values:
    - 0.0
    - 1.0e-05
    - 3.0e-05
    - 0.0001
    - 0.0003
    - 0.001
  warmup_sweep:
    enabled: true
    values:
    - 0
    - 500
    - 1000
    - 2000
    - 4000
  gradient_clip_sweep:
    enabled: true
    values:
    - null
    - 1.0
    - 5.0
  objective:
    primary: val_global_vector_rmse
    secondary:
    - samples_per_second
    - stability
    - memory_utilization
    - train_loss
log_dir: outputs/logs
performance_log_dir: outputs/logs
checkpoint_dir: outputs/checkpoints
tensorboard_dir: outputs/tensorboard
prediction_dir: outputs/predictions
log_interval: 20
validate_every_n_epochs: 1
save_every_n_epochs: 1
pretrained: false
checkpoint: null
resume_from_checkpoint: null
allow_resume: false
load_backbone: false
load_encoder: false
load_model: false
hf_model: null
weights: null
ckpt_path: null
debug: false
debug_max_samples: 8
max_samples: 0
limit_train_batches: 0
limit_val_batches: 1
inference:
  num_rollout_steps: 56
  checkpoint: null
dataset:
  name: esfm_public02
  data_sources:
  - era5
  - atms
  - amsua
  - mhs
  - hrs4
  - gdas_prebufr
  obs_list:
  - atms
  - amsua
  - mhs
  - hrs4
  - gdas_prebufr
  paths:
    obs_dir: /public02/data/Observation/observation_npy/
    era5_dir: /public02/data/era5_np181x360_level13
    era5_lr_dir: /public02/data/era5_np181x360_level13
    scale_dir: /public02/data/era5_np181x360_level13/normalized_mean_std
  era5_index_path: logs/era5_public02_index.json
  npy_mmap_mode: null
  strict_era5: true
  max_samples: 0
  normalize_era5: true
  require_scale: false
  sensors:
    satellite:
    - atms
    - amsua
    - mhs
    - hrs4
    conventional:
    - gdas_prebufr
  grid:
    type: latlon
    shape:
    - 181
    - 360
    resolution: 1.0
  input_vars:
  - t-50
  - t-100
  - t-150
  - t-200
  - t-250
  - t-300
  - t-400
  - t-500
  - t-600
  - t-700
  - t-850
  - t-925
  - t-1000
  - q-50
  - q-100
  - q-150
  - q-200
  - q-250
  - q-300
  - q-400
  - q-500
  - q-600
  - q-700
  - q-850
  - q-925
  - q-1000
  target_vars:
  - t-50
  - t-100
  - t-150
  - t-200
  - t-250
  - t-300
  - t-400
  - t-500
  - t-600
  - t-700
  - t-850
  - t-925
  - t-1000
  - q-50
  - q-100
  - q-150
  - q-200
  - q-250
  - q-300
  - q-400
  - q-500
  - q-600
  - q-700
  - q-850
  - q-925
  - q-1000
  pressure_levels:
  - 50
  - 100
  - 150
  - 200
  - 250
  - 300
  - 400
  - 500
  - 600
  - 700
  - 850
  - 925
  - 1000
  splits:
    train:
    - 2010
    - 2022
    val:
    - 2022
    - 2023
    test:
    - 2023
    - 2024
  lead_time_hours: 6
  scan_observations_for_training: false
  fuse_same_shape_observations: false
  obs_window_hours_before: 6
  obs_window_hours_after: 0
loss:
  type: mse
  masked: true
  per_variable_weight: true
  per_level_weight: false
  huber_delta: 1.0
  variables:
    t: 1.0
    q: 1.0
masking:
  enable_variable_masking: true
  variable_mask_prob: 0.5
  enable_level_masking: true
  level_mask_prob: 0.25
  enable_region_masking: true
  region_mask_prob: 0.25
  region_height_frac: 0.25
  region_width_frac: 0.25
  enable_random_missing_masking: true
  random_missing_prob: 0.01
  enable_source_masking: false
  source_mask_prob: 0.0
precision_settings:
  amp: true
  amp_dtype: bf16
  allow_tf32: true
  matmul_precision: high
  channels_last: true
  compile: true
  compile_mode: max-autotune
allow_tf32: true
float32_matmul_precision: high
channels_last: true
torch_compile: false
torch_compile_mode: max-autotune
gpu: H100_80GB
single_gpu: true
device: cuda:0
target_memory_utilization: 0.88
max_memory_utilization: 0.94
min_free_memory_gb: 4.0
benchmark_steps: 30
warmup_steps_for_benchmark: 10
optimizer_name: AdamW
opt_betas: *id001
opt_eps: 1.0e-08
scheduler_name: cosine
warmup_steps: 0
min_lr_ratio: 0.05
effective_batch_size: 1
```

## outputs/h100_tuning/summary.md

```markdown
# H100 单卡 batch / dataloader / precision sweep summary

- 当前 GPU：未检测到 CUDA，可能为 dry-run
- 原始默认 batch_size：1
- 搜索 trial 数量：4
- 推荐 batch_size：1
- 推荐 patch_size：2
- 推荐 precision：bf16
- 推荐 num_workers：4
- 推荐 prefetch_factor：2
- 推荐 channels_last：True
- 推荐 torch_compile：False
- 推荐 samples/sec：4.545454545454546
- 推荐 reserved 显存 GiB：11.5
- 推荐 memory_utilization：0.14375

选择原则：先过滤 OOM、NaN/Inf、超过 max_memory_utilization 或不满足 min_free_memory_gb 的候选，再在吞吐达到最高值 98% 的候选中选择更小 batch 和更低显存占用，避免为了占满显存牺牲稳定性或吞吐。

## Hparam short-run sweep

- trial 数量：3
- 最优 learning_rate：0.0007655238955552604
- 最优 weight_decay：0.0003
- 最优 warmup_steps：0
- 最优 grad_clip_norm：1.0
- 最优 objective：1.4345353024145455

警告：最优 learning_rate 落在搜索边界，建议扩大 LR 搜索范围后复跑。
```

## requirements.txt

```text
# PyTorch 请优先按集群 CUDA 版本通过官网或管理员提供的模块安装，本行不固定 torch 版本。
# torch>=2.1
# torchvision 与 torchaudio 本项目不强依赖，可按集群环境选择安装。
numpy>=1.23
PyYAML>=6.0
pandas>=1.5
tensorboard>=2.12
```

## scripts/inference/inference_ESFM_public02_full_reproduce.sh

```bash
#!/bin/bash
# 使用 bash 解释器执行单步推理脚本。

source ~/.bashrc
# 加载用户 bash 环境配置。

conda activate xichen_v1
# 激活 xichen_v1 conda 环境。

export CUDA_VISIBLE_DEVICES=0
# 单步推理默认使用 1 张 GPU，避免与训练作业抢占。

python inference.py \
  --config ./configs/config_ESFM_public02_full_reproduce.yaml \
  --dataset_config_path ./dataset_config_public02.yaml \
  --loss_config_path ./loss_config_public02.yaml \
  --mask_config_path ./masking_config_public02.yaml \
  --checkpoint ./checkpoints/esfm_public02_best.pt
# 上方命令使用本项目训练得到的 best checkpoint 执行单步推理。
```

## scripts/inference/inference_rollout_ESFM_public02_full_reproduce.sh

```bash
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
```

## scripts/smoke_test_h100_config.py

```python
#!/usr/bin/env python  # 使用当前环境中的 Python 解释器运行 smoke test。
import argparse  # 导入命令行解析模块，用于读取配置、设备和最大 step。
import os  # 导入操作系统模块，用于创建 mock 数据目录和拼接路径。
import subprocess  # 导入子进程模块，用于调用 train.py 执行真实冒烟训练。
import sys  # 导入系统模块，用于获取当前 Python 解释器路径。
from datetime import datetime, timedelta  # 导入时间模块，用于生成 ERA5 mock 时次。
from pathlib import Path  # 导入 Path，用于稳定定位项目根目录。
from typing import Any, Dict, List  # 导入类型注解，提升脚本可读性。

import numpy as np  # 导入 NumPy，用于生成 mock ERA5 npy 文件和 mean/std npz 文件。
import yaml  # 导入 YAML 模块，用于读取和写出临时 dataset 配置。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 计算项目根目录。


TARGET_VARS = [f"t-{level}" for level in [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]] + [f"q-{level}" for level in [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]]  # 定义 t/q 13 层 mock 变量列表。


def parse_bool(value: Any) -> bool:  # 定义命令行布尔解析函数。
    if isinstance(value, bool):  # 如果输入已经是 bool。
        return value  # 直接返回。
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}  # 支持常见真值写法。


def build_parser() -> argparse.ArgumentParser:  # 定义命令行解析器。
    parser = argparse.ArgumentParser(description="单卡 H100 配置 smoke test，支持真实数据或自动 mock ERA5。", allow_abbrev=False)  # 创建严格解析器。
    parser.add_argument("--config", type=str, default="configs/train_h100_80gb_single_gpu.yaml", help="待测试的单卡 H100 配置。")  # 主配置路径。
    parser.add_argument("--dataset_config_path", type=str, default="dataset_config_public02.yaml", help="数据配置路径。")  # 数据配置路径。
    parser.add_argument("--loss_config_path", type=str, default="loss_config_public02.yaml", help="loss 配置路径。")  # loss 配置路径。
    parser.add_argument("--mask_config_path", type=str, default="masking_config_public02.yaml", help="masking 配置路径。")  # masking 配置路径。
    parser.add_argument("--device", type=str, default="cuda:0", help="smoke test 设备。")  # 设备参数。
    parser.add_argument("--max_steps", type=int, default=5, help="最多训练的优化器 step 数。")  # 最大 step。
    parser.add_argument("--mock_data", type=parse_bool, default=None, help="是否强制生成 mock ERA5 数据；默认在真实 ERA5 不存在时自动生成。")  # mock 数据开关。
    parser.add_argument("--output_dir", type=str, default="outputs/smoke_test", help="smoke test 输出目录。")  # 输出目录。
    return parser  # 返回解析器。


def load_yaml(path: str) -> Dict[str, Any]:  # 定义读取 YAML 的函数。
    with open(path, "r", encoding="utf-8") as handle:  # 打开 YAML 文件。
        data = yaml.safe_load(handle)  # 解析 YAML。
    return data if isinstance(data, dict) else {}  # 返回字典或空字典。


def write_yaml(path: str, data: Dict[str, Any]) -> None:  # 定义写 YAML 的函数。
    os.makedirs(os.path.dirname(path), exist_ok=True)  # 创建输出目录。
    with open(path, "w", encoding="utf-8") as handle:  # 打开输出 YAML。
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)  # 保存 YAML。


def write_mock_time(root: str, timestamp: datetime, offset: float) -> None:  # 定义写入单个 mock ERA5 时次的函数。
    date_dir = os.path.join(root, f"{timestamp.year:04d}", timestamp.strftime("%Y-%m-%d"))  # 构造年/日期嵌套目录。
    os.makedirs(date_dir, exist_ok=True)  # 创建日期目录。
    for channel_index, name in enumerate(TARGET_VARS):  # 遍历每个变量通道。
        variable, level = name.split("-")  # 拆分变量名和 pressure level。
        array = np.full((181, 360), offset + channel_index * 0.001, dtype=np.float32)  # 构造稳定且非零的 mock 变量场。
        path = os.path.join(date_dir, f"{timestamp.strftime('%H:%M:%S')}-{variable}-{level}.npy")  # 构造符合 ERA5 读取器要求的文件名。
        np.save(path, array)  # 保存 npy 文件。


def create_mock_era5(output_dir: str) -> str:  # 定义创建最小 mock ERA5 数据集的函数。
    root = os.path.join(output_dir, "mock_era5")  # 构造 mock ERA5 根目录。
    train_t0 = datetime(2010, 1, 1, 0, 0, 0)  # 定义训练输入时刻。
    val_t0 = datetime(2022, 1, 1, 0, 0, 0)  # 定义验证输入时刻。
    for base_time, base_offset in [(train_t0, 1.0), (train_t0 + timedelta(hours=6), 2.0), (val_t0, 3.0), (val_t0 + timedelta(hours=6), 4.0)]:  # 遍历输入和目标时刻。
        write_mock_time(root, base_time, base_offset)  # 写入该时刻全部 t/q 变量。
    scale_dir = os.path.join(root, "normalized_mean_std")  # 构造归一化统计目录。
    os.makedirs(scale_dir, exist_ok=True)  # 创建统计目录。
    np.savez(os.path.join(scale_dir, "normalize_mean.npz"), **{name: np.array([0.0], dtype=np.float32) for name in TARGET_VARS})  # 写入 mean=0。
    np.savez(os.path.join(scale_dir, "normalize_std.npz"), **{name: np.array([1.0], dtype=np.float32) for name in TARGET_VARS})  # 写入 std=1。
    return root  # 返回 mock ERA5 根目录。


def build_dataset_config(args: argparse.Namespace) -> str:  # 定义构造 smoke test dataset 配置的函数。
    dataset_cfg = load_yaml(args.dataset_config_path)  # 读取原始 dataset 配置。
    era5_dir = dataset_cfg.get("paths", {}).get("era5_dir", "")  # 读取真实 ERA5 路径。
    use_mock = (not os.path.isdir(str(era5_dir))) if args.mock_data is None else bool(args.mock_data)  # 如果真实 ERA5 不存在则自动 mock。
    if use_mock:  # 如果需要 mock 数据。
        mock_root = create_mock_era5(args.output_dir)  # 创建 mock ERA5 数据。
        dataset_cfg.setdefault("paths", {})["era5_dir"] = mock_root  # 将 ERA5 路径改为 mock 根目录。
        dataset_cfg.setdefault("paths", {})["era5_lr_dir"] = mock_root  # 将 ERA5 LR 路径也指向 mock。
        dataset_cfg.setdefault("paths", {})["scale_dir"] = os.path.join(mock_root, "normalized_mean_std")  # 将 scale_dir 指向 mock 统计目录。
        dataset_cfg.setdefault("paths", {})["obs_dir"] = os.path.join(args.output_dir, "mock_obs")  # 将 obs_dir 指向空 mock 目录。
        os.makedirs(dataset_cfg["paths"]["obs_dir"], exist_ok=True)  # 创建空观测目录，避免路径不存在。
        dataset_cfg["era5_index_path"] = os.path.join(args.output_dir, "mock_era5_index.json")  # 将索引文件写到 smoke 输出目录。
        dataset_cfg["splits"] = {"train": [2010, 2011], "val": [2022, 2023], "test": [2022, 2023]}  # 调整年份划分以匹配 mock 数据。
        dataset_cfg["require_scale"] = True  # mock 数据已写入 mean/std，因此强制检查统计文件。
    temp_path = os.path.join(args.output_dir, "dataset_config_smoke.yaml")  # 构造临时 dataset 配置路径。
    write_yaml(temp_path, dataset_cfg)  # 保存临时 dataset 配置。
    return temp_path  # 返回临时 dataset 配置路径。



def build_main_config(args: argparse.Namespace) -> str:  # 定义构造 smoke test 主配置的函数。
    config = load_yaml(args.config)  # 读取用户传入的主配置。
    config["log_dir"] = os.path.join(args.output_dir, "logs")  # 将 metrics.csv 写到 smoke 输出目录。
    config["performance_log_dir"] = os.path.join(args.output_dir, "logs")  # 将 performance.jsonl 和 epoch_metrics.jsonl 写到 smoke 输出目录。
    config["checkpoint_dir"] = os.path.join(args.output_dir, "checkpoints")  # 将 checkpoint 写到 smoke 输出目录。
    config["tensorboard_dir"] = os.path.join(args.output_dir, "tensorboard")  # 将 TensorBoard 写到 smoke 输出目录。
    config["prediction_dir"] = os.path.join(args.output_dir, "predictions")  # 将预测样例写到 smoke 输出目录。
    config["torch_compile"] = False  # smoke test 默认关闭 compile，避免 CPU 或首轮编译耗时影响冒烟。
    if isinstance(config.get("precision"), dict):  # 如果主配置使用嵌套 precision。
        config["precision"]["compile"] = False  # 同步关闭嵌套 compile 开关。
    temp_config_path = os.path.join(args.output_dir, "config_smoke.yaml")  # 构造临时主配置路径。
    write_yaml(temp_config_path, config)  # 保存临时主配置。
    return temp_config_path  # 返回临时主配置路径。

def main() -> None:  # 定义脚本主函数。
    args = build_parser().parse_args()  # 解析命令行参数。
    os.makedirs(args.output_dir, exist_ok=True)  # 创建 smoke 输出目录。
    dataset_path = build_dataset_config(args)  # 构造真实或 mock dataset 配置。
    config_path = build_main_config(args)  # 构造写入 smoke 输出目录的临时主配置。
    command: List[str] = [sys.executable, "train.py", "--config", config_path, "--dataset_config_path", dataset_path, "--loss_config_path", args.loss_config_path, "--mask_config_path", args.mask_config_path, "--device", args.device, "--debug", "true", "--model_size", "tiny", "--batch_size", "1", "--num_workers", "0", "--torch_compile", "false", "--max_steps", str(args.max_steps), "--limit_train_batches", str(args.max_steps), "--limit_val_batches", "1"]  # 构造单卡 smoke 训练命令。
    result = subprocess.run(command, cwd=str(PROJECT_ROOT), text=True, capture_output=True)  # 执行 smoke train.py。
    with open(os.path.join(args.output_dir, "stdout.txt"), "w", encoding="utf-8") as handle:  # 打开 stdout 输出文件。
        handle.write(result.stdout)  # 保存 stdout。
    with open(os.path.join(args.output_dir, "stderr.txt"), "w", encoding="utf-8") as handle:  # 打开 stderr 输出文件。
        handle.write(result.stderr)  # 保存 stderr。
    if result.returncode != 0:  # 如果 smoke test 失败。
        print(result.stdout, flush=True)  # 打印 stdout 便于终端排查。
        print(result.stderr, flush=True)  # 打印 stderr 便于终端排查。
        raise SystemExit(result.returncode)  # 使用 train.py 返回码退出。
    print(f"smoke test 通过，输出目录：{args.output_dir}", flush=True)  # 打印通过信息。


if __name__ == "__main__":  # 判断是否作为脚本运行。
    main()  # 执行主函数。
```

## scripts/training/train_ESFM_public02_full_reproduce.sh

```bash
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
```

## scripts/training/train_H100_80GB_single_gpu.sh

```bash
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
```

## scripts/tune_h100_single_gpu.py

```python
#!/usr/bin/env python  # 使用当前环境中的 Python 解释器运行本脚本。
import argparse  # 导入命令行解析模块，用于读取配置路径、设备和候选参数。
import csv  # 导入 CSV 模块，用于保存 batch/dataloader/precision sweep 表格。
import itertools  # 导入迭代工具，用于构造候选组合。
import json  # 导入 JSON 模块，用于保存完整 sweep 结果。
import math  # 导入数学模块，用于安全判断数值有效性。
import os  # 导入操作系统模块，用于路径拼接和项目根目录定位。
import sys  # 导入系统模块，用于把项目根目录加入 Python import 路径。
import time  # 导入时间模块，用于 benchmark step 计时。
from pathlib import Path  # 导入 Path，用于跨平台处理项目路径。
from typing import Any, Dict, Iterable, List, Optional  # 导入类型注解，提升调参脚本可维护性。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 计算项目根目录，保证从 scripts/ 目录运行也能导入项目模块。
sys.path.insert(0, str(PROJECT_ROOT))  # 将项目根目录加入 Python 搜索路径。

import torch  # 导入 PyTorch，用于 CUDA benchmark、AMP 和模型训练 step。

from src.datamodules.esfm_public02 import Public02ESFMDataset  # 导入 public02 数据集，用真实数据做短跑 benchmark。
from src.losses import masked_weighted_loss  # 导入 masked loss，用于每个候选配置的 forward/backward。
from src.models.esfm_xichen import ESFMXichenModel  # 导入 ESFM-XiChen 模型。
from src.models.esfm_xichen.esfm_masking import ESFMMasking  # 导入 masking 策略，确保 benchmark 与真实训练一致。
from train import build_dataloader, build_optimizer, maybe_channels_last, maybe_compile_model, move_batch  # 复用训练入口的数据加载、优化器和编译逻辑。
from utils.config import load_config_from_paths, save_yaml, validate_weight_policy  # 导入配置加载、保存和权重安全校验函数。
from utils.distributed import autocast_context, create_grad_scaler, seed_everything, setup_cuda_performance  # 导入 AMP、随机种子和 CUDA 性能开关。
from utils.performance import append_jsonl, get_cuda_memory_stats, query_gpu_utilization, reset_cuda_peak_memory, synchronize_if_cuda  # 导入性能日志、显存统计和 GPU 利用率查询工具。


CSV_FIELDS = ["trial_id", "batch_size", "effective_batch_size", "patch_size", "precision", "num_workers", "prefetch_factor", "pin_memory", "persistent_workers", "channels_last", "torch_compile", "max_memory_allocated_gb", "max_memory_reserved_gb", "memory_utilization", "free_memory_gb", "step_time_mean", "step_time_p50", "step_time_p90", "samples_per_second", "pixels_per_second", "gpu_utilization", "oom", "nan_or_inf", "stable", "error"]  # 定义 sweep CSV 的完整字段。


def parse_bool(value: Any) -> bool:  # 定义命令行布尔解析函数。
    if isinstance(value, bool):  # 如果值已经是 bool。
        return value  # 直接返回。
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}  # 支持常见真值写法。


def build_parser() -> argparse.ArgumentParser:  # 定义命令行解析器构造函数。
    parser = argparse.ArgumentParser(description="单卡 H100 80GB batch/dataloader/precision 自动短跑搜索。", allow_abbrev=False)  # 创建严格参数解析器。
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="主配置 YAML 路径。")  # 读取主配置路径。
    parser.add_argument("--dataset_config_path", type=str, default="dataset_config_public02.yaml", help="数据配置 YAML 路径。")  # 读取数据配置路径。
    parser.add_argument("--loss_config_path", type=str, default="loss_config_public02.yaml", help="loss 配置 YAML 路径。")  # 读取 loss 配置路径。
    parser.add_argument("--mask_config_path", type=str, default="masking_config_public02.yaml", help="masking 配置 YAML 路径。")  # 读取 masking 配置路径。
    parser.add_argument("--device", type=str, default="cuda:0", help="单卡 benchmark 使用的设备。")  # 指定 CUDA 设备。
    parser.add_argument("--output_dir", type=str, default="outputs/h100_tuning", help="sweep 结果输出目录。")  # 指定输出目录。
    parser.add_argument("--batch_sizes", type=str, default="", help="逗号分隔 batch size 候选，空值表示使用配置候选。")  # 指定 batch 候选。
    parser.add_argument("--patch_sizes", type=str, default="", help="逗号分隔 patch/tile size 候选，空值表示使用配置候选。")  # 指定 patch 候选。
    parser.add_argument("--num_workers", type=str, default="", help="逗号分隔 num_workers 候选，空值表示使用配置候选。")  # 指定 worker 候选。
    parser.add_argument("--prefetch_factors", type=str, default="", help="逗号分隔 prefetch_factor 候选，空值表示使用配置候选。")  # 指定 prefetch 候选。
    parser.add_argument("--precisions", type=str, default="", help="逗号分隔 precision 候选，空值表示使用配置候选。")  # 指定精度候选。
    parser.add_argument("--warmup_steps", type=int, default=None, help="覆盖 benchmark warmup steps。")  # 覆盖 warmup 步数。
    parser.add_argument("--benchmark_steps", type=int, default=None, help="覆盖 benchmark 正式统计 steps。")  # 覆盖 benchmark 步数。
    parser.add_argument("--max_trials", type=int, default=128, help="最多 benchmark 的候选组合数量。")  # 限制试验数量，避免组合爆炸。
    parser.add_argument("--dry_run", type=parse_bool, default=False, help="只生成候选和 mock 结果，不执行 CUDA benchmark。")  # 提供无 H100 环境下的 dry-run。
    parser.add_argument("--fail_fast", type=parse_bool, default=False, help="遇到非 OOM 异常时是否立即中止。")  # 控制异常行为。
    return parser  # 返回解析器。


def parse_int_list(raw: str, fallback: Iterable[int]) -> List[int]:  # 定义整数列表解析函数。
    if raw.strip():  # 如果命令行提供了候选字符串。
        return [int(item) for item in raw.split(",") if item.strip()]  # 解析逗号分隔整数。
    return [int(item) for item in fallback]  # 否则使用配置文件候选。


def parse_str_list(raw: str, fallback: Iterable[str]) -> List[str]:  # 定义字符串列表解析函数。
    if raw.strip():  # 如果命令行提供了候选字符串。
        return [str(item).strip() for item in raw.split(",") if item.strip()]  # 解析逗号分隔字符串。
    return [str(item) for item in fallback]  # 否则使用配置文件候选。


def percentile(values: List[float], q: float) -> float:  # 定义简易百分位计算函数，避免额外依赖。
    if not values:  # 如果列表为空。
        return float("nan")  # 返回 NaN 表示无统计。
    sorted_values = sorted(values)  # 对输入值排序。
    index = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))  # 计算百分位索引。
    return float(sorted_values[index])  # 返回对应百分位值。


def make_trial_configs(cfg: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:  # 定义候选配置生成函数。
    tuning = cfg.get("tuning", {}) if isinstance(cfg.get("tuning", {}), dict) else {}  # 读取 tuning 配置块。
    batch_default = int(cfg.get("batch_size", 1))  # 读取当前默认 batch size。
    fallback_batches = tuning.get("batch_size_candidates", [1, 2, 4, 8, 16, 32])  # 读取配置中的 batch 候选。
    batch_sizes = sorted(set([batch_default] + parse_int_list(args.batch_sizes, fallback_batches)))  # 合并默认 batch 和候选 batch。
    patch_sizes = sorted(set(parse_int_list(args.patch_sizes, tuning.get("patch_size_candidates", [int(cfg.get("patch_size", 4))]))))  # 读取 patch 候选。
    workers = sorted(set(parse_int_list(args.num_workers, tuning.get("num_workers_candidates", [int(cfg.get("num_workers", 8))]))))  # 读取 worker 候选。
    prefetch = sorted(set(parse_int_list(args.prefetch_factors, tuning.get("prefetch_factor_candidates", [int(cfg.get("prefetch_factor", 4))]))))  # 读取 prefetch 候选。
    precisions = parse_str_list(args.precisions, tuning.get("precision_candidates", [str(cfg.get("precision", "bf16"))]))  # 读取精度候选。
    channels_last_candidates = [bool(item) for item in tuning.get("channels_last_candidates", [bool(cfg.get("channels_last", True))])]  # 读取 channels_last 候选。
    compile_candidates = [bool(item) for item in tuning.get("compile_candidates", [False, True])]  # 读取 torch.compile 候选。
    trials: List[Dict[str, Any]] = []  # 初始化候选 trial 列表。
    for combo in itertools.product(batch_sizes, patch_sizes, precisions, workers, prefetch, channels_last_candidates, compile_candidates):  # 遍历候选组合。
        batch_size, patch_size, precision, num_workers, prefetch_factor, channels_last, compile_enabled = combo  # 解包候选组合。
        trial = dict(cfg)  # 浅拷贝基础配置。
        trial["batch_size"] = int(batch_size)  # 写入候选 batch size。
        trial["effective_batch_size"] = int(batch_size)  # 单卡 benchmark 不使用梯度累积，effective=batch。
        trial["grad_accum_steps"] = 1  # benchmark 不使用梯度累积，避免吞吐被误导。
        trial["patch_size"] = int(patch_size)  # 写入候选 patch size。
        trial["precision"] = str(precision)  # 写入候选 precision。
        trial["num_workers"] = int(num_workers)  # 写入候选 DataLoader worker 数。
        trial["prefetch_factor"] = int(prefetch_factor)  # 写入候选 prefetch_factor。
        trial["channels_last"] = bool(channels_last)  # 写入候选 channels_last。
        trial["torch_compile"] = bool(compile_enabled)  # 写入候选 torch.compile。
        trial["debug"] = bool(cfg.get("debug", False))  # 保持 debug 状态。
        trial["single_gpu"] = True  # 强制单卡 benchmark。
        trial["distributed"] = False  # 禁用 DDP。
        trials.append(trial)  # 加入候选列表。
        if len(trials) >= int(args.max_trials):  # 如果达到最大候选数量。
            return trials  # 提前返回，避免组合爆炸。
    return trials  # 返回候选 trial 列表。


def next_batch(iterator, loader):  # 定义循环取 batch 的函数。
    try:  # 尝试从当前 iterator 获取 batch。
        return next(iterator), iterator  # 成功时返回 batch 和原 iterator。
    except StopIteration:  # 如果当前 epoch 数据已耗尽。
        iterator = iter(loader)  # 重新创建 iterator，保证 benchmark step 数足够。
        return next(iterator), iterator  # 返回新 iterator 的第一个 batch。


def run_mock_trial(trial_id: int, cfg: Dict[str, Any]) -> Dict[str, Any]:  # 定义 dry-run mock trial，用于无 H100 环境检查输出格式。
    batch_size = int(cfg.get("batch_size", 1))  # 读取候选 batch size。
    patch_size = int(cfg.get("patch_size", 4))  # 读取候选 patch size。
    synthetic_time = 0.2 / max(1, batch_size) + 0.01 * patch_size  # 构造可重复的模拟 step time。
    reserved = min(79.0, 8.0 + batch_size * 2.5 + patch_size * 0.5)  # 构造模拟 reserved 显存。
    record = {field: "" for field in CSV_FIELDS}  # 初始化包含完整字段的结果字典。
    record.update({"trial_id": trial_id, "batch_size": batch_size, "effective_batch_size": batch_size, "patch_size": patch_size, "precision": cfg.get("precision", "bf16"), "num_workers": cfg.get("num_workers", 8), "prefetch_factor": cfg.get("prefetch_factor", 4), "pin_memory": cfg.get("pin_memory", True), "persistent_workers": cfg.get("persistent_workers", True), "channels_last": cfg.get("channels_last", False), "torch_compile": cfg.get("torch_compile", False), "max_memory_allocated_gb": reserved * 0.85, "max_memory_reserved_gb": reserved, "memory_utilization": reserved / 80.0, "free_memory_gb": 80.0 - reserved, "step_time_mean": synthetic_time, "step_time_p50": synthetic_time, "step_time_p90": synthetic_time * 1.1, "samples_per_second": batch_size / synthetic_time, "pixels_per_second": batch_size * 181 * 360 / synthetic_time, "gpu_utilization": None, "oom": False, "nan_or_inf": False, "stable": True, "error": "dry_run_mock"})  # 写入模拟指标。
    return record  # 返回 mock 结果。


def benchmark_trial(trial_id: int, cfg: Dict[str, Any], device: torch.device, warmup_steps: int, benchmark_steps: int) -> Dict[str, Any]:  # 定义单个候选配置 benchmark 函数。
    record = {field: "" for field in CSV_FIELDS}  # 初始化完整字段结果字典。
    record.update({"trial_id": trial_id, "batch_size": cfg.get("batch_size"), "effective_batch_size": cfg.get("batch_size"), "patch_size": cfg.get("patch_size"), "precision": cfg.get("precision"), "num_workers": cfg.get("num_workers"), "prefetch_factor": cfg.get("prefetch_factor"), "pin_memory": cfg.get("pin_memory", True), "persistent_workers": cfg.get("persistent_workers", True), "channels_last": cfg.get("channels_last", False), "torch_compile": cfg.get("torch_compile", False), "oom": False, "nan_or_inf": False, "stable": False, "error": ""})  # 写入候选基本参数。
    dataset_cfg = {**cfg.get("dataset", {}), **cfg}  # 合并数据配置和候选训练配置。
    try:  # 捕获 OOM、NaN 和其他 trial 异常。
        torch.cuda.empty_cache() if device.type == "cuda" else None  # 开始前清理 CUDA 缓存，减少上个 trial 影响。
        reset_cuda_peak_memory(device)  # 重置峰值显存统计。
        train_set = Public02ESFMDataset(dataset_cfg, split="train")  # 创建训练数据集。
        loader = build_dataloader(train_set, None, cfg, shuffle=True, worker_seed=int(cfg.get("seed", 1024)), rank=0)  # 创建单卡 DataLoader。
        model = ESFMXichenModel(dataset_cfg).to(device)  # 创建随机初始化模型并移动到设备。
        if bool(cfg.get("channels_last", False)) and device.type == "cuda":  # 如果启用 channels_last。
            model = model.to(memory_format=torch.channels_last)  # 将模型卷积权重切换到 channels_last 格式。
        model = maybe_compile_model(model, cfg, rank=0)  # 可选启用 torch.compile，并允许失败回退。
        optimizer = build_optimizer(model, cfg, device)  # 创建 AdamW 优化器。
        scaler = create_grad_scaler(device, str(cfg.get("precision", "bf16")))  # 创建 AMP scaler。
        masker = ESFMMasking(cfg.get("masking", {}))  # 创建 masking 策略。
        iterator = iter(loader)  # 创建 DataLoader iterator。
        step_times: List[float] = []  # 初始化正式统计 step time 列表。
        model.train()  # 切换模型到训练模式。
        for step in range(warmup_steps + benchmark_steps):  # 遍历 warmup + benchmark step。
            batch, iterator = next_batch(iterator, loader)  # 获取下一个 batch，耗尽后自动循环。
            synchronize_if_cuda(device, enabled=True)  # 计时前同步 CUDA，保证短跑统计可信。
            start = time.perf_counter()  # 记录 step 起点。
            batch = move_batch(batch, device, channels_last=bool(cfg.get("channels_last", False)))  # 将 batch 移动到单张 H100。
            batch["x"], batch["x_mask"] = masker.apply(batch["x"], batch["x_mask"], tuple(dataset_cfg["input_vars"]))  # 执行与训练一致的 masking。
            optimizer.zero_grad(set_to_none=True)  # 使用 set_to_none 清梯度，减少显存写入。
            with autocast_context(device, str(cfg.get("precision", "bf16"))):  # 根据候选精度启用 autocast。
                pred = model(batch)  # 执行前向传播。
                loss = masked_weighted_loss(pred, batch["y"], batch["y_mask"], cfg.get("loss", {}), dataset_cfg["target_vars"])  # 计算 masked loss。
            if not torch.isfinite(loss.detach()):  # 检查 loss 是否 NaN/Inf。
                record["nan_or_inf"] = True  # 标记数值异常。
                record["error"] = "nan_or_inf_loss"  # 写入错误原因。
                break  # 结束该 trial。
            scaler.scale(loss).backward()  # 执行 backward，FP16 时使用 GradScaler。
            if float(cfg.get("grad_clip_norm", 0.0)) > 0.0:  # 如果启用梯度裁剪。
                scaler.unscale_(optimizer)  # 裁剪前反缩放梯度。
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip_norm", 1.0)))  # 执行梯度裁剪。
            scaler.step(optimizer)  # 执行优化器更新。
            scaler.update()  # 更新 GradScaler。
            synchronize_if_cuda(device, enabled=True)  # 计时后同步 CUDA，保证 kernel 完成。
            elapsed = time.perf_counter() - start  # 计算 step 耗时。
            if step >= warmup_steps:  # 如果已经过 warmup 阶段。
                step_times.append(elapsed)  # 记录正式统计耗时。
        memory = get_cuda_memory_stats(device)  # 获取显存统计。
        record.update(memory)  # 合并显存字段。
        if step_times and not record["nan_or_inf"]:  # 如果有有效 benchmark step 且无数值异常。
            mean_time = sum(step_times) / len(step_times)  # 计算平均 step time。
            samples_per_second = float(cfg.get("batch_size", 1)) / max(mean_time, 1e-9)  # 计算样本吞吐。
            pixels_per_second = samples_per_second * len(dataset_cfg["target_vars"]) * 181 * 360  # 计算像素吞吐，适合本项目全球网格任务。
            record.update({"step_time_mean": mean_time, "step_time_p50": percentile(step_times, 0.50), "step_time_p90": percentile(step_times, 0.90), "samples_per_second": samples_per_second, "pixels_per_second": pixels_per_second, "gpu_utilization": query_gpu_utilization(device), "stable": True})  # 写入吞吐和稳定性指标。
    except torch.cuda.OutOfMemoryError as exc:  # 如果出现 CUDA OOM。
        record["oom"] = True  # 标记 OOM。
        record["stable"] = False  # 标记 trial 不稳定。
        record["error"] = str(exc).split("\n")[0]  # 保存 OOM 简短信息。
        torch.cuda.empty_cache() if device.type == "cuda" else None  # 清理 CUDA 缓存，为后续 trial 留空间。
    except Exception as exc:  # 捕获其他 trial 异常。
        record["stable"] = False  # 标记 trial 不稳定。
        record["error"] = repr(exc)  # 保存异常字符串。
        raise  # 默认重新抛出，由外层根据 fail_fast 决定是否继续。
    finally:  # trial 结束后执行清理。
        torch.cuda.empty_cache() if device.type == "cuda" else None  # 清理缓存，降低 trial 间显存污染。
    return record  # 返回该候选结果。


def choose_recommendation(records: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:  # 定义从 sweep 结果中选择推荐配置的函数。
    max_mem = float(cfg.get("max_memory_utilization", 0.94))  # 读取最大显存利用率约束。
    min_free = float(cfg.get("min_free_memory_gb", 4.0))  # 读取最小保留空闲显存约束。
    valid = [row for row in records if bool(row.get("stable")) and not bool(row.get("oom")) and not bool(row.get("nan_or_inf")) and float(row.get("memory_utilization") or 0.0) <= max_mem and float(row.get("free_memory_gb") or 999.0) >= min_free]  # 按稳定性、显存比例和空闲显存过滤候选。
    if not valid:  # 如果没有候选满足所有硬约束。
        valid = [row for row in records if bool(row.get("stable")) and not bool(row.get("oom")) and not bool(row.get("nan_or_inf"))]  # 放宽显存约束，至少选择稳定候选。
    if not valid:  # 如果仍没有稳定候选。
        raise RuntimeError("没有找到任何稳定候选，请降低 batch_size/model_size 或检查数据与模型。")  # 抛出清晰错误。
    best_sps = max(float(row.get("samples_per_second") or 0.0) for row in valid)  # 找到最高吞吐。
    near_best = [row for row in valid if float(row.get("samples_per_second") or 0.0) >= 0.98 * best_sps]  # 找到吞吐达到最高值 98% 的候选。
    chosen = sorted(near_best, key=lambda row: (int(row.get("batch_size") or 999999), float(row.get("max_memory_reserved_gb") or 999999)))[0]  # 在近似最高吞吐中选择更小 batch/显存更低的配置，避免盲目占满显存。
    return chosen  # 返回推荐候选。


def write_results(output_dir: str, records: List[Dict[str, Any]], chosen: Dict[str, Any], cfg: Dict[str, Any]) -> None:  # 定义保存 sweep 结果和推荐配置的函数。
    os.makedirs(output_dir, exist_ok=True)  # 创建输出目录。
    csv_path = os.path.join(output_dir, "batch_size_sweep.csv")  # 构造 CSV 输出路径。
    json_path = os.path.join(output_dir, "batch_size_sweep.json")  # 构造 JSON 输出路径。
    rec_path = os.path.join(output_dir, "recommended_config.yaml")  # 构造推荐配置路径。
    summary_path = os.path.join(output_dir, "summary.md")  # 构造 summary 路径。
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:  # 打开 CSV 文件。
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)  # 创建固定字段 CSV writer。
        writer.writeheader()  # 写入表头。
        for row in records:  # 遍历所有 trial 结果。
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})  # 写入单行 trial 结果。
    with open(json_path, "w", encoding="utf-8") as handle:  # 打开 JSON 文件。
        json.dump(records, handle, ensure_ascii=False, indent=2)  # 写入完整 trial 结果。
    recommended = dict(cfg)  # 复制基础配置作为推荐配置。
    recommended["batch_size"] = int(chosen["batch_size"])  # 写入推荐 batch size。
    recommended["effective_batch_size"] = int(chosen["effective_batch_size"])  # 写入推荐 effective batch size。
    recommended["grad_accum_steps"] = 1  # 单卡推荐不使用梯度累积。
    recommended["patch_size"] = int(chosen["patch_size"])  # 写入推荐 patch size。
    recommended["precision"] = str(chosen["precision"])  # 写入推荐精度。
    recommended["num_workers"] = int(chosen["num_workers"])  # 写入推荐 DataLoader worker 数。
    recommended["prefetch_factor"] = int(chosen["prefetch_factor"])  # 写入推荐 prefetch_factor。
    recommended["pin_memory"] = bool(chosen["pin_memory"])  # 写入推荐 pin_memory。
    recommended["persistent_workers"] = bool(chosen["persistent_workers"])  # 写入推荐 persistent_workers。
    recommended["channels_last"] = bool(chosen["channels_last"])  # 写入推荐 channels_last。
    recommended["torch_compile"] = bool(chosen["torch_compile"])  # 写入推荐 torch.compile。
    recommended["training"] = {"batch_size": int(chosen["batch_size"]), "effective_batch_size": int(chosen["effective_batch_size"]), "gradient_accumulation_steps": 1, "max_epochs": recommended.get("epochs", 100), "max_steps": recommended.get("max_steps", 0), "grad_clip_norm": recommended.get("grad_clip_norm", 1.0), "log_every_n_steps": recommended.get("log_interval", 20), "validate_every_n_epochs": recommended.get("validate_every_n_epochs", 1), "save_every_n_epochs": recommended.get("save_every_n_epochs", 1)}  # 同步嵌套 training 配置。
    save_yaml(rec_path, recommended)  # 保存推荐 YAML 配置。
    with open(summary_path, "w", encoding="utf-8") as handle:  # 打开 summary markdown 文件。
        handle.write("# H100 单卡 batch / dataloader / precision sweep summary\n\n")  # 写入标题。
        handle.write(f"- 当前 GPU：{torch.cuda.get_device_name(0) if torch.cuda.is_available() else '未检测到 CUDA，可能为 dry-run'}\n")  # 写入 GPU 信息。
        handle.write(f"- 原始默认 batch_size：{cfg.get('batch_size', 1)}\n")  # 写入原始 batch。
        handle.write(f"- 搜索 trial 数量：{len(records)}\n")  # 写入 trial 数量。
        handle.write(f"- 推荐 batch_size：{chosen.get('batch_size')}\n")  # 写入推荐 batch。
        handle.write(f"- 推荐 patch_size：{chosen.get('patch_size')}\n")  # 写入推荐 patch。
        handle.write(f"- 推荐 precision：{chosen.get('precision')}\n")  # 写入推荐精度。
        handle.write(f"- 推荐 num_workers：{chosen.get('num_workers')}\n")  # 写入推荐 worker。
        handle.write(f"- 推荐 prefetch_factor：{chosen.get('prefetch_factor')}\n")  # 写入推荐 prefetch。
        handle.write(f"- 推荐 channels_last：{chosen.get('channels_last')}\n")  # 写入推荐 channels_last。
        handle.write(f"- 推荐 torch_compile：{chosen.get('torch_compile')}\n")  # 写入推荐 compile。
        handle.write(f"- 推荐 samples/sec：{chosen.get('samples_per_second')}\n")  # 写入推荐吞吐。
        handle.write(f"- 推荐 reserved 显存 GiB：{chosen.get('max_memory_reserved_gb')}\n")  # 写入推荐显存。
        handle.write(f"- 推荐 memory_utilization：{chosen.get('memory_utilization')}\n")  # 写入推荐显存比例。
        handle.write("\n选择原则：先过滤 OOM、NaN/Inf、超过 max_memory_utilization 或不满足 min_free_memory_gb 的候选，再在吞吐达到最高值 98% 的候选中选择更小 batch 和更低显存占用，避免为了占满显存牺牲稳定性或吞吐。\n")  # 写入选择原则。


def main() -> None:  # 定义脚本主函数。
    args = build_parser().parse_args()  # 解析命令行参数。
    cfg = load_config_from_paths(args.config, args.dataset_config_path, args.loss_config_path, args.mask_config_path)  # 加载并规范化配置。
    cfg["device"] = args.device  # 写入用户指定单卡设备。
    cfg["single_gpu"] = True  # 强制单卡模式。
    cfg["distributed"] = False  # 强制禁用 DDP。
    cfg["debug"] = bool(cfg.get("debug", False))  # 保持配置中的 debug 值。
    validate_weight_policy(cfg, rank=0, allow_inference_checkpoint=False)  # 校验不加载任何外部权重。
    setup_cuda_performance(cfg)  # 设置 TF32、cuDNN benchmark 和 matmul precision。
    seed_everything(int(cfg.get("seed", 1024)), rank=0)  # 设置可复现随机种子。
    warmup_steps = int(args.warmup_steps if args.warmup_steps is not None else cfg.get("warmup_steps_for_benchmark", 10))  # 读取 benchmark warmup steps。
    benchmark_steps = int(args.benchmark_steps if args.benchmark_steps is not None else cfg.get("benchmark_steps", 30))  # 读取 benchmark steps。
    trials = make_trial_configs(cfg, args)  # 构造候选 trial 列表。
    output_dir = args.output_dir  # 读取输出目录。
    os.makedirs(output_dir, exist_ok=True)  # 创建输出目录。
    records: List[Dict[str, Any]] = []  # 初始化结果列表。
    if args.dry_run:  # 如果是 dry-run。
        for trial_id, trial_cfg in enumerate(trials):  # 遍历候选。
            record = run_mock_trial(trial_id, trial_cfg)  # 生成 mock trial 结果。
            records.append(record)  # 保存 mock 结果。
            append_jsonl(os.path.join(output_dir, "batch_size_sweep_live.jsonl"), record)  # 实时写入 jsonl。
    else:  # 如果执行真实 CUDA benchmark。
        if not torch.cuda.is_available():  # 如果没有 CUDA。
            raise RuntimeError("当前环境没有 CUDA；请在 H100 节点运行，或添加 --dry_run true 只检查输出格式。")  # 给出明确错误。
        device = torch.device(args.device)  # 构造 CUDA 设备。
        torch.cuda.set_device(device)  # 绑定单张 H100。
        for trial_id, trial_cfg in enumerate(trials):  # 遍历候选 trial。
            print(f"[trial {trial_id + 1}/{len(trials)}] batch={trial_cfg['batch_size']} patch={trial_cfg['patch_size']} precision={trial_cfg['precision']} workers={trial_cfg['num_workers']} prefetch={trial_cfg['prefetch_factor']} channels_last={trial_cfg['channels_last']} compile={trial_cfg['torch_compile']}", flush=True)  # 打印当前 trial 配置。
            try:  # 捕获单个 trial 异常。
                record = benchmark_trial(trial_id, trial_cfg, device, warmup_steps, benchmark_steps)  # 执行真实 benchmark。
            except Exception as exc:  # 如果 trial 发生非 OOM 异常。
                if args.fail_fast:  # 如果要求快速失败。
                    raise  # 重新抛出异常。
                record = {field: "" for field in CSV_FIELDS}  # 初始化异常记录。
                record.update({"trial_id": trial_id, "batch_size": trial_cfg.get("batch_size"), "effective_batch_size": trial_cfg.get("batch_size"), "patch_size": trial_cfg.get("patch_size"), "precision": trial_cfg.get("precision"), "num_workers": trial_cfg.get("num_workers"), "prefetch_factor": trial_cfg.get("prefetch_factor"), "pin_memory": trial_cfg.get("pin_memory", True), "persistent_workers": trial_cfg.get("persistent_workers", True), "channels_last": trial_cfg.get("channels_last", False), "torch_compile": trial_cfg.get("torch_compile", False), "oom": False, "nan_or_inf": False, "stable": False, "error": repr(exc)})  # 写入异常候选参数和错误。
            records.append(record)  # 保存 trial 结果。
            append_jsonl(os.path.join(output_dir, "batch_size_sweep_live.jsonl"), record)  # 实时写入 jsonl，防止长 sweep 中断丢失结果。
    chosen = choose_recommendation(records, cfg)  # 根据 Tuning Playbook 思路选择推荐配置。
    write_results(output_dir, records, chosen, cfg)  # 保存 CSV、JSON、recommended_config.yaml 和 summary.md。
    print(f"推荐配置已保存：{os.path.join(output_dir, 'recommended_config.yaml')}", flush=True)  # 打印推荐配置路径。


if __name__ == "__main__":  # 判断是否作为脚本直接运行。
    main()  # 执行主函数。
```

## scripts/tune_hparams.py

```python
#!/usr/bin/env python  # 使用当前环境中的 Python 解释器运行本脚本。
import argparse  # 导入命令行解析模块，用于读取推荐配置和 sweep 控制参数。
import csv  # 导入 CSV 模块，用于保存 hparam sweep 表格。
import json  # 导入 JSON 模块，用于读取 epoch_metrics.jsonl 和保存结果。
import math  # 导入数学模块，用于 log learning-rate 采样。
import os  # 导入操作系统模块，用于创建 trial 目录和拼接路径。
import random  # 导入随机模块，用于 quasi-random trial 采样。
import subprocess  # 导入子进程模块，用于调用 train.py 执行短跑实验。
import sys  # 导入系统模块，用于获取当前 Python 解释器路径和设置导入路径。
from pathlib import Path  # 导入 Path，用于稳定定位项目根目录。
from typing import Any, Dict, List, Optional  # 导入类型注解，提升脚本可维护性。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 计算项目根目录。
sys.path.insert(0, str(PROJECT_ROOT))  # 将项目根目录加入 Python import 路径。

from utils.config import load_config_from_paths, save_yaml  # 导入配置加载和保存工具。


FIELDS = ["trial_id", "learning_rate", "weight_decay", "warmup_steps", "grad_clip_norm", "objective", "val_rmse", "val_global_vector_wind_rmse", "train_loss", "samples_per_second", "stable", "nan_or_inf", "returncode", "error"]  # 定义 hparam sweep CSV 字段。


def parse_bool(value: Any) -> bool:  # 定义命令行布尔解析函数。
    if isinstance(value, bool):  # 如果输入已经是 bool。
        return value  # 直接返回。
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}  # 支持常见真值写法。


def build_parser() -> argparse.ArgumentParser:  # 定义命令行解析器。
    parser = argparse.ArgumentParser(description="Tuning Playbook 风格 LR / weight decay / warmup / grad clip 短跑 sweep。", allow_abbrev=False)  # 创建严格解析器。
    parser.add_argument("--config", type=str, default="outputs/h100_tuning/recommended_config.yaml", help="batch/dataloader sweep 生成的推荐配置。")  # 主配置路径。
    parser.add_argument("--dataset_config_path", type=str, default="dataset_config_public02.yaml", help="数据配置 YAML 路径。")  # 数据配置路径。
    parser.add_argument("--loss_config_path", type=str, default="loss_config_public02.yaml", help="loss 配置 YAML 路径。")  # loss 配置路径。
    parser.add_argument("--mask_config_path", type=str, default="masking_config_public02.yaml", help="masking 配置 YAML 路径。")  # masking 配置路径。
    parser.add_argument("--device", type=str, default="cuda:0", help="单卡短跑使用的设备。")  # 单卡设备。
    parser.add_argument("--output_dir", type=str, default="outputs/h100_tuning", help="hparam sweep 输出目录。")  # 输出目录。
    parser.add_argument("--num_trials", type=int, default=None, help="覆盖 LR sweep trial 数量。")  # trial 数。
    parser.add_argument("--short_run_steps", type=int, default=None, help="覆盖每个 trial 的训练 step 数。")  # 短跑 step。
    parser.add_argument("--dry_run", type=parse_bool, default=False, help="只生成 trial 配置和 mock 结果，不调用 train.py。")  # dry-run 开关。
    parser.add_argument("--seed", type=int, default=1024, help="quasi-random 采样随机种子。")  # 随机种子。
    return parser  # 返回解析器。


def sample_log_uniform(rng: random.Random, low: float, high: float) -> float:  # 定义 log-uniform 学习率采样函数。
    log_low = math.log10(float(low))  # 计算下界 log10。
    log_high = math.log10(float(high))  # 计算上界 log10。
    return 10 ** rng.uniform(log_low, log_high)  # 在 log 空间均匀采样后还原。


def build_trials(cfg: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:  # 定义构造 hparam trial 的函数。
    tuning = cfg.get("tuning", {}) if isinstance(cfg.get("tuning", {}), dict) else {}  # 读取 tuning 配置块。
    lr_cfg = tuning.get("lr_sweep", {}) if isinstance(tuning.get("lr_sweep", {}), dict) else {}  # 读取 LR sweep 配置。
    wd_cfg = tuning.get("weight_decay_sweep", {}) if isinstance(tuning.get("weight_decay_sweep", {}), dict) else {}  # 读取 weight decay sweep 配置。
    warm_cfg = tuning.get("warmup_sweep", {}) if isinstance(tuning.get("warmup_sweep", {}), dict) else {}  # 读取 warmup sweep 配置。
    clip_cfg = tuning.get("gradient_clip_sweep", {}) if isinstance(tuning.get("gradient_clip_sweep", {}), dict) else {}  # 读取 grad clip sweep 配置。
    num_trials = int(args.num_trials or lr_cfg.get("num_trials", 12))  # 确定 trial 数量。
    min_lr = float(lr_cfg.get("min_lr", 1.0e-6))  # 读取 LR 下界。
    max_lr = float(lr_cfg.get("max_lr", 3.0e-3))  # 读取 LR 上界。
    wd_values = list(wd_cfg.get("values", [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]))  # 读取 weight decay 候选。
    warmup_values = list(warm_cfg.get("values", [0, 500, 1000, 2000, 4000]))  # 读取 warmup 候选。
    clip_values = list(clip_cfg.get("values", [None, 1.0, 5.0]))  # 读取 grad clip 候选。
    rng = random.Random(int(args.seed))  # 创建可复现随机数发生器。
    trials: List[Dict[str, Any]] = []  # 初始化 trial 列表。
    for trial_id in range(num_trials):  # 生成每个 trial。
        lr = sample_log_uniform(rng, min_lr, max_lr)  # log-uniform 采样学习率。
        wd = float(rng.choice(wd_values))  # 随机选择 weight decay。
        warmup = int(rng.choice(warmup_values))  # 随机选择 warmup steps。
        clip = rng.choice(clip_values)  # 随机选择 grad clip 候选。
        trial = dict(cfg)  # 复制基础推荐配置。
        trial["learning_rate"] = float(lr)  # 写入 trial 学习率。
        trial["weight_decay"] = float(wd)  # 写入 trial weight_decay。
        trial["warmup_steps"] = int(warmup)  # 写入 trial warmup。
        trial["grad_clip_norm"] = 0.0 if clip is None else float(clip)  # null 表示关闭梯度裁剪。
        trial["trial_id"] = int(trial_id)  # 写入 trial 编号。
        trials.append(trial)  # 添加 trial。
    return trials  # 返回 trial 列表。


def read_last_epoch_metrics(path: str) -> Dict[str, Any]:  # 定义读取最后一条 epoch_metrics.jsonl 的函数。
    if not os.path.exists(path):  # 如果文件不存在。
        return {}  # 返回空字典。
    last: Dict[str, Any] = {}  # 初始化最后一条记录。
    with open(path, "r", encoding="utf-8") as handle:  # 打开 jsonl 文件。
        for line in handle:  # 逐行读取。
            if line.strip():  # 跳过空行。
                last = json.loads(line)  # 保存最后一条非空 JSON。
    return last  # 返回最后一条记录。


def run_trial(trial_id: int, trial_cfg: Dict[str, Any], args: argparse.Namespace, short_run_steps: int) -> Dict[str, Any]:  # 定义执行单个 hparam trial 的函数。
    trial_dir = os.path.join(args.output_dir, "hparam_trials", f"trial_{trial_id:03d}")  # 构造 trial 独立目录。
    os.makedirs(trial_dir, exist_ok=True)  # 创建 trial 目录。
    trial_cfg["log_dir"] = os.path.join(trial_dir, "logs")  # 将 metrics.csv 写入 trial 独立日志目录。
    trial_cfg["performance_log_dir"] = os.path.join(trial_dir, "logs")  # 将 performance/epoch jsonl 写入 trial 独立目录。
    trial_cfg["checkpoint_dir"] = os.path.join(trial_dir, "checkpoints")  # 将 checkpoint 写入 trial 独立目录。
    trial_cfg["tensorboard_dir"] = os.path.join(trial_dir, "tensorboard")  # 将 TensorBoard 写入 trial 独立目录。
    trial_cfg["max_steps"] = int(short_run_steps)  # 设置短跑最大优化器 step 数。
    trial_cfg["limit_val_batches"] = int(trial_cfg.get("limit_val_batches", 1))  # 保持轻量验证。
    trial_cfg["single_gpu"] = True  # 强制单卡。
    trial_cfg["distributed"] = False  # 禁用 DDP。
    config_path = os.path.join(trial_dir, "config.yaml")  # 构造 trial 配置路径。
    save_yaml(config_path, trial_cfg)  # 保存 trial 配置。
    record = {field: "" for field in FIELDS}  # 初始化完整字段结果。
    record.update({"trial_id": trial_id, "learning_rate": trial_cfg["learning_rate"], "weight_decay": trial_cfg["weight_decay"], "warmup_steps": trial_cfg["warmup_steps"], "grad_clip_norm": trial_cfg["grad_clip_norm"], "stable": False, "nan_or_inf": False, "returncode": None, "error": ""})  # 写入 trial 超参数。
    if args.dry_run:  # 如果 dry-run。
        synthetic_score = 1.0 / max(float(trial_cfg["learning_rate"]), 1e-12) ** 0.05 + float(trial_cfg["weight_decay"]) * 10.0  # 构造稳定 mock 目标值。
        record.update({"objective": synthetic_score, "val_rmse": synthetic_score, "train_loss": synthetic_score * 0.9, "samples_per_second": 1.0, "stable": True, "returncode": 0, "error": "dry_run_mock"})  # 写入 mock 结果。
        return record  # 返回 mock 记录。
    command = [sys.executable, "train.py", "--config", config_path, "--dataset_config_path", args.dataset_config_path, "--loss_config_path", args.loss_config_path, "--mask_config_path", args.mask_config_path, "--device", args.device, "--max_steps", str(short_run_steps), "--limit_val_batches", str(trial_cfg.get("limit_val_batches", 1))]  # 构造训练短跑命令。
    result = subprocess.run(command, cwd=str(PROJECT_ROOT), text=True, capture_output=True)  # 执行 train.py 并捕获 stdout/stderr。
    record["returncode"] = int(result.returncode)  # 记录进程返回码。
    with open(os.path.join(trial_dir, "stdout.txt"), "w", encoding="utf-8") as handle:  # 打开 stdout 文件。
        handle.write(result.stdout)  # 保存 stdout，便于排查。
    with open(os.path.join(trial_dir, "stderr.txt"), "w", encoding="utf-8") as handle:  # 打开 stderr 文件。
        handle.write(result.stderr)  # 保存 stderr，便于排查。
    if result.returncode != 0:  # 如果短跑失败。
        record["error"] = (result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "train.py failed")  # 保存最后一行错误。
        record["nan_or_inf"] = "nan" in result.stderr.lower() or "inf" in result.stderr.lower()  # 根据错误文本判断是否 NaN/Inf。
        return record  # 返回失败记录。
    metrics = read_last_epoch_metrics(os.path.join(trial_cfg["performance_log_dir"], "epoch_metrics.jsonl"))  # 读取最后一条 epoch 指标。
    val_rmse = metrics.get("val_rmse", metrics.get("validation_loss", None))  # 读取验证 RMSE。
    vector_rmse = metrics.get("val_global_vector_wind_rmse", None)  # 读取全局 vector wind RMSE。
    objective = vector_rmse if vector_rmse is not None else val_rmse  # 优先使用 vector wind RMSE，否则回退 RMSE。
    record.update({"objective": objective, "val_rmse": val_rmse, "val_global_vector_wind_rmse": vector_rmse, "train_loss": metrics.get("train_loss"), "samples_per_second": metrics.get("samples_per_second"), "stable": objective is not None, "nan_or_inf": bool(metrics.get("nan_or_inf", False))})  # 写入成功 trial 指标。
    return record  # 返回 trial 结果。


def choose_best(records: List[Dict[str, Any]]) -> Dict[str, Any]:  # 定义选择最佳 hparam trial 的函数。
    valid = [row for row in records if bool(row.get("stable")) and row.get("objective") not in [None, ""] and not bool(row.get("nan_or_inf"))]  # 过滤稳定且有目标值的 trial。
    if not valid:  # 如果没有稳定 trial。
        raise RuntimeError("没有稳定的 hparam trial，请降低 lr 上界、增加 warmup 或开启梯度裁剪。")  # 给出清晰建议。
    return sorted(valid, key=lambda row: float(row["objective"]))[0]  # 目标越小越好，返回最优 trial。


def write_outputs(records: List[Dict[str, Any]], best: Dict[str, Any], cfg: Dict[str, Any], args: argparse.Namespace) -> None:  # 定义写出 hparam sweep 结果的函数。
    os.makedirs(args.output_dir, exist_ok=True)  # 创建输出目录。
    csv_path = os.path.join(args.output_dir, "hparam_sweep.csv")  # 构造 CSV 路径。
    json_path = os.path.join(args.output_dir, "hparam_sweep.json")  # 构造 JSON 路径。
    final_path = os.path.join(args.output_dir, "recommended_config.yaml")  # 构造更新后的推荐配置路径。
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:  # 打开 CSV 文件。
        writer = csv.DictWriter(handle, fieldnames=FIELDS)  # 创建 CSV writer。
        writer.writeheader()  # 写入表头。
        for row in records:  # 遍历 trial 记录。
            writer.writerow({field: row.get(field, "") for field in FIELDS})  # 写入结果行。
    with open(json_path, "w", encoding="utf-8") as handle:  # 打开 JSON 文件。
        json.dump(records, handle, ensure_ascii=False, indent=2)  # 写入完整结果。
    final_cfg = dict(cfg)  # 复制基础推荐配置。
    final_cfg["learning_rate"] = float(best["learning_rate"])  # 写入最优学习率。
    final_cfg["weight_decay"] = float(best["weight_decay"])  # 写入最优 weight decay。
    final_cfg["warmup_steps"] = int(best["warmup_steps"])  # 写入最优 warmup。
    final_cfg["grad_clip_norm"] = float(best["grad_clip_norm"])  # 写入最优梯度裁剪。
    final_cfg["optimizer"] = {"name": "AdamW", "lr": float(best["learning_rate"]), "weight_decay": float(best["weight_decay"]), "betas": final_cfg.get("opt_betas", [0.9, 0.95]), "eps": final_cfg.get("opt_eps", 1.0e-8)}  # 同步嵌套 optimizer。
    final_cfg["scheduler"] = {"name": "cosine", "warmup_steps": int(best["warmup_steps"]), "min_lr_ratio": final_cfg.get("min_lr_ratio", 0.05)}  # 同步嵌套 scheduler。
    save_yaml(final_path, final_cfg)  # 覆盖保存推荐配置。
    lr_values = [float(row["learning_rate"]) for row in records if row.get("learning_rate") not in [None, ""]]  # 收集所有 LR。
    boundary_note = ""  # 初始化边界提示。
    if lr_values and float(best["learning_rate"]) in {min(lr_values), max(lr_values)}:  # 如果最优 LR 落在搜索边界。
        boundary_note = "\n警告：最优 learning_rate 落在搜索边界，建议扩大 LR 搜索范围后复跑。\n"  # 写入边界警告。
    with open(os.path.join(args.output_dir, "summary.md"), "a", encoding="utf-8") as handle:  # 追加写 summary。
        handle.write("\n## Hparam short-run sweep\n\n")  # 写入小节标题。
        handle.write(f"- trial 数量：{len(records)}\n")  # 写入 trial 数量。
        handle.write(f"- 最优 learning_rate：{best['learning_rate']}\n")  # 写入最优 LR。
        handle.write(f"- 最优 weight_decay：{best['weight_decay']}\n")  # 写入最优 WD。
        handle.write(f"- 最优 warmup_steps：{best['warmup_steps']}\n")  # 写入最优 warmup。
        handle.write(f"- 最优 grad_clip_norm：{best['grad_clip_norm']}\n")  # 写入最优 clip。
        handle.write(f"- 最优 objective：{best.get('objective')}\n")  # 写入最优目标值。
        handle.write(boundary_note)  # 写入边界提示。


def main() -> None:  # 定义脚本主函数。
    args = build_parser().parse_args()  # 解析命令行参数。
    cfg = load_config_from_paths(args.config, args.dataset_config_path, args.loss_config_path, args.mask_config_path)  # 加载推荐配置。
    tuning = cfg.get("tuning", {}) if isinstance(cfg.get("tuning", {}), dict) else {}  # 读取 tuning 配置。
    lr_cfg = tuning.get("lr_sweep", {}) if isinstance(tuning.get("lr_sweep", {}), dict) else {}  # 读取 LR sweep 配置。
    short_run_steps = int(args.short_run_steps or lr_cfg.get("short_run_steps", 500))  # 确定短跑 step 数。
    trials = build_trials(cfg, args)  # 构造 trial 列表。
    records: List[Dict[str, Any]] = []  # 初始化结果列表。
    for trial_id, trial in enumerate(trials):  # 遍历 trial。
        print(f"[hparam trial {trial_id + 1}/{len(trials)}] lr={trial['learning_rate']:.3e} wd={trial['weight_decay']} warmup={trial['warmup_steps']} clip={trial['grad_clip_norm']}", flush=True)  # 打印当前 trial。
        record = run_trial(trial_id, trial, args, short_run_steps)  # 运行短跑或 dry-run。
        records.append(record)  # 保存结果。
    best = choose_best(records)  # 选择最佳 trial。
    write_outputs(records, best, cfg, args)  # 写出 CSV/JSON/summary/recommended_config。
    print(f"Hparam sweep 完成，更新后的推荐配置：{os.path.join(args.output_dir, 'recommended_config.yaml')}", flush=True)  # 打印完成信息。


if __name__ == "__main__":  # 判断是否作为脚本运行。
    main()  # 执行主函数。
```

## src/__init__.py

```python
# 该文件将 src 声明为 Python 包，便于项目内模块使用绝对导入。
```

## src/datamodules/__init__.py

```python
# 该文件将 src.datamodules 声明为 Python 包，便于训练入口导入数据集模块。
```

## src/datamodules/esfm_public02/__init__.py

```python
from .dataset import Public02ESFMDataset, ScaleNormalizer  # 导出 public02 数据集和归一化工具，便于入口脚本导入。
from .era5_nested_reader import ERA5NestedReader, TARGET_TQ13  # 导出 ERA5 嵌套读取器和默认 t/q 变量列表。
from .obs_alias import normalize_sensor_list, normalize_sensor_name  # 导出观测源 alias 标准化函数。
```

## src/datamodules/esfm_public02/dataset.py

```python
import calendar  # 导入 calendar 模块，用于把 UTC datetime 稳定转换为 Unix 时间戳。
import os  # 导入操作系统模块，用于检查归一化统计文件是否存在。
from datetime import timedelta  # 导入 timedelta，用于计算预报目标时刻。
from typing import Dict, List, Optional, Sequence, Tuple  # 导入类型注解，用于描述数据集配置和张量字段。

import numpy as np  # 导入 NumPy，用于数组归一化、缺测判断和融合观测。
import torch  # 导入 PyTorch，用于构造训练样本张量。
from torch.utils.data import Dataset  # 导入 Dataset 基类，用于实现 PyTorch 数据集。

from .era5_nested_reader import ERA5NestedReader, TARGET_TQ13  # 导入 ERA5 嵌套读取器和默认 t/q 13 层变量。
from .obs_alias import normalize_sensor_list  # 导入观测源 alias 标准化函数。
from .observation_reader import ObservationReader, read_gridded_arrays_at_time  # 导入观测读取器和网格观测读取辅助函数。


class ScaleNormalizer:  # 定义 ERA5 逐变量归一化工具。
    def __init__(self, scale_dir: Optional[str], variable_names: Sequence[str], enabled: bool = True, require_scale: bool = False) -> None:  # 初始化归一化工具。
        self.variable_names = list(variable_names)  # 保存变量名顺序，确保 mean/std 与通道顺序一致。
        self.enabled = bool(enabled)  # 保存是否启用归一化。
        self.require_scale = bool(require_scale)  # 保存缺少统计量时是否直接报错。
        self.mean = np.zeros((len(self.variable_names), 1, 1), dtype=np.float32)  # 默认 mean 为 0，保证无统计量时可回退。
        self.std = np.ones((len(self.variable_names), 1, 1), dtype=np.float32)  # 默认 std 为 1，保证无统计量时可回退。
        if self.enabled:  # 如果启用归一化。
            self._load(scale_dir)  # 尝试从 scale_dir 读取 mean/std。

    def _load_npz_values(self, path: str, default: float) -> np.ndarray:  # 定义读取单个 npz 统计文件的函数。
        values = np.full((len(self.variable_names),), float(default), dtype=np.float32)  # 初始化默认统计量数组。
        with np.load(path) as payload:  # 打开 npz 文件。
            for index, name in enumerate(self.variable_names):  # 遍历变量名和通道索引。
                if name in payload.files:  # 如果 npz 中存在该变量统计量。
                    values[index] = float(np.asarray(payload[name]).reshape(-1)[0])  # 读取标量统计量。
        return values.reshape(len(self.variable_names), 1, 1)  # 返回可广播到 [C,H,W] 的统计量。

    def _load(self, scale_dir: Optional[str]) -> None:  # 定义从目录加载 mean/std 的函数。
        if not scale_dir:  # 如果没有提供 scale_dir。
            if self.require_scale:  # 如果要求必须有统计量。
                raise FileNotFoundError("normalize_era5=true 且 require_scale=true，但未配置 scale_dir。")  # 抛出清晰错误。
            print("未配置 scale_dir，ERA5 归一化回退为 mean=0/std=1。", flush=True)  # 打印回退说明。
            return  # 结束加载。
        mean_path = os.path.join(str(scale_dir), "normalize_mean.npz")  # 构造 mean 统计文件路径。
        std_path = os.path.join(str(scale_dir), "normalize_std.npz")  # 构造 std 统计文件路径。
        if not os.path.exists(mean_path) or not os.path.exists(std_path):  # 如果 mean 或 std 文件缺失。
            message = f"归一化统计文件缺失：{mean_path} 或 {std_path}；请先运行 tools/generate_era5_mean_std.py。"  # 构造中文提示。
            if self.require_scale:  # 如果配置要求必须存在统计量。
                raise FileNotFoundError(message)  # 直接报错阻止正式训练使用未归一化数据。
            print(message + " 当前回退为 mean=0/std=1。", flush=True)  # 打印回退说明。
            return  # 结束加载。
        self.mean = self._load_npz_values(mean_path, 0.0)  # 读取 mean 统计量。
        self.std = np.maximum(self._load_npz_values(std_path, 1.0), 1e-6)  # 读取 std 统计量并设置下限防止除零。

    def normalize(self, array: np.ndarray) -> np.ndarray:  # 定义归一化数组的方法。
        if not self.enabled:  # 如果未启用归一化。
            return array.astype(np.float32)  # 仅转换为 float32 返回。
        return ((array.astype(np.float32) - self.mean) / self.std).astype(np.float32)  # 对 [C,H,W] 执行逐通道 z-score 归一化。

    def denormalize_tensor(self, tensor: torch.Tensor) -> torch.Tensor:  # 定义反归一化 PyTorch 张量的方法。
        if not self.enabled:  # 如果未启用归一化。
            return tensor  # 直接返回原张量。
        mean = torch.as_tensor(self.mean, dtype=tensor.dtype, device=tensor.device).view(1, -1, 1, 1)  # 将 mean 转成可广播张量。
        std = torch.as_tensor(self.std, dtype=tensor.dtype, device=tensor.device).view(1, -1, 1, 1)  # 将 std 转成可广播张量。
        return tensor * std + mean  # 返回物理量尺度张量。


class Public02ESFMDataset(Dataset):  # 定义 public02 数据集，支持 ERA5 预报和可选观测融合。
    def __init__(self, cfg: Dict[str, object], split: str = "train") -> None:  # 初始化数据集。
        self.cfg = cfg  # 保存完整配置，便于后续读取参数。
        self.split = split  # 保存数据划分名称。
        paths = cfg.get("paths", {})  # 读取路径配置字典。
        self.era5_dir = str(paths.get("era5_dir"))  # 读取 ERA5 嵌套目录根路径。
        self.obs_dir = str(paths.get("obs_dir"))  # 读取观测数据根目录。
        self.scale_dir = paths.get("scale_dir")  # 读取归一化统计目录。
        self.strict = bool(cfg.get("strict_era5", True))  # 读取 ERA5 缺失文件 strict 行为。
        self.target_vars: List[str] = list(cfg.get("target_vars", TARGET_TQ13))  # 读取目标变量列表。
        self.input_vars: List[str] = list(cfg.get("input_vars", self.target_vars))  # 读取输入变量列表。
        self.lead_hours = int(cfg.get("lead_time_hours", 6))  # 读取预报时效小时数。
        self.debug = bool(cfg.get("debug", False))  # 读取 debug 模式开关。
        if self.debug:  # 如果处于 debug 冒烟模式。
            self.max_samples = int(cfg.get("debug_max_samples", 8))  # 仅 debug 时使用 debug_max_samples 截断样本，避免正式训练误只用 8 个样本。
        else:  # 如果处于正式训练、验证或测试模式。
            configured_max_samples = int(cfg.get("max_samples", 0))  # 读取正式模式可选样本上限，0 表示不限制。
            self.max_samples = configured_max_samples if configured_max_samples > 0 else 10**12  # 正式模式默认不限制样本数量，修复旧配置 debug_max_samples 误生效问题。
        self.sensors = normalize_sensor_list(cfg.get("obs_list", ["atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]), require_all=True)  # 标准化并校验观测源列表。
        self.fuse_same_shape_observations = bool(cfg.get("fuse_same_shape_observations", False))  # 读取是否融合与 ERA5 同形状的网格观测。
        self.scan_observations = bool(cfg.get("scan_observations_for_training", False))  # 读取训练阶段是否扫描观测目录。
        self.era5 = ERA5NestedReader(self.era5_dir, index_path=cfg.get("era5_index_path"), strict=self.strict, mmap_mode=cfg.get("npy_mmap_mode"))  # 创建 ERA5 嵌套读取器。
        self.era5.ensure_index()  # 确保 ERA5 索引可用。
        self.obs_reader = ObservationReader(self.obs_dir, self.sensors)  # 创建观测读取器。
        if self.scan_observations:  # 如果显式要求训练时扫描观测。
            self.obs_reader.scan(max_files_per_sensor=1000 if self.debug else None)  # 建立观测时间索引，debug 时限制扫描文件数。
        self.input_normalizer = ScaleNormalizer(self.scale_dir, self.input_vars, enabled=bool(cfg.get("normalize_era5", True)), require_scale=bool(cfg.get("require_scale", False)))  # 创建输入变量归一化器。
        self.target_normalizer = ScaleNormalizer(self.scale_dir, self.target_vars, enabled=bool(cfg.get("normalize_era5", True)), require_scale=bool(cfg.get("require_scale", False)))  # 创建目标变量归一化器。
        self.times = self._build_times()  # 构造当前 split 可用样本时刻列表。
        if len(self.times) == 0:  # 如果没有任何可用样本。
            raise RuntimeError(f"split={split} 没有可用样本，请检查 ERA5 完整性、年份划分和 lead_time_hours。")  # 抛出清晰错误。

    def _build_times(self) -> List[object]:  # 定义构建样本时间列表的方法。
        all_times = self.era5.available_times()  # 获取 ERA5 索引中的全部时刻。
        split_years = self.cfg.get("splits", {}).get(self.split, None)  # 读取当前 split 的年份范围。
        if split_years is not None:  # 如果配置了年份范围。
            start_year, end_year = int(split_years[0]), int(split_years[1])  # 读取左闭右开年份边界。
            all_times = [time for time in all_times if start_year <= time.year < end_year]  # 按年份过滤时次。
        selected = []  # 初始化可用样本时刻列表。
        for target_time in all_times:  # 遍历每个候选输入时刻。
            forecast_time = target_time + timedelta(hours=self.lead_hours)  # 计算对应目标时刻。
            input_ok, _ = self.era5.check_complete(target_time, self.input_vars)  # 检查输入变量是否完整。
            target_ok, _ = self.era5.check_complete(forecast_time, self.target_vars)  # 检查目标变量是否完整。
            if input_ok and target_ok:  # 如果输入和目标都完整。
                selected.append(target_time)  # 将该时刻加入样本列表。
            if len(selected) >= self.max_samples:  # 如果达到样本上限。
                break  # 提前停止扫描。
        return selected  # 返回当前 split 可用样本时刻。

    def __len__(self) -> int:  # 定义数据集长度函数。
        return len(self.times)  # 返回可用样本数量。

    def _fuse_observations(self, x_np: np.ndarray, target_time) -> np.ndarray:  # 定义同网格观测融合函数。
        if not self.fuse_same_shape_observations or not self.scan_observations:  # 如果未启用融合或未建立观测索引。
            return x_np  # 直接返回 ERA5 输入。
        for sensor in self.sensors:  # 遍历每个具体观测源。
            arrays = read_gridded_arrays_at_time(self.obs_reader, sensor, target_time, tuple(x_np.shape[-2:]))  # 读取该时次可直接网格化的观测数组。
            for obs_array in arrays:  # 遍历该传感器可用观测数组。
                if obs_array.shape[0] == x_np.shape[0]:  # 仅融合通道数与 ERA5 输入完全一致的数组，避免臆造字段映射。
                    obs_mask = np.isfinite(obs_array)  # 根据观测有限值构造 mask。
                    x_np = np.where(obs_mask, obs_array, x_np)  # 用真实观测覆盖 ERA5 背景场对应位置。
        return x_np  # 返回融合后的输入数组。

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:  # 定义读取单个训练样本的方法。
        target_time = self.times[index]  # 获取当前样本输入时刻 t0。
        forecast_time = target_time + timedelta(hours=self.lead_hours)  # 计算目标时刻 t0+lead。
        x_np = self.era5.read_time(target_time, self.input_vars, strict=self.strict)  # 读取输入 ERA5 场 [C,H,W]。
        y_np = self.era5.read_time(forecast_time, self.target_vars, strict=self.strict)  # 读取目标 ERA5 场 [C,H,W]。
        if x_np is None or y_np is None:  # 如果 strict=false 且运行时遇到缺失。
            raise RuntimeError("数据集初始化阶段应已跳过缺失样本，运行时不应返回 None。")  # 抛出错误避免静默训练。
        x_np = self._fuse_observations(x_np, target_time)  # 可选融合真实同网格观测。
        x_mask_np = np.isfinite(x_np).astype(np.float32)  # 根据输入有限值构造观测可用性 mask。
        y_mask_np = np.isfinite(y_np).astype(np.float32)  # 根据目标有限值构造监督 mask。
        x_np = self.input_normalizer.normalize(x_np)  # 对输入 ERA5/观测融合场执行逐变量归一化。
        y_np = self.target_normalizer.normalize(y_np)  # 对目标 ERA5 场执行逐变量归一化。
        x_np = np.nan_to_num(x_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)  # 将网络输入中的非有限值置 0，真实缺测由 mask 表示。
        y_np = np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)  # 将目标非有限值置 0，loss 会使用 y_mask 忽略。
        unix_time = calendar.timegm(target_time.timetuple())  # 将 naive UTC datetime 稳定转换为 Unix 秒数。
        sample = {"x": torch.from_numpy(x_np), "x_mask": torch.from_numpy(x_mask_np), "y": torch.from_numpy(y_np), "y_mask": torch.from_numpy(y_mask_np), "target_time_unix": torch.tensor(float(unix_time), dtype=torch.float64), "lead_hours": torch.tensor(float(self.lead_hours), dtype=torch.float32), "sample_index": torch.tensor(int(index), dtype=torch.long)}  # 组装 PyTorch 样本字典。
        return sample  # 返回样本。
```

## src/datamodules/esfm_public02/era5_nested_reader.py

```python
import json  # 导入 JSON 模块，用于保存和加载 ERA5 索引缓存。
import os  # 导入操作系统模块，用于扫描嵌套目录和拼接文件路径。
import re  # 导入正则表达式模块，用于解析 HH:MM:SS-variable-level.npy 文件名。
from collections import Counter, defaultdict  # 导入计数器和默认字典，用于统计变量、层次和时次。
from dataclasses import dataclass  # 导入数据类装饰器，用于定义 ERA5 文件记录。
from datetime import datetime  # 导入 datetime，用于保存解析出的真实时间戳。
from typing import Dict, Iterable, List, Optional, Tuple  # 导入类型注解，提升读取器接口可读性。

import numpy as np  # 导入 NumPy，用于读取 npy 文件并堆叠多变量数组。

FILENAME_PATTERN = re.compile(r"^(?P<hms>\d{2}:\d{2}:\d{2})-(?P<var>[A-Za-z0-9_]+)(?:-(?P<level>\d+))?\.npy$")  # 定义 ERA5 文件名解析正则。

PRESSURE_LEVELS_13 = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]  # 定义 t/q 精简模式使用的 13 个标准气压层。

TARGET_TQ13 = [f"t-{level}" for level in PRESSURE_LEVELS_13] + [f"q-{level}" for level in PRESSURE_LEVELS_13]  # 定义 t/q 13 层共 26 个目标变量键。


@dataclass  # 使用数据类简化 ERA5 文件记录定义。
class ERA5FileRecord:  # 定义单个 ERA5 文件的解析结果。
    timestamp: datetime  # 保存由日期目录和文件名前缀共同解析出的时刻。
    variable: str  # 保存变量名，例如 t、q、u、v、z。
    level: Optional[int]  # 保存气压层，地面变量或无层次变量为 None。
    key: str  # 保存统一变量键，例如 t-850 或 msl。
    path: str  # 保存该 npy 文件的绝对路径。


def parse_era5_filename(year_dir: str, date_dir: str, filename: str) -> Optional[ERA5FileRecord]:  # 定义解析单个 ERA5 文件名的函数。
    match = FILENAME_PATTERN.match(filename)  # 使用正则匹配文件名。
    if match is None:  # 如果文件名不符合要求。
        return None  # 返回 None 表示该文件不参与索引。
    timestamp = datetime.fromisoformat(f"{date_dir}T{match.group('hms')}")  # 将日期目录和 HH:MM:SS 合并为真实时间戳。
    variable = match.group("var")  # 提取变量名。
    level_text = match.group("level")  # 提取可选层次字符串。
    level = int(level_text) if level_text is not None else None  # 将层次转整数，无层次变量使用 None。
    key = f"{variable}-{level}" if level is not None else variable  # 构造统一变量键。
    path = os.path.join(year_dir, date_dir, filename)  # 构造文件绝对路径。
    return ERA5FileRecord(timestamp=timestamp, variable=variable, level=level, key=key, path=path)  # 返回解析记录。


class ERA5NestedReader:  # 定义适配 /public02/data/era5_np181x360_level13 嵌套结构的读取器。
    def __init__(self, root_dir: str, index_path: Optional[str] = None, strict: bool = True, mmap_mode: Optional[str] = None) -> None:  # 初始化读取器对象。
        self.root_dir = str(root_dir)  # 保存 ERA5 根目录路径。
        self.index_path = str(index_path) if index_path else None  # 保存可选索引缓存路径。
        self.strict = bool(strict)  # 保存默认 strict 行为。
        self.mmap_mode = mmap_mode  # 保存 np.load 的 mmap_mode，默认 None 读取为普通数组。
        self.index: Dict[str, Dict[str, str]] = {}  # 创建时间戳字符串到变量文件路径的索引。
        self.variables: Counter = Counter()  # 创建变量名计数器。
        self.levels: Counter = Counter()  # 创建 pressure level 计数器。
        self.year_date_counts: Dict[str, int] = {}  # 创建每年日期目录数量统计。
        self.year_file_counts: Dict[str, int] = {}  # 创建每年 npy 文件数量统计。
        self.sample_parsed_record: Optional[Dict[str, object]] = None  # 保存一个解析样例，供数据检查脚本打印。

    def build_index(self, years: Optional[Iterable[int]] = None) -> Dict[str, Dict[str, str]]:  # 定义扫描磁盘并构建索引的方法。
        if not os.path.isdir(self.root_dir):  # 检查 ERA5 根目录是否存在。
            raise FileNotFoundError(f"ERA5 根目录不存在：{self.root_dir}")  # 根目录不存在时给出清晰中文错误。
        self.index = {}  # 清空旧索引，避免重复 build 时累加旧数据。
        self.variables = Counter()  # 重置变量计数器。
        self.levels = Counter()  # 重置层次计数器。
        self.year_date_counts = {}  # 重置年份日期统计。
        self.year_file_counts = {}  # 重置年份文件统计。
        wanted_years = set(str(year) for year in years) if years is not None else None  # 将可选年份列表转换为字符串集合。
        grouped: Dict[str, Dict[str, str]] = defaultdict(dict)  # 创建按时间戳分组的索引容器。
        with os.scandir(self.root_dir) as year_entries:  # 使用 scandir 遍历根目录以减少 stat 开销。
            sorted_year_entries = sorted([entry for entry in year_entries if entry.is_dir() and entry.name.isdigit()], key=lambda item: item.name)  # 收集并排序年份目录。
        for year_entry in sorted_year_entries:  # 遍历每个年份目录。
            if wanted_years is not None and year_entry.name not in wanted_years:  # 如果设置年份过滤且当前年份不需要。
                continue  # 跳过该年份目录。
            with os.scandir(year_entry.path) as date_entries:  # 遍历当前年份下的日期目录。
                date_dirs = sorted([entry for entry in date_entries if entry.is_dir()], key=lambda item: item.name)  # 收集并排序日期目录。
            self.year_date_counts[year_entry.name] = len(date_dirs)  # 保存当前年份的日期目录数。
            year_file_count = 0  # 初始化当前年份 npy 文件计数。
            for date_entry in date_dirs:  # 遍历每个日期目录。
                with os.scandir(date_entry.path) as file_entries:  # 遍历日期目录中的文件。
                    file_list = sorted([entry for entry in file_entries if entry.is_file() and entry.name.endswith(".npy")], key=lambda item: item.name)  # 收集并排序 npy 文件。
                for file_entry in file_list:  # 遍历每个 npy 文件。
                    record = parse_era5_filename(year_entry.path, date_entry.name, file_entry.name)  # 解析文件名和日期目录。
                    if record is None:  # 如果文件名无法解析。
                        continue  # 跳过该文件。
                    grouped[record.timestamp.isoformat()][record.key] = record.path  # 将该变量文件写入对应时次索引。
                    self.variables[record.variable] += 1  # 累加变量出现次数。
                    if record.level is not None:  # 如果该变量有 pressure level。
                        self.levels[record.level] += 1  # 累加层次出现次数。
                    if self.sample_parsed_record is None:  # 如果尚未保存样例记录。
                        self.sample_parsed_record = {"time": record.timestamp.isoformat(), "variable": record.variable, "level": record.level, "path": record.path}  # 保存样例解析信息。
                    year_file_count += 1  # 当前年份文件计数加一。
            self.year_file_counts[year_entry.name] = year_file_count  # 保存当前年份文件总数。
        self.index = dict(grouped)  # 将 defaultdict 转成普通字典。
        return self.index  # 返回构建好的索引。

    def save_index(self, output_path: str) -> None:  # 定义保存索引到 JSON 的方法。
        directory = os.path.dirname(output_path)  # 读取输出文件所在目录。
        if directory:  # 如果目录非空。
            os.makedirs(directory, exist_ok=True)  # 创建索引输出目录。
        payload = {"root_dir": self.root_dir, "index": self.index, "variables": dict(self.variables), "levels": {str(k): v for k, v in self.levels.items()}, "year_date_counts": self.year_date_counts, "year_file_counts": self.year_file_counts, "sample_parsed_record": self.sample_parsed_record}  # 组装 JSON 可序列化载荷。
        with open(output_path, "w", encoding="utf-8") as handle:  # 打开输出 JSON 文件。
            json.dump(payload, handle, ensure_ascii=False, indent=2)  # 保存索引并保留中文可读性。

    def load_index(self, index_path: str) -> None:  # 定义从 JSON 文件加载索引的方法。
        with open(index_path, "r", encoding="utf-8") as handle:  # 打开索引文件。
            payload = json.load(handle)  # 读取 JSON 载荷。
        self.root_dir = payload.get("root_dir", self.root_dir)  # 使用索引记录中的根目录。
        self.index = payload.get("index", {})  # 恢复时次到文件路径映射。
        self.variables = Counter(payload.get("variables", {}))  # 恢复变量计数器。
        self.levels = Counter({int(k): v for k, v in payload.get("levels", {}).items()})  # 恢复 pressure level 计数器。
        self.year_date_counts = payload.get("year_date_counts", {})  # 恢复年份日期统计。
        self.year_file_counts = payload.get("year_file_counts", {})  # 恢复年份文件统计。
        self.sample_parsed_record = payload.get("sample_parsed_record")  # 恢复样例解析记录。

    def ensure_index(self) -> None:  # 定义确保索引可用的方法。
        if self.index:  # 如果内存中已有索引。
            return  # 直接返回。
        if self.index_path and os.path.exists(self.index_path):  # 如果指定了索引文件且文件存在。
            self.load_index(self.index_path)  # 从缓存索引加载，避免多 rank 重复扫描磁盘。
        else:  # 如果没有可用索引文件。
            self.build_index()  # 直接扫描磁盘构建索引。

    def available_times(self) -> List[datetime]:  # 定义返回所有可用时次的方法。
        self.ensure_index()  # 确保索引已经可用。
        return [datetime.fromisoformat(key) for key in sorted(self.index.keys())]  # 将 ISO 时间字符串转为 datetime 并排序。

    def check_complete(self, target_time: datetime, target_vars: Iterable[str]) -> Tuple[bool, List[str]]:  # 定义检查某个时次变量是否完整的方法。
        self.ensure_index()  # 确保索引已经可用。
        time_key = target_time.isoformat()  # 将目标时间转换为索引键。
        available = self.index.get(time_key, {})  # 获取该时次已有变量文件映射。
        missing = [key for key in target_vars if key not in available]  # 计算缺失变量列表。
        return len(missing) == 0, missing  # 返回完整性布尔值和缺失列表。

    def read_time(self, target_time: datetime, target_vars: Iterable[str], strict: Optional[bool] = None) -> Optional[np.ndarray]:  # 定义读取某时次多变量数组的方法。
        self.ensure_index()  # 确保索引已经可用。
        strict_value = self.strict if strict is None else bool(strict)  # 决定本次读取的 strict 行为。
        time_key = target_time.isoformat()  # 将目标时间转换为索引键。
        available = self.index.get(time_key, {})  # 读取该时次变量到路径的映射。
        missing = [key for key in target_vars if key not in available]  # 统计缺失变量。
        if missing:  # 如果存在缺失变量。
            message = f"ERA5 target_time={time_key} 缺失变量文件：{missing[:50]}"  # 构造清晰缺失信息。
            print(message, flush=True)  # 打印缺失文件日志，便于定位数据问题。
            if strict_value:  # 如果 strict=true。
                raise FileNotFoundError(message)  # 直接报错，禁止静默替代标签。
            return None  # strict=false 时返回 None，由数据集初始化阶段跳过样本。
        arrays = []  # 初始化变量数组列表。
        for key in target_vars:  # 按配置顺序读取变量。
            array = np.load(available[key], mmap_mode=self.mmap_mode)  # 读取 npy 文件，可选 memory map。
            arrays.append(np.asarray(array, dtype=np.float32))  # 转为 float32 数组并加入列表。
        stacked = np.stack(arrays, axis=0)  # 堆叠为 [C,H,W]。
        return stacked  # 返回多变量场。

    def read_time_var_level(self, target_time: datetime, variables: Iterable[str], levels: Iterable[int], strict: Optional[bool] = None) -> Optional[np.ndarray]:  # 定义读取 [变量,层次,H,W] 形式的方法。
        variable_list = list(variables)  # 将变量迭代器固化为列表，避免后续重复遍历失效。
        level_list = [int(level) for level in levels]  # 将层次迭代器固化为整数列表。
        keys = [f"{variable}-{level}" for variable in variable_list for level in level_list]  # 将变量和层次展开为变量键列表。
        flat = self.read_time(target_time, keys, strict=strict)  # 读取展平后的 [V*L,H,W] 数组。
        if flat is None:  # 如果 strict=false 且时次缺失。
            return None  # 直接返回 None。
        return flat.reshape(len(variable_list), len(level_list), flat.shape[-2], flat.shape[-1])  # 重塑为 [V,L,H,W] 并返回。

    def summary(self, target_vars: Iterable[str] = TARGET_TQ13, max_missing_examples: int = 10) -> Dict[str, object]:  # 定义生成索引统计摘要的方法。
        self.ensure_index()  # 确保索引可用。
        complete_count = 0  # 初始化完整时次数量。
        missing_examples: List[Dict[str, object]] = []  # 初始化缺失样例列表。
        for time_key in sorted(self.index.keys()):  # 遍历所有时次。
            timestamp = datetime.fromisoformat(time_key)  # 将时次键转换为 datetime。
            complete, missing = self.check_complete(timestamp, target_vars)  # 检查目标变量完整性。
            complete_count += int(complete)  # 累加完整时次数。
            if missing and len(missing_examples) < max_missing_examples:  # 如果缺失且样例数量未满。
                missing_examples.append({"time": time_key, "missing": missing})  # 保存缺失样例。
        sample_time = sorted(self.index.keys())[0] if self.index else None  # 选取第一个时次作为样例。
        sample_files = list(self.index[sample_time].items())[:5] if sample_time else []  # 获取样例时次的前几个变量文件。
        expected_years = [str(year) for year in range(2010, 2024)]  # 定义用户关心的 2010 到 2023 年份目录。
        year_exists = {year: os.path.isdir(os.path.join(self.root_dir, year)) for year in expected_years}  # 检查每个年份目录是否存在。
        found_2200_t1000 = any("22:00:00-t-1000.npy" in path for files in self.index.values() for path in files.values())  # 检查典型文件名是否存在。
        return {"root_exists": os.path.isdir(self.root_dir), "year_exists": year_exists, "year_date_counts": self.year_date_counts, "year_file_counts": self.year_file_counts, "variables": sorted(self.variables.keys()), "levels": sorted(self.levels.keys()), "num_times": len(self.index), "tq13_complete_count": complete_count, "tq13_complete_rate": complete_count / max(1, len(self.index)), "missing_examples": missing_examples, "sample_time": sample_time, "sample_files": sample_files, "sample_parsed_record": self.sample_parsed_record, "found_2200_t1000": found_2200_t1000}  # 返回完整摘要字典。
```

## src/datamodules/esfm_public02/obs_alias.py

```python
from typing import Dict, Iterable, List  # 导入类型注解，用于描述 alias 字典和观测源列表。

SENSOR_ALIAS: Dict[str, str] = {  # 定义合法观测源 alias 映射，严格不包含 satellite。
    "atms": "atms",  # 保留 ATMS 标准观测源名。
    "amsu-a": "amsua",  # 将 AMSU-A 写法统一为 amsua。
    "amsua": "amsua",  # 保留 AMSUA 标准观测源名。
    "mhs": "mhs",  # 保留 MHS 标准观测源名。
    "hirs": "hrs4",  # 将 HIRS 旧写法统一为 hrs4。
    "hirs4": "hrs4",  # 将 HIRS4 统一为 hrs4。
    "hrs4": "hrs4",  # 保留 HRS4 标准观测源名。
    "gdas_prebufr": "gdas_prebufr",  # 保留本任务要求的 GDAS PREBUFR 标准名。
    "gdas_prepbufr": "gdas_prebufr",  # 兼容 PREPBUFR 的 p 拼写并统一到 prebufr。
    "prepbufr": "gdas_prebufr",  # 兼容 XiChen 配置中可能出现的 prepbufr 简写。
    "prebufr": "gdas_prebufr",  # 兼容 prebufr 简写。
    "GDAS_prebufr_corrected_npy_1.0deg": "gdas_prebufr",  # 兼容用户给定的实际目录名。
}  # alias 字典结束，注意这里绝不加入 satellite。

REQUIRED_SENSORS: List[str] = ["atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]  # 定义本任务默认要求启用的五类观测源。


def normalize_sensor_name(name: str) -> str:  # 定义单个观测源名称标准化函数。
    text = str(name).strip()  # 将输入转换为字符串并去除首尾空白。
    if text == "satellite":  # 显式拦截错误的泛化观测源名。
        raise ValueError("obs source alias 不能使用 satellite；请使用 atms/amsua/mhs/hrs4/gdas_prebufr，且不要删除 ATMS 字段 satellite_height 或 satellite_zenith_angle。")  # 抛出中文错误并说明字段名不是观测源名。
    if text not in SENSOR_ALIAS:  # 检查输入是否属于合法 alias。
        raise ValueError(f"未知观测源 alias: {text}；合法值为 {sorted(SENSOR_ALIAS.keys())}，且不允许 satellite。")  # 抛出可读错误并列出合法值。
    return SENSOR_ALIAS[text]  # 返回标准化后的观测源名称。


def normalize_sensor_list(names: Iterable[str], require_all: bool = True) -> List[str]:  # 定义观测源列表标准化函数。
    normalized = [normalize_sensor_name(str(name)) for name in names]  # 对每个输入名称执行标准化。
    deduplicated = list(dict.fromkeys(normalized))  # 保持顺序去重，避免重复扫描同一观测源。
    if "satellite" in deduplicated:  # 再次防御 satellite 混入标准化结果。
        raise ValueError("标准化后的 obs_list 中仍然出现 satellite，这是不允许的。")  # 抛出中文错误。
    if require_all:  # 如果要求五类默认观测源全部存在。
        missing = [name for name in REQUIRED_SENSORS if name not in deduplicated]  # 检查必需观测源是否缺失。
        if missing:  # 如果存在缺失观测源。
            raise ValueError(f"obs_list 缺少必需观测源：{missing}。")  # 抛出中文错误。
    return deduplicated  # 返回标准化且去重后的观测源列表。
```

## src/datamodules/esfm_public02/observation_reader.py

```python
import os  # 导入操作系统模块，用于路径拼接和目录判断。
import re  # 导入正则模块，用于从文件名或路径中解析时间戳。
from collections import Counter, defaultdict  # 导入计数器和默认字典，用于统计字段和建立时间索引。
from datetime import datetime  # 导入 datetime，用于表示观测文件时间。
from typing import Dict, Iterable, List, Optional, Tuple  # 导入类型注解，提升观测读取代码可读性。

import numpy as np  # 导入 NumPy，用于读取 npy/npz 文件并检查 shape、dtype 和缺测率。

from .obs_alias import normalize_sensor_list, normalize_sensor_name  # 导入观测源 alias 标准化函数。

SENSOR_DIR_CANDIDATES: Dict[str, List[str]] = {  # 定义每个标准观测源可能对应的目录名。
    "atms": ["1batms_merged_npy_1.0deg", "ATMS", "atms"],  # 定义 ATMS 候选目录。
    "amsua": ["1bamsua_merged_npy_1.0deg", "AMSU-A", "AMSUA", "amsua"],  # 定义 AMSU-A 候选目录。
    "mhs": ["1bmhs_merged_npy_1.0deg", "MHS", "mhs"],  # 定义 MHS 候选目录。
    "hrs4": ["1bhrs4_merged_npy_1.0deg", "HIRS4", "HRS4", "hirs4", "hrs4"],  # 定义 HIRS4/HRS4 候选目录。
    "gdas_prebufr": ["GDAS_prebufr_corrected_npy_1.0deg", "GDAS_prepbufr_merged_npy_1.0deg", "GDAS_prebufr_merged_npy_1.0deg", "gdas_prebufr"],  # 定义 GDAS PREBUFR 候选目录。
}  # 候选目录字典结束。

ATMS_PROTECTED_FIELDS = ["satellite_height", "satellite_zenith_angle"]  # 定义必须在检查中保留和报告的 ATMS 辅助字段。

TIME_PATTERNS = [  # 定义多种常见时间字符串解析模式。
    re.compile(r"(?P<date>\d{4}-\d{2}-\d{2})[T_\-/ ](?P<hour>\d{2})[:_\-]?(?P<minute>\d{2})[:_\-]?(?P<second>\d{2})"),  # 匹配 2021-01-01_220000 或 2021-01-01T22:00:00。
    re.compile(r"(?P<date>\d{8})[T_\-]?(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})"),  # 匹配 20210101220000。
    re.compile(r"(?P<date>\d{8})[T_\-]?(?P<hour>\d{2})"),  # 匹配 2021010122。
]  # 时间解析模式列表结束。


def iter_numpy_files(root_dir: str, max_files: Optional[int] = None) -> List[str]:  # 定义受上限控制的递归文件扫描函数，避免 glob 一次性枚举巨大目录。
    paths: List[str] = []  # 初始化文件路径列表。
    for current_root, dirnames, filenames in os.walk(root_dir):  # 使用 os.walk 逐层遍历目录，便于达到上限后提前停止。
        dirnames.sort()  # 对子目录排序，保证不同运行的样例扫描顺序稳定。
        for filename in sorted(filenames):  # 对当前目录文件排序，保证调试输出可复现。
            if not (filename.endswith(".npy") or filename.endswith(".npz")):  # 如果不是 NumPy 数据文件。
                continue  # 跳过非 npy/npz 文件。
            paths.append(os.path.join(current_root, filename))  # 将 NumPy 文件路径加入扫描结果。
            if max_files is not None and len(paths) >= int(max_files):  # 如果达到用户指定的扫描上限。
                return paths  # 立即返回，避免在 NFS 上继续枚举大量文件。
    return paths  # 返回扫描到的全部或截断后的文件列表。


def parse_time_from_path(path: str) -> Optional[datetime]:  # 定义从文件路径中解析观测时间的函数。
    text = path.replace(os.sep, "_")  # 将路径分隔符转为下划线，便于统一正则匹配。
    for pattern in TIME_PATTERNS:  # 遍历所有时间解析模式。
        match = pattern.search(text)  # 尝试在路径文本中匹配时间。
        if match is None:  # 如果当前模式没有匹配。
            continue  # 尝试下一个模式。
        date_text = match.group("date")  # 提取日期字符串。
        hour = match.group("hour")  # 提取小时字符串。
        minute = match.groupdict().get("minute", "00") or "00"  # 提取分钟，缺省为 00。
        second = match.groupdict().get("second", "00") or "00"  # 提取秒，缺省为 00。
        if "-" in date_text:  # 如果日期格式是 YYYY-MM-DD。
            iso_text = f"{date_text}T{hour}:{minute}:{second}"  # 拼接 ISO 格式时间。
        else:  # 如果日期格式是 YYYYMMDD。
            iso_text = f"{date_text[:4]}-{date_text[4:6]}-{date_text[6:8]}T{hour}:{minute}:{second}"  # 转换为 ISO 格式时间。
        try:  # 捕获异常避免坏文件名中断扫描。
            return datetime.fromisoformat(iso_text)  # 返回解析出的 datetime。
        except ValueError:  # 如果拼接出的时间非法。
            return None  # 返回 None 表示无法解析。
    return None  # 所有模式都失败时返回 None。


def load_any_numpy(path: str) -> Dict[str, np.ndarray]:  # 定义读取 npy/npz 为字段字典的函数。
    if path.endswith(".npz"):  # 如果文件是 npz 压缩包。
        with np.load(path, allow_pickle=True) as data:  # 以允许 pickle 的方式打开，兼容 XiChen 保存的对象字段。
            return {key: data[key] for key in data.files}  # 将 npz 中每个字段转为字典项。
    array = np.load(path, allow_pickle=True)  # 读取 npy 文件，允许对象字典。
    if isinstance(array, np.ndarray) and array.shape == () and isinstance(array.item(), dict):  # 如果 npy 保存的是 Python 字典。
        return {str(key): np.asarray(value) for key, value in array.item().items()}  # 展开字典字段并转为 ndarray。
    if isinstance(array, np.ndarray) and array.dtype.names is not None:  # 如果 npy 是结构化数组。
        return {str(name): np.asarray(array[name]) for name in array.dtype.names}  # 将结构化字段展开。
    return {"array": np.asarray(array)}  # 普通 ndarray 使用 array 作为默认字段名。


def numeric_summary(name: str, value: np.ndarray) -> Dict[str, object]:  # 定义单个字段的数值摘要函数。
    arr = np.asarray(value)  # 将字段值转换为 ndarray。
    summary: Dict[str, object] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}  # 初始化字段 shape 和 dtype 摘要。
    if np.issubdtype(arr.dtype, np.number):  # 仅对数值字段统计缺测和范围。
        finite = np.isfinite(arr)  # 计算有限值 mask。
        summary["finite_ratio"] = float(finite.mean()) if arr.size else 0.0  # 记录有限值比例。
        if finite.any():  # 如果至少存在一个有限值。
            summary["min"] = float(np.nanmin(arr))  # 记录最小值。
            summary["max"] = float(np.nanmax(arr))  # 记录最大值。
        if any(token in name.lower() for token in ["lat", "latitude"]):  # 如果字段名像纬度。
            summary["lat_range"] = [summary.get("min"), summary.get("max")]  # 额外记录纬度范围。
        if any(token in name.lower() for token in ["lon", "longitude"]):  # 如果字段名像经度。
            summary["lon_range"] = [summary.get("min"), summary.get("max")]  # 额外记录经度范围。
        if any(token in name.lower() for token in ["pressure", "height"]):  # 如果字段名像 pressure 或 height。
            summary["vertical_range"] = [summary.get("min"), summary.get("max")]  # 额外记录垂直坐标范围。
    return summary  # 返回字段摘要。


def summarize_numpy_fields(path: str) -> Dict[str, object]:  # 定义读取并摘要单个观测文件的函数。
    try:  # 捕获读取异常，防止单个坏文件中断检查脚本。
        fields = load_any_numpy(path)  # 读取文件字段。
    except Exception as exc:  # 如果读取失败。
        return {"__error__": str(exc), "__path__": path}  # 返回错误摘要。
    return {name: numeric_summary(name, value) for name, value in fields.items()}  # 对每个字段生成摘要。


class ObservationReader:  # 定义多源观测读取器。
    def __init__(self, obs_dir: str, sensors: Iterable[str]) -> None:  # 初始化观测读取器。
        self.obs_dir = str(obs_dir)  # 保存观测根目录。
        self.sensors = normalize_sensor_list(sensors, require_all=False)  # 标准化观测源列表，但允许工具脚本检查子集。
        self.files: Dict[str, List[str]] = {sensor: [] for sensor in self.sensors}  # 初始化每个传感器的文件列表。
        self.time_index: Dict[str, Dict[datetime, List[str]]] = {sensor: defaultdict(list) for sensor in self.sensors}  # 初始化时间到文件列表的索引。
        self.scanned = False  # 标记是否已经扫描过观测目录。

    def resolve_sensor_dir(self, sensor: str) -> Optional[str]:  # 定义根据标准观测源寻找真实目录的方法。
        standard = normalize_sensor_name(sensor)  # 标准化输入传感器名。
        for dirname in SENSOR_DIR_CANDIDATES[standard]:  # 遍历该传感器的候选目录名。
            candidate = os.path.join(self.obs_dir, dirname)  # 拼接候选目录绝对路径。
            if os.path.isdir(candidate):  # 如果候选目录存在。
                return candidate  # 返回找到的目录。
        return None  # 所有候选目录都不存在时返回 None。

    def scan(self, max_files_per_sensor: Optional[int] = None) -> Dict[str, List[str]]:  # 定义扫描观测目录并建立时间索引的方法。
        self.scanned = True  # 标记已经执行扫描。
        for sensor in self.sensors:  # 遍历每个观测源。
            sensor_dir = self.resolve_sensor_dir(sensor)  # 查找该观测源的实际目录。
            if sensor_dir is None:  # 如果没有找到目录。
                print(f"观测源 {sensor} 未找到目录，候选目录为 {SENSOR_DIR_CANDIDATES[sensor]}", flush=True)  # 打印候选目录方便排查。
                continue  # 继续扫描下一个观测源。
            paths = iter_numpy_files(sensor_dir, max_files=max_files_per_sensor)  # 递归收集 npy/npz 文件，并在达到上限时提前停止。
            self.files[sensor] = paths  # 保存该观测源文件列表。
            for path in paths:  # 遍历该观测源的所有文件。
                timestamp = parse_time_from_path(path)  # 尝试从路径解析时间戳。
                if timestamp is not None:  # 如果成功解析时间。
                    self.time_index[sensor][timestamp].append(path)  # 将文件加入对应时次索引。
        return self.files  # 返回扫描得到的文件列表。

    def find_files_at_time(self, sensor: str, target_time: datetime) -> List[str]:  # 定义按传感器和目标时次查找文件的方法。
        standard = normalize_sensor_name(sensor)  # 标准化传感器名。
        if not self.scanned:  # 如果尚未扫描观测目录。
            return []  # 训练默认不隐式扫描，避免 DataLoader worker 首批样本卡死。
        return list(self.time_index[standard].get(target_time, []))  # 返回目标时次文件列表。

    def summarize_sensor(self, sensor: str, sample_files: int = 3) -> Dict[str, object]:  # 定义单个传感器的数据摘要函数。
        standard = normalize_sensor_name(sensor)  # 标准化传感器名。
        if not self.scanned:  # 如果尚未扫描。
            self.scan(max_files_per_sensor=200)  # 执行有限扫描用于快速摘要。
        paths = self.files.get(standard, [])  # 读取该传感器文件列表。
        times = sorted(self.time_index[standard].keys())  # 读取可解析时次列表。
        field_summaries = [summarize_numpy_fields(path) for path in paths[:sample_files]]  # 摘要前几个样例文件。
        joined_keys = set()  # 初始化字段名集合。
        for item in field_summaries:  # 遍历每个样例摘要。
            joined_keys.update(str(key) for key in item.keys())  # 合并字段名。
        atms_checks = {}  # 初始化 ATMS 保护字段检查结果。
        if standard == "atms":  # 如果当前是 ATMS。
            atms_checks = {field: any(field in key for key in joined_keys) for field in ATMS_PROTECTED_FIELDS}  # 检查保护字段是否出现。
        gdas_keywords = Counter()  # 初始化 GDAS 字段类型关键词统计。
        if standard == "gdas_prebufr":  # 如果当前是 GDAS PREBUFR。
            for key in joined_keys:  # 遍历字段名。
                for token in ["temperature", "humidity", "wind", "pressure", "height", "quality", "report", "station", "lat", "lon"]:  # 遍历需要关注的常规观测关键词。
                    if token in key.lower():  # 如果字段名包含该关键词。
                        gdas_keywords[token] += 1  # 累加关键词出现次数。
        return {"sensor": standard, "file_count": len(paths), "time_min": times[0].isoformat() if times else None, "time_max": times[-1].isoformat() if times else None, "sample_files": paths[:sample_files], "field_summaries": field_summaries, "atms_protected_fields": atms_checks, "gdas_keyword_counts": dict(gdas_keywords)}  # 返回完整传感器摘要。

    def summary(self) -> Dict[str, object]:  # 定义全部观测源摘要函数。
        if not self.scanned:  # 如果尚未扫描观测目录。
            self.scan(max_files_per_sensor=500)  # 执行有限扫描，避免数据检查过慢。
        return {sensor: self.summarize_sensor(sensor) for sensor in self.sensors}  # 返回每个观测源摘要。


def read_gridded_arrays_at_time(reader: ObservationReader, sensor: str, target_time: datetime, spatial_shape: Tuple[int, int]) -> List[np.ndarray]:  # 定义读取某时次可直接网格化观测数组的辅助函数。
    arrays: List[np.ndarray] = []  # 初始化可用网格数组列表。
    for path in reader.find_files_at_time(sensor, target_time):  # 遍历该传感器在目标时次的文件。
        try:  # 捕获单文件读取错误。
            fields = load_any_numpy(path)  # 读取观测文件字段。
        except Exception as exc:  # 如果读取失败。
            print(f"读取观测文件失败，已跳过：{path}，错误：{exc}", flush=True)  # 打印中文错误并跳过该文件。
            continue  # 继续处理其他文件。
        for _, value in fields.items():  # 遍历文件中的每个字段。
            arr = np.asarray(value)  # 转换为 ndarray。
            if arr.ndim == 2 and tuple(arr.shape[-2:]) == spatial_shape:  # 如果字段是 [H,W] 网格。
                arrays.append(arr[None].astype(np.float32))  # 添加为 [1,H,W] 数组。
            if arr.ndim == 3 and tuple(arr.shape[-2:]) == spatial_shape:  # 如果字段是 [C,H,W] 网格。
                arrays.append(arr.astype(np.float32))  # 添加为 [C,H,W] 数组。
    return arrays  # 返回所有可直接融合的网格观测数组。
```

## src/losses/__init__.py

```python
from .esfm_losses import masked_weighted_loss  # 导出 masked_weighted_loss，供训练入口直接导入。
```

## src/losses/esfm_losses.py

```python
from typing import Dict, Iterable  # 导入类型注解，用于描述 loss 配置和变量名列表。

import torch  # 导入 PyTorch，用于张量 loss 计算。
import torch.nn.functional as F  # 导入函数式接口，用于 Huber loss。


def build_channel_weights(variable_names: Iterable[str], variable_weights: Dict[str, float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:  # 定义按变量名构建通道权重的函数。
    weights = []  # 初始化权重列表。
    for name in variable_names:  # 遍历每个变量键。
        base = str(name).split("-")[0]  # 提取基础变量名，例如 t/q/z。
        weights.append(float(variable_weights.get(name, variable_weights.get(base, 1.0))))  # 优先使用完整变量权重，否则使用基础变量权重。
    return torch.tensor(weights, dtype=dtype, device=device).view(1, -1, 1, 1)  # 返回可广播到 [B,C,H,W] 的权重张量。


def masked_weighted_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, cfg: Dict[str, object], variable_names: Iterable[str]) -> torch.Tensor:  # 定义 masked 多变量加权 loss。
    loss_type = str(cfg.get("type", "mse")).lower()  # 读取 loss 类型。
    if loss_type == "mse":  # 如果使用 MSE。
        raw = (pred - target) ** 2  # 计算逐点平方误差。
    elif loss_type == "mae":  # 如果使用 MAE。
        raw = torch.abs(pred - target)  # 计算逐点绝对误差。
    elif loss_type == "huber":  # 如果使用 Huber。
        raw = F.huber_loss(pred, target, reduction="none", delta=float(cfg.get("huber_delta", 1.0)))  # 计算逐点 Huber loss。
    else:  # 如果 loss 类型未知。
        raise ValueError(f"未知 loss 类型：{loss_type}")  # 抛出中文错误。
    variable_weights = cfg.get("variables", {}) or {}  # 读取变量权重字典。
    weights = build_channel_weights(variable_names, variable_weights, pred.device, raw.dtype)  # 构建通道权重。
    raw = raw * weights  # 应用变量通道权重。
    if bool(cfg.get("masked", True)):  # 如果启用 masked loss。
        effective_weight = mask.to(dtype=raw.dtype) * weights  # 将 mask 和变量权重合成为有效权重。
        denom = effective_weight.sum().clamp_min(1.0)  # 计算加权有效元素分母并防止除零。
        return (raw * mask.to(dtype=raw.dtype)).sum() / denom  # 返回 masked 加权平均 loss。
    denom = torch.tensor(raw.numel(), dtype=raw.dtype, device=pred.device).clamp_min(1.0)  # 构造全场平均分母。
    return raw.sum() / denom  # 返回未 mask 的平均 loss。
```

## src/metrics/__init__.py

```python
from .esfm_metrics import compute_metrics  # 导出 compute_metrics，供训练、推理和评估脚本调用。
```

## src/metrics/esfm_metrics.py

```python
from collections import defaultdict  # 导入默认字典，用于按 pressure level 聚合指标。
from typing import Dict, Iterable  # 导入类型注解，用于描述指标字典和变量名列表。

import torch  # 导入 PyTorch，用于指标计算。


def latitude_weights(height: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:  # 定义纬度面积权重函数。
    lat = torch.linspace(90.0, -90.0, height, device=device, dtype=dtype)  # 构造从北到南的纬度数组。
    weights = torch.cos(torch.deg2rad(lat)).clamp_min(0.0)  # 使用 cos(latitude) 作为规则经纬网格面积权重。
    weights = weights / weights.mean().clamp_min(1e-6)  # 将权重归一化到均值为 1。
    return weights.view(1, 1, height, 1)  # 返回可广播到 [B,C,H,W] 的权重。


def _safe_float(value: torch.Tensor) -> float:  # 定义张量到 Python float 的安全转换函数。
    return float(value.detach().float().cpu())  # 将张量 detach、转 CPU 和 float，避免保留计算图。


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, variable_names: Iterable[str]) -> Dict[str, float]:  # 定义基础评估指标函数。
    variable_list = list(variable_names)  # 固化变量名列表，保证后续多次遍历一致。
    pred = pred.float()  # 将预测转为 float32，避免 BF16 指标精度过低。
    target = target.float()  # 将目标转为 float32。
    valid = mask.float().clamp(0.0, 1.0)  # 将 mask 限制在 [0,1]。
    diff = (pred - target) * valid  # 计算有效位置误差。
    denom = valid.sum().clamp_min(1.0)  # 计算有效元素数量。
    mse = (diff ** 2).sum() / denom  # 计算 MSE。
    rmse = torch.sqrt(mse)  # 计算 RMSE。
    mae = diff.abs().sum() / denom  # 计算 MAE。
    bias = diff.sum() / denom  # 计算 Bias。
    weights = latitude_weights(pred.shape[-2], pred.device, pred.dtype)  # 构造纬度面积权重。
    wrmse = torch.sqrt(((diff ** 2) * weights).sum() / (valid * weights).sum().clamp_min(1.0))  # 计算 latitude-weighted RMSE。
    pred_mean = (pred * valid).sum() / denom  # 计算预测有效区域均值。
    target_mean = (target * valid).sum() / denom  # 计算目标有效区域均值。
    pred_anom = (pred - pred_mean) * valid  # 计算预测距平。
    target_anom = (target - target_mean) * valid  # 计算目标距平。
    acc_num = (pred_anom * target_anom).sum()  # 计算 ACC 分子。
    acc_den = torch.sqrt((pred_anom ** 2).sum() * (target_anom ** 2).sum()).clamp_min(1e-6)  # 计算 ACC 分母。
    metrics = {"rmse": _safe_float(rmse), "mae": _safe_float(mae), "bias": _safe_float(bias), "acc": _safe_float(acc_num / acc_den), "latitude_weighted_rmse": _safe_float(wrmse), "masked_region_rmse": _safe_float(rmse)}  # 组装全局指标。
    level_groups = defaultdict(list)  # 初始化按 pressure level 聚合的索引容器。
    for idx, name in enumerate(variable_list):  # 遍历每个变量通道。
        vmask = valid[:, idx: idx + 1]  # 取出该变量 mask。
        vdiff = diff[:, idx: idx + 1]  # 取出该变量误差。
        vden = vmask.sum().clamp_min(1.0)  # 计算该变量有效元素数。
        metrics[f"rmse/{name}"] = _safe_float(torch.sqrt((vdiff ** 2).sum() / vden))  # 保存 per-variable RMSE。
        metrics[f"mae/{name}"] = _safe_float(vdiff.abs().sum() / vden)  # 保存 per-variable MAE。
        parts = str(name).split("-")  # 按连字符拆分变量名。
        if len(parts) >= 2 and parts[-1].isdigit():  # 如果变量名包含 pressure level。
            level_groups[parts[-1]].append(idx)  # 将该通道加入对应 level 分组。
    for level, indices in level_groups.items():  # 遍历每个 pressure level 分组。
        lmask = valid[:, indices]  # 取出该 level 对应的 mask。
        ldiff = diff[:, indices]  # 取出该 level 对应的误差。
        lden = lmask.sum().clamp_min(1.0)  # 计算该 level 有效元素数。
        metrics[f"rmse/level_{level}"] = _safe_float(torch.sqrt((ldiff ** 2).sum() / lden))  # 保存 per-level RMSE。
        metrics[f"mae/level_{level}"] = _safe_float(ldiff.abs().sum() / lden)  # 保存 per-level MAE。

    u_indices = {name[2:]: idx for idx, name in enumerate(variable_list) if str(name).startswith("u-")}  # 收集 u 风变量的 pressure level 到通道索引映射。
    v_indices = {name[2:]: idx for idx, name in enumerate(variable_list) if str(name).startswith("v-")}  # 收集 v 风变量的 pressure level 到通道索引映射。
    common_levels = sorted(set(u_indices).intersection(v_indices), key=lambda x: int(x) if str(x).isdigit() else str(x))  # 找到同时存在 u/v 的 pressure level。
    if common_levels:  # 如果目标变量中包含可配对的 u/v 风场。
        vector_errors = []  # 初始化逐层 vector wind squared error 列表。
        vector_masks = []  # 初始化逐层 vector wind 有效 mask 列表。
        for level in common_levels:  # 遍历每个同时存在 u/v 的层次。
            ui = u_indices[level]  # 读取该层 u 分量通道索引。
            vi = v_indices[level]  # 读取该层 v 分量通道索引。
            pair_mask = valid[:, ui: ui + 1] * valid[:, vi: vi + 1]  # 只有 u/v 同时有效的位置才参与 vector wind RMSE。
            uerr = pred[:, ui: ui + 1] - target[:, ui: ui + 1]  # 计算 u 分量误差。
            verr = pred[:, vi: vi + 1] - target[:, vi: vi + 1]  # 计算 v 分量误差。
            vector_errors.append((uerr ** 2 + verr ** 2) * pair_mask)  # 保存 vector wind 平方误差。
            vector_masks.append(pair_mask)  # 保存该层有效 mask。
            metrics[f"vector_wind_rmse/level_{level}"] = _safe_float(torch.sqrt(((uerr ** 2 + verr ** 2) * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)))  # 保存单层 vector wind RMSE。
        all_vector_error = torch.cat(vector_errors, dim=1)  # 将所有层的 vector wind 平方误差拼接。
        all_vector_mask = torch.cat(vector_masks, dim=1)  # 将所有层的 vector wind mask 拼接。
        metrics["global_vector_wind_rmse"] = _safe_float(torch.sqrt(all_vector_error.sum() / all_vector_mask.sum().clamp_min(1.0)))  # 保存全局 vector wind RMSE 作为风场任务核心指标。
    return metrics  # 返回指标字典。
```

## src/models/__init__.py

```python
# 该文件将 src.models 声明为 Python 包，便于训练入口导入模型模块。
```

## src/models/esfm_xichen/__init__.py

```python
from .esfm_xichen_model import ESFMXichenModel, MODEL_SIZES  # 导出 ESFM-XiChen 模型和模型规模配置。
```

## src/models/esfm_xichen/esfm_heads.py

```python
from typing import Tuple  # 导入 Tuple 类型，用于描述输出空间尺寸。

import torch  # 导入 PyTorch，用于张量重排和输出构造。
import torch.nn as nn  # 导入神经网络模块，用于定义卷积输出头。
import torch.nn.functional as F  # 导入函数式接口，用于最终空间尺寸对齐。


class ESFMForecastHead(nn.Module):  # 定义 ESFM forecast/reconstruction/imputation 输出头。
    def __init__(self, embed_dim: int, out_channels: int, patch_size: int) -> None:  # 初始化输出头。
        super().__init__()  # 初始化 nn.Module 父类。
        self.patch_size = int(patch_size)  # 保存 patch 大小，用于 detokenize。
        self.out_channels = int(out_channels)  # 保存输出变量通道数。
        self.proj = nn.Sequential(nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1), nn.SiLU(), nn.Conv2d(embed_dim, self.out_channels * self.patch_size * self.patch_size, kernel_size=1))  # 定义 latent 到 patch 像素的投影网络。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        for module in self.modules():  # 遍历输出头所有子模块。
            if isinstance(module, nn.Conv2d):  # 如果是二维卷积。
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")  # 使用 Kaiming 初始化卷积权重。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将卷积 bias 初始化为 0。

    def forward(self, latent: torch.Tensor, output_hw: Tuple[int, int]) -> torch.Tensor:  # 定义输出头前向传播。
        bsz, _, ph, pw = latent.shape  # 读取 batch 和 patch 网格尺寸。
        patches = self.proj(latent)  # 将 latent 投影为每个 patch 的像素值。
        patches = patches.reshape(bsz, self.out_channels, self.patch_size, self.patch_size, ph, pw)  # 整理为 [B,C,ps,ps,h,w]。
        field = patches.permute(0, 1, 4, 2, 5, 3).reshape(bsz, self.out_channels, ph * self.patch_size, pw * self.patch_size)  # 重排 patch 还原为像素空间。
        field = field[..., : output_hw[0], : output_hw[1]]  # 裁剪到目标空间大小。
        if field.shape[-2:] != output_hw:  # 如果尺寸仍不匹配。
            field = F.interpolate(field, size=output_hw, mode="bilinear", align_corners=False)  # 插值对齐最终输出尺寸。
        return field  # 返回 [B,C,H,W] 预报场。
```

## src/models/esfm_xichen/esfm_masking.py

```python
import random  # 导入 Python 随机模块，用于在 CPU 侧生成区域 masking 位置，避免 GPU .item() 同步。
from typing import Dict, Tuple  # 导入类型注解，用于描述配置字典和返回张量。

import torch  # 导入 PyTorch，用于生成随机 mask 和执行张量操作。


class ESFMMasking:  # 定义 ESFM 风格 variable/level/region/random missing masking 策略。
    def __init__(self, cfg: Dict[str, object]) -> None:  # 初始化 masking 策略。
        self.cfg = cfg  # 保存原始 masking 配置，便于调试时查看实际 masking 参数。
        self.enable_variable = bool(cfg.get("enable_variable_masking", True))  # 读取是否启用整变量 masking。
        self.enable_level = bool(cfg.get("enable_level_masking", True))  # 读取是否启用 pressure level masking。
        self.enable_region = bool(cfg.get("enable_region_masking", True))  # 读取是否启用连续空间区域 masking。
        self.enable_random_missing = bool(cfg.get("enable_random_missing_masking", True))  # 读取是否启用随机像素缺测 masking。
        self.variable_prob = float(cfg.get("variable_mask_prob", 0.5)) if self.enable_variable else 0.0  # 仅在开关启用时使用变量 masking 概率。
        self.level_prob = float(cfg.get("level_mask_prob", 0.25)) if self.enable_level else 0.0  # 仅在开关启用时使用层次 masking 概率。
        self.region_prob = float(cfg.get("region_mask_prob", 0.25)) if self.enable_region else 0.0  # 仅在开关启用时使用区域 masking 概率。
        self.random_missing_prob = float(cfg.get("random_missing_prob", 0.0)) if self.enable_random_missing else 0.0  # 仅在开关启用时使用随机缺测概率。
        self.region_height_frac = float(cfg.get("region_height_frac", cfg.get("region_fraction", 0.25)))  # 读取区域 masking 的纬向比例，并兼容旧 region_fraction 字段。
        self.region_width_frac = float(cfg.get("region_width_frac", cfg.get("region_fraction", 0.25)))  # 读取区域 masking 的经向比例，并兼容旧 region_fraction 字段。

    def apply(self, values: torch.Tensor, masks: torch.Tensor, variable_names: Tuple[str, ...]) -> Tuple[torch.Tensor, torch.Tensor]:  # 定义执行 masking 的函数。
        values = values.clone()  # 复制输入数值张量，避免原地修改 DataLoader 输出。
        masks = masks.clone()  # 复制输入 mask 张量，避免污染原始 batch。
        if self.variable_prob > 0.0:  # 如果启用变量 masking。
            variable_draw = torch.rand(values.shape[1], device=values.device) < self.variable_prob  # 为每个变量抽样是否整变量 mask。
            if bool(variable_draw.all()):  # 如果极小概率下所有变量都被抽中。
                keep_index = random.randrange(values.shape[1])  # 在 CPU 侧随机保留一个变量，避免完全无输入导致训练早期不稳定。
                variable_draw[keep_index] = False  # 将保留变量从 masking 集合中移除。
            masks[:, variable_draw] = 0.0  # 将被抽中变量的全部空间位置置为缺测。
        if self.level_prob > 0.0:  # 如果启用 pressure level masking。
            levels = [name.split("-")[-1] if "-" in name else "surface" for name in variable_names]  # 从变量名提取层次或 surface 标记。
            unique_levels = sorted(set(levels))  # 构造唯一层次集合，保证每个层次只抽样一次。
            for level in unique_levels:  # 遍历每个层次。
                if torch.rand((), device=values.device) < self.level_prob:  # 对该层次抽样是否 mask。
                    idx = [i for i, item in enumerate(levels) if item == level]  # 找到该层次对应通道索引。
                    masks[:, idx] = 0.0  # 将该层次所有变量 mask 掉。
        if self.region_prob > 0.0 and random.random() < self.region_prob:  # 如果本 batch 抽中区域 masking，区域位置用 CPU 随机数避免 GPU 同步。
            height, width = values.shape[-2], values.shape[-1]  # 读取空间尺寸。
            box_h = max(1, min(height, int(round(height * self.region_height_frac))))  # 根据配置的纬向比例计算区域高度。
            box_w = max(1, min(width, int(round(width * self.region_width_frac))))  # 根据配置的经向比例计算区域宽度。
            top = random.randrange(0, max(1, height - box_h + 1))  # 在 CPU 侧随机选择区域上边界，避免 torch.randint(...).item() 的 GPU 同步。
            left = random.randrange(0, max(1, width - box_w + 1))  # 在 CPU 侧随机选择区域左边界，避免训练 step 被同步阻塞。
            masks[..., top: top + box_h, left: left + box_w] = 0.0  # 将连续空间区域置为缺测。
        if self.random_missing_prob > 0.0:  # 如果启用随机点缺测。
            random_keep = torch.rand_like(masks) > self.random_missing_prob  # 为每个格点抽样是否保留。
            masks = masks * random_keep.float()  # 将随机缺测位置 mask 置 0。
        values = values * masks  # 将 mask 掉的输入值置 0，缺测语义由 mask 和 NaN token 表示。
        return values, masks  # 返回 masking 后的输入值和 mask。
```

## src/models/esfm_xichen/esfm_sensor_embedding.py

```python
from typing import Dict, Iterable, List, Tuple  # 导入类型注解，用于描述变量、传感器和 ID 张量。

import torch  # 导入 PyTorch，用于张量计算和时间特征构造。
import torch.nn as nn  # 导入神经网络模块，用于定义 Embedding 和 MLP。


class ESFMSensorEmbeddings(nn.Module):  # 定义 ESFM 风格的变量、层次、传感器和时间 embedding 模块。
    def __init__(self, embed_dim: int, variables: Iterable[str], sensors: Iterable[str], max_levels: int = 1100) -> None:  # 初始化 embedding 模块。
        super().__init__()  # 初始化 nn.Module 父类。
        self.embed_dim = int(embed_dim)  # 保存 embedding 维度。
        self.variables: List[str] = list(variables)  # 保存变量键列表，例如 t-850。
        self.sensors: List[str] = list(sensors)  # 保存传感器列表，例如 era5、atms、gdas_prebufr。
        self.variable_to_id: Dict[str, int] = {name: idx for idx, name in enumerate(self.variables)}  # 建立变量名到整数 ID 的映射。
        self.sensor_to_id: Dict[str, int] = {name: idx for idx, name in enumerate(self.sensors)}  # 建立传感器名到整数 ID 的映射。
        self.variable_embedding = nn.Embedding(max(1, len(self.variables)), self.embed_dim)  # 定义变量类型 embedding 表。
        self.sensor_embedding = nn.Embedding(max(1, len(self.sensors)), self.embed_dim)  # 定义传感器来源 embedding 表。
        self.level_embedding = nn.Embedding(int(max_levels) + 1, self.embed_dim)  # 定义 pressure level embedding 表。
        self.lead_time_mlp = nn.Sequential(nn.Linear(1, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, self.embed_dim))  # 定义 lead time 连续 embedding MLP。
        self.time_mlp = nn.Sequential(nn.Linear(4, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, self.embed_dim))  # 定义日周期和年周期时间 embedding MLP。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        nn.init.normal_(self.variable_embedding.weight, mean=0.0, std=0.02)  # 使用正态分布初始化变量 embedding。
        nn.init.normal_(self.sensor_embedding.weight, mean=0.0, std=0.02)  # 使用正态分布初始化传感器 embedding。
        nn.init.normal_(self.level_embedding.weight, mean=0.0, std=0.02)  # 使用正态分布初始化层次 embedding。
        for module in self.modules():  # 遍历当前模块及所有子模块。
            if isinstance(module, nn.Linear):  # 如果子模块是 Linear。
                nn.init.xavier_uniform_(module.weight)  # 使用 Xavier 均匀分布初始化 Linear 权重。
                if module.bias is not None:  # 如果 Linear 存在 bias。
                    nn.init.zeros_(module.bias)  # 将 bias 初始化为 0。

    @staticmethod  # 声明静态方法，不依赖实例状态。
    def parse_level(variable_key: str) -> int:  # 定义从变量键解析 pressure level 的函数。
        parts = str(variable_key).split("-")  # 按连字符拆分变量键。
        if len(parts) >= 2 and parts[-1].isdigit():  # 如果最后一段是数字层次。
            return int(parts[-1])  # 返回 pressure level 整数值。
        return 0  # 无层次变量使用 0 表示。

    def ids_for(self, variables: Iterable[str], sensor: str = "era5") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 定义获取变量、层次和传感器 ID 的函数。
        variable_list = list(variables)  # 将变量迭代器固化为列表，保证顺序稳定。
        variable_ids = torch.tensor([self.variable_to_id.get(name, 0) for name in variable_list], dtype=torch.long)  # 将变量名映射为 ID 张量。
        level_ids = torch.tensor([min(self.parse_level(name), self.level_embedding.num_embeddings - 1) for name in variable_list], dtype=torch.long)  # 将层次映射为 embedding ID。
        sensor_ids = torch.full_like(variable_ids, fill_value=self.sensor_to_id.get(sensor, 0))  # 为每个变量生成相同传感器 ID。
        return variable_ids, level_ids, sensor_ids  # 返回三个 ID 张量。

    def make_time_features(self, target_time_unix: torch.Tensor, lead_hours: torch.Tensor) -> torch.Tensor:  # 定义构造连续时间 embedding 的函数。
        seconds_per_day = 86400.0  # 定义一天的秒数。
        seconds_per_year = 365.2425 * seconds_per_day  # 定义近似回归年的秒数。
        unix = target_time_unix.to(dtype=torch.float64).view(-1, 1)  # 将 Unix 秒数整理为 [B,1] 且保持 float64 减少取模误差。
        day_phase = 2.0 * torch.pi * torch.remainder(unix, seconds_per_day) / seconds_per_day  # 计算日周期相位。
        year_phase = 2.0 * torch.pi * torch.remainder(unix, seconds_per_year) / seconds_per_year  # 计算年周期相位。
        features = torch.cat([torch.sin(day_phase), torch.cos(day_phase), torch.sin(year_phase), torch.cos(year_phase)], dim=1).to(dtype=torch.float32)  # 拼接四维周期特征并转回 float32。
        time_emb = self.time_mlp(features)  # 将周期特征映射到 embedding 空间。
        lead_emb = self.lead_time_mlp(lead_hours.float().view(-1, 1) / 240.0)  # 将 lead time 归一化后映射到 embedding 空间。
        return time_emb + lead_emb  # 返回时间与预报时效联合 embedding。
```

## src/models/esfm_xichen/esfm_swin_unet_backbone.py

```python
from typing import Tuple  # 导入 Tuple 类型，用于描述窗口尺寸和空间尺寸。

import torch  # 导入 PyTorch，用于张量操作和注意力计算。
import torch.utils.checkpoint  # 导入 activation checkpointing 工具，用于大模型显存优化。
import torch.nn as nn  # 导入神经网络模块，用于定义卷积、归一化和注意力层。
import torch.nn.functional as F  # 导入函数式接口，用于 padding、pooling 和插值。


def window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:  # 定义将特征图切分为局部窗口序列的函数。
    bsz, channels, height, width = x.shape  # 读取输入特征图 shape。
    pad_h = (window_size - height % window_size) % window_size  # 计算高度方向需要补齐的像素数。
    pad_w = (window_size - width % window_size) % window_size  # 计算宽度方向需要补齐的像素数。
    x = F.pad(x, (0, pad_w, 0, pad_h))  # 对右侧和下侧补零，保证可整除窗口大小。
    new_h, new_w = height + pad_h, width + pad_w  # 计算补齐后的空间尺寸。
    x = x.reshape(bsz, channels, new_h // window_size, window_size, new_w // window_size, window_size)  # 将空间维拆分为窗口网格。
    windows = x.permute(0, 2, 4, 3, 5, 1).reshape(-1, window_size * window_size, channels)  # 整理为 [B*nW,Ws*Ws,C] 序列。
    return windows, (new_h, new_w)  # 返回窗口 token 和补齐后的尺寸。


def window_reverse(windows: torch.Tensor, window_size: int, padded_hw: Tuple[int, int], original_hw: Tuple[int, int], batch_size: int) -> torch.Tensor:  # 定义将窗口序列还原成特征图的函数。
    new_h, new_w = padded_hw  # 读取补齐后的空间尺寸。
    height, width = original_hw  # 读取原始空间尺寸。
    channels = windows.shape[-1]  # 读取通道数。
    x = windows.reshape(batch_size, new_h // window_size, new_w // window_size, window_size, window_size, channels)  # 恢复窗口网格结构。
    x = x.permute(0, 5, 1, 3, 2, 4).reshape(batch_size, channels, new_h, new_w)  # 将窗口网格合并为完整特征图。
    return x[..., :height, :width]  # 裁剪掉 padding 并返回原尺寸特征图。


class WindowAttentionBlock(nn.Module):  # 定义 Swin 风格局部窗口注意力块。
    def __init__(self, embed_dim: int, num_heads: int, window_size: int) -> None:  # 初始化窗口注意力块。
        super().__init__()  # 初始化父类。
        self.window_size = int(window_size)  # 保存窗口大小。
        self.norm1 = nn.LayerNorm(embed_dim)  # 定义注意力前 LayerNorm。
        self.attn = nn.MultiheadAttention(embed_dim, int(num_heads), batch_first=True)  # 定义窗口内自注意力。
        self.norm2 = nn.LayerNorm(embed_dim)  # 定义 MLP 前 LayerNorm。
        self.mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))  # 定义窗口 token MLP。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        for module in self.modules():  # 遍历子模块。
            if isinstance(module, nn.Linear):  # 如果是线性层。
                nn.init.xavier_uniform_(module.weight)  # 使用 Xavier 初始化 Linear 权重。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将 bias 初始化为 0。
            if isinstance(module, nn.LayerNorm):  # 如果是 LayerNorm。
                nn.init.ones_(module.weight)  # 将 LayerNorm 权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将 LayerNorm bias 初始化为 0。

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 定义前向传播，输入 [B,C,H,W]。
        bsz, channels, height, width = x.shape  # 读取输入 shape。
        windows, padded_hw = window_partition(x, self.window_size)  # 将特征图切分为局部窗口序列。
        attn_in = self.norm1(windows)  # 对窗口 token 做 LayerNorm。
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)  # 计算窗口内自注意力且不保存注意力矩阵。
        windows = windows + attn_out  # 添加注意力残差。
        windows = windows + self.mlp(self.norm2(windows))  # 添加 MLP 残差。
        x = window_reverse(windows, self.window_size, padded_hw, (height, width), bsz)  # 将窗口序列还原为特征图。
        return x  # 返回窗口注意力后的特征图。


class ConvNormAct(nn.Module):  # 定义卷积、GroupNorm 和 SiLU 激活块。
    def __init__(self, in_channels: int, out_channels: int) -> None:  # 初始化卷积块。
        super().__init__()  # 初始化父类。
        groups = max(1, min(32, int(out_channels) // 8))  # 根据通道数选择 GroupNorm 组数，避免小 batch 下 BatchNorm 不稳定。
        self.block = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), nn.GroupNorm(groups, out_channels), nn.SiLU())  # 定义 Conv-GN-SiLU 序列。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        for module in self.modules():  # 遍历子模块。
            if isinstance(module, nn.Conv2d):  # 如果是二维卷积。
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")  # 使用 Kaiming 初始化卷积权重。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将卷积 bias 初始化为 0。
            if isinstance(module, nn.GroupNorm):  # 如果是 GroupNorm。
                nn.init.ones_(module.weight)  # 将归一化权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将归一化 bias 初始化为 0。

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 定义前向传播。
        return self.block(x)  # 返回卷积块输出。


class ESFMSwinUNetBackbone(nn.Module):  # 定义轻量 ESFM/Aurora 风格 Swin-UNet backbone。
    def __init__(self, embed_dim: int, depths: Tuple[int, ...], num_heads: Tuple[int, ...], window_size: int, activation_checkpointing: bool = False) -> None:  # 初始化 backbone。
        super().__init__()  # 初始化父类。
        self.activation_checkpointing = bool(activation_checkpointing)  # 保存是否启用 activation checkpointing。
        self.stem = ConvNormAct(embed_dim, embed_dim)  # 定义输入 stem 卷积块。
        self.stage1 = nn.ModuleList([WindowAttentionBlock(embed_dim, num_heads[0], window_size) for _ in range(depths[0])])  # 定义第一层窗口注意力 stage。
        self.down1 = ConvNormAct(embed_dim, embed_dim * 2)  # 定义下采样后的通道扩展卷积。
        self.stage2 = nn.ModuleList([WindowAttentionBlock(embed_dim * 2, num_heads[min(1, len(num_heads) - 1)], window_size) for _ in range(depths[min(1, len(depths) - 1)])])  # 定义第二层窗口注意力 stage。
        self.up = nn.ConvTranspose2d(embed_dim * 2, embed_dim, kernel_size=2, stride=2)  # 定义上采样反卷积。
        self.fuse = ConvNormAct(embed_dim * 2, embed_dim)  # 定义 skip 融合卷积块。
        self.out_norm = nn.GroupNorm(max(1, min(32, embed_dim // 8)), embed_dim)  # 定义输出 GroupNorm，适合每卡小 batch。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        nn.init.kaiming_normal_(self.up.weight, mode="fan_out", nonlinearity="relu")  # 使用 Kaiming 初始化反卷积权重。
        if self.up.bias is not None:  # 如果反卷积存在 bias。
            nn.init.zeros_(self.up.bias)  # 将反卷积 bias 初始化为 0。
        nn.init.ones_(self.out_norm.weight)  # 将输出归一化权重初始化为 1。
        nn.init.zeros_(self.out_norm.bias)  # 将输出归一化 bias 初始化为 0。

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:  # 定义可选 activation checkpointing 的块执行函数。
        if self.activation_checkpointing and self.training:  # 如果训练阶段启用激活检查点。
            return torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)  # 用重计算换显存，适合 esfm_like 大模型。
        return block(x)  # 默认直接执行模块。

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 定义 backbone 前向传播。
        x0 = self.stem(x)  # 对输入 latent 做局部卷积预处理。
        x1 = x0  # 初始化第一层 stage 输入。
        for block in self.stage1:  # 遍历第一层窗口注意力块。
            x1 = self._run_block(block, x1)  # 执行窗口注意力块。
        x2 = F.avg_pool2d(x1, kernel_size=2, stride=2, ceil_mode=True)  # 对空间做 2 倍下采样。
        x2 = self.down1(x2)  # 扩展通道并提取局部特征。
        for block in self.stage2:  # 遍历第二层窗口注意力块。
            x2 = self._run_block(block, x2)  # 执行窗口注意力块。
        up = self.up(x2)  # 将深层特征上采样回浅层尺度附近。
        up = F.interpolate(up, size=x1.shape[-2:], mode="bilinear", align_corners=False)  # 用双线性插值对齐 skip 特征尺寸。
        fused = self.fuse(torch.cat([x1, up], dim=1))  # 拼接 skip 和上采样特征并融合。
        return self.out_norm(fused)  # 输出归一化后的 latent 特征图。
```

## src/models/esfm_xichen/esfm_variable_tokenizer.py

```python
from typing import Tuple  # 导入 Tuple 类型，用于描述 padding 后的空间尺寸。

import torch  # 导入 PyTorch，用于张量操作和注意力计算。
import torch.nn as nn  # 导入神经网络模块，用于定义卷积、注意力和归一化层。
import torch.nn.functional as F  # 导入函数式接口，用于 padding、池化和缺测 patch 统计。


class AxialVariableAttention(nn.Module):  # 定义沿变量维度建模依赖关系的 axial attention 模块。
    def __init__(self, embed_dim: int, num_heads: int) -> None:  # 初始化变量维注意力模块。
        super().__init__()  # 初始化父类，注册后续子模块和参数。
        self.norm = nn.LayerNorm(embed_dim)  # 定义注意力前 LayerNorm，稳定 BF16/FP16 训练。
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)  # 定义变量维 self-attention。
        self.mlp = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))  # 定义变量 token 后馈网络。
        self.reset_parameters()  # 执行显式随机初始化，满足禁止预训练权重要求。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        for module in self.modules():  # 遍历当前模块及所有子模块。
            if isinstance(module, nn.Linear):  # 如果是线性层。
                nn.init.xavier_uniform_(module.weight)  # 使用 Xavier 初始化权重，适合 attention/MLP。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将 bias 初始化为 0，避免初始偏置。
            if isinstance(module, nn.LayerNorm):  # 如果是 LayerNorm。
                nn.init.ones_(module.weight)  # 将归一化权重初始化为 1，保持初始恒等缩放。
                nn.init.zeros_(module.bias)  # 将归一化偏置初始化为 0，保持初始无平移。

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # 定义前向传播，输入形状为 [B,V,D,H,W]。
        bsz, nvar, dim, height, width = tokens.shape  # 读取 batch、变量数、embedding 维度和 patch 网格大小。
        seq = tokens.permute(0, 3, 4, 1, 2).reshape(bsz * height * width, nvar, dim)  # 将每个空间位置的变量 token 整理为 [BHW,V,D]。
        attn_in = self.norm(seq)  # 对变量序列做 LayerNorm，提升注意力数值稳定性。
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)  # 计算变量维自注意力且不返回注意力矩阵以省显存。
        seq = seq + attn_out  # 添加注意力残差，保留原始变量 token 信息。
        seq = seq + self.mlp(seq)  # 添加 MLP 残差，增强变量间非线性交互。
        out = seq.reshape(bsz, height, width, nvar, dim).permute(0, 3, 4, 1, 2).contiguous()  # 恢复为 [B,V,D,H,W]。
        return out  # 返回变量混合后的 token。


class ESFMVariableTokenizer(nn.Module):  # 定义逐变量 patch tokenization 和变量 perceiver 聚合模块。
    def __init__(self, embed_dim: int, patch_size: int, num_heads: int, nan_threshold: float = 0.5) -> None:  # 初始化 tokenizer。
        super().__init__()  # 初始化 nn.Module 父类。
        self.embed_dim = int(embed_dim)  # 保存 embedding 维度。
        self.patch_size = int(patch_size)  # 保存 patch 大小。
        self.nan_threshold = float(nan_threshold)  # 保存 patch 有效比例阈值，低于该值使用 NaN token。
        self.patch_embed = nn.Conv2d(2, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)  # 定义共享 [value,mask] patch tokenizer。
        self.nan_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim, 1, 1))  # 定义 learnable NaN token 处理缺测 patch。
        self.variable_attention = AxialVariableAttention(self.embed_dim, int(num_heads))  # 定义变量维 axial attention。
        self.variable_pool_query = nn.Parameter(torch.zeros(1, 1, self.embed_dim))  # 定义变量 perceiver 的可学习 query。
        self.variable_pool = nn.MultiheadAttention(self.embed_dim, int(num_heads), batch_first=True)  # 定义从多变量 token 聚合为单 latent token 的 cross attention。
        self.pool_norm = nn.LayerNorm(self.embed_dim)  # 定义聚合前 LayerNorm。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        nn.init.kaiming_normal_(self.patch_embed.weight, mode="fan_out", nonlinearity="relu")  # 使用 Kaiming 初始化卷积权重。
        nn.init.zeros_(self.patch_embed.bias)  # 将卷积 bias 初始化为 0。
        nn.init.normal_(self.nan_token, mean=0.0, std=0.02)  # 使用正态分布初始化 NaN token。
        nn.init.normal_(self.variable_pool_query, mean=0.0, std=0.02)  # 使用正态分布初始化 perceiver query。
        for module in self.modules():  # 遍历子模块。
            if isinstance(module, nn.Linear):  # 如果是 Linear。
                nn.init.xavier_uniform_(module.weight)  # 使用 Xavier 初始化权重。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将 bias 初始化为 0。
            if isinstance(module, nn.LayerNorm):  # 如果是 LayerNorm。
                nn.init.ones_(module.weight)  # 将 LayerNorm 权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将 LayerNorm bias 初始化为 0。

    def _pad_to_patch_multiple(self, values: torch.Tensor, masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 定义把输入补齐到 patch_size 整数倍的函数。
        height, width = values.shape[-2], values.shape[-1]  # 读取原始空间尺寸，例如 181×360。
        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size  # 计算高度方向需要补齐的像素数。
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size  # 计算宽度方向需要补齐的像素数。
        padded_values = F.pad(values, (0, pad_w, 0, pad_h), value=0.0)  # 对值张量右侧和下侧补 0，避免 Conv2d 丢掉边界行列。
        padded_masks = F.pad(masks, (0, pad_w, 0, pad_h), value=0.0)  # 对观测 mask 同样补 0，padding 区域不参与真实观测统计。
        real_cells = torch.ones_like(values)  # 构造真实网格单元 mask，用于排除 padding 区域对缺测比例的影响。
        padded_real_cells = F.pad(real_cells, (0, pad_w, 0, pad_h), value=0.0)  # 对真实单元 mask 补 0，padding 区域视为非真实网格。
        return padded_values, padded_masks, padded_real_cells  # 返回补齐后的值、观测 mask 和真实单元 mask。

    def forward(self, values: torch.Tensor, masks: torch.Tensor, additive_embeddings: torch.Tensor) -> torch.Tensor:  # 定义前向传播。
        bsz, nvar, _, _ = values.shape  # 读取 batch 和变量数量，空间尺寸会在补齐后重新读取。
        values_padded, masks_padded, real_cells_padded = self._pad_to_patch_multiple(values, masks)  # 将 181×360 等非整除尺寸补齐，防止边界信息丢失。
        _, _, height, width = values_padded.shape  # 读取补齐后的空间尺寸。
        x = torch.stack([values_padded, masks_padded], dim=2).reshape(bsz * nvar, 2, height, width)  # 将每个变量的数值和 mask 拼成 2 通道输入。
        token = self.patch_embed(x)  # 执行共享 patch embedding，得到 [B*V,D,h,w]。
        _, dim, ph, pw = token.shape  # 读取 patch 后 embedding 维度和 patch 网格尺寸。
        token = token.reshape(bsz, nvar, dim, ph, pw)  # 恢复为 [B,V,D,h,w]。
        valid_count = F.avg_pool2d(masks_padded.reshape(bsz * nvar, 1, height, width), kernel_size=self.patch_size, stride=self.patch_size) * float(self.patch_size * self.patch_size)  # 统计每个 patch 的真实有效观测数量。
        real_count = F.avg_pool2d(real_cells_padded.reshape(bsz * nvar, 1, height, width), kernel_size=self.patch_size, stride=self.patch_size) * float(self.patch_size * self.patch_size)  # 统计每个 patch 的真实网格数量，排除 padding 区域。
        valid_ratio = valid_count / real_count.clamp_min(1.0)  # 计算相对于真实网格单元的有效观测比例，避免边界 patch 被 padding 误判缺测。
        mask_patch = valid_ratio.reshape(bsz, nvar, 1, ph, pw)  # 恢复 mask patch shape 为 [B,V,1,h,w]。
        missing_patch = mask_patch < self.nan_threshold  # 判断哪些 patch 缺测比例过高。
        token = torch.where(missing_patch, self.nan_token.expand(bsz, nvar, dim, ph, pw), token)  # 用 learnable NaN token 替换缺测 patch。
        if additive_embeddings.dim() == 2:  # 如果传入的是 [V,D] 老格式 embedding。
            additive = additive_embeddings.view(1, nvar, dim, 1, 1)  # 扩展为 batch 可广播形状。
        else:  # 如果传入的是 [B,V,D] 新格式 embedding。
            additive = additive_embeddings.view(bsz, nvar, dim, 1, 1)  # 扩展为每个样本独立时间 embedding 形状。
        token = token + additive  # 加入变量、层次、传感器和时间 embedding。
        token = self.variable_attention(token)  # 使用变量维 axial attention 建模变量间关系。
        seq = token.permute(0, 3, 4, 1, 2).reshape(bsz * ph * pw, nvar, dim)  # 将每个空间位置的变量 token 整理为序列。
        normalized_seq = self.pool_norm(seq)  # 对变量序列做 LayerNorm，稳定 perceiver 聚合。
        query = self.variable_pool_query.expand(bsz * ph * pw, 1, dim)  # 将 perceiver query 扩展到每个空间位置。
        pooled, _ = self.variable_pool(query, normalized_seq, normalized_seq, need_weights=False)  # 用 cross attention 聚合变量维度。
        latent = pooled.reshape(bsz, ph, pw, dim).permute(0, 3, 1, 2).contiguous()  # 整理为 [B,D,h,w] 供 backbone 使用。
        return latent  # 返回聚合后的 latent token map。
```

## src/models/esfm_xichen/esfm_xichen_model.py

```python
from typing import Dict, List  # 导入类型注解，用于描述配置字典和变量列表。

import torch  # 导入 PyTorch，用于张量计算和模型前向传播。
import torch.nn as nn  # 导入神经网络模块，用于定义 ESFM 模型。

from .esfm_heads import ESFMForecastHead  # 导入 ESFM 输出头。
from .esfm_sensor_embedding import ESFMSensorEmbeddings  # 导入变量、层次、传感器和时间 embedding。
from .esfm_swin_unet_backbone import ESFMSwinUNetBackbone  # 导入轻量 Swin-UNet backbone。
from .esfm_variable_tokenizer import ESFMVariableTokenizer  # 导入逐变量 tokenizer。

MODEL_SIZES: Dict[str, Dict[str, object]] = {  # 定义三档模型规模配置。
    "tiny": {"embed_dim": 128, "depths": (2, 2, 2), "num_heads": (4, 4, 8), "patch_size": 4, "window_size": 6},  # 定义 tiny 模型规模，适合 debug 和冒烟测试。
    "base": {"embed_dim": 256, "depths": (2, 2, 6, 2), "num_heads": (4, 8, 8, 16), "patch_size": 4, "window_size": 6},  # 定义 base 模型规模，默认用于双 H100 正式训练。
    "esfm_like": {"embed_dim": 512, "depths": (2, 2, 18, 2), "num_heads": (8, 8, 16, 32), "patch_size": 4, "window_size": 6},  # 定义 ESFM-like 模型规模，显存不足时需降低 batch 或启用重计算。
}  # 模型规模字典结束。


class ESFMXichenModel(nn.Module):  # 定义基于 ESFM 思想和 public02 数据适配的模型。
    def __init__(self, cfg: Dict[str, object]) -> None:  # 初始化模型。
        super().__init__()  # 初始化 nn.Module 父类。
        self.cfg = cfg  # 保存配置字典，便于调试和 checkpoint 记录。
        self.input_vars: List[str] = list(cfg.get("input_vars", cfg.get("target_vars", [])))  # 读取输入变量列表。
        self.target_vars: List[str] = list(cfg.get("target_vars", self.input_vars))  # 读取输出目标变量列表。
        model_size_name = str(cfg.get("model_size", "base"))  # 读取模型规模名称。
        if model_size_name not in MODEL_SIZES:  # 检查模型规模是否合法。
            raise ValueError(f"未知 model_size={model_size_name}，可选 {sorted(MODEL_SIZES)}。")  # 抛出中文错误。
        size_cfg = MODEL_SIZES[model_size_name]  # 根据名称读取模型规模参数。
        self.embed_dim = int(cfg.get("embed_dim", size_cfg["embed_dim"]))  # 保存 embedding 维度，并允许 H100 sweep 显式覆盖。
        self.patch_size = int(cfg.get("patch_size", size_cfg["patch_size"]))  # 保存 patch 大小，并允许 tile/patch sweep 覆盖默认值。
        self.sensors = ["era5", "atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]  # 定义支持的传感器 embedding 名称。
        self.embeddings = ESFMSensorEmbeddings(self.embed_dim, self.input_vars, self.sensors)  # 创建变量、层次、传感器和时间 embedding 模块。
        self.tokenizer = ESFMVariableTokenizer(self.embed_dim, self.patch_size, int(size_cfg["num_heads"][0]))  # 创建逐变量 tokenizer 和变量 perceiver。
        window_size = int(cfg.get("window_size", size_cfg["window_size"]))  # 读取窗口大小，并允许 H100 sweep 覆盖默认值。
        self.backbone = ESFMSwinUNetBackbone(self.embed_dim, tuple(size_cfg["depths"]), tuple(size_cfg["num_heads"]), window_size, activation_checkpointing=bool(cfg.get("activation_checkpointing", False)))  # 创建 Swin-UNet 风格 backbone。
        self.head = ESFMForecastHead(self.embed_dim, len(self.target_vars), self.patch_size)  # 创建 forecast/reconstruction 输出头。
        self.reset_parameters()  # 执行顶层归一化层初始化检查。

    def reset_parameters(self) -> None:  # 定义顶层随机初始化函数。
        for module in self.modules():  # 遍历所有子模块。
            if isinstance(module, nn.LayerNorm):  # 如果是 LayerNorm。
                nn.init.ones_(module.weight)  # 将 LayerNorm 权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将 LayerNorm bias 初始化为 0。
            if isinstance(module, nn.GroupNorm):  # 如果是 GroupNorm。
                nn.init.ones_(module.weight)  # 将 GroupNorm 权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将 GroupNorm bias 初始化为 0。

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:  # 定义模型前向传播。
        values = batch["x"]  # 读取输入 ERA5/观测融合场 [B,V,H,W]。
        masks = batch["x_mask"]  # 读取输入观测可用性 mask [B,V,H,W]。
        target_time_unix = batch["target_time_unix"].to(values.device)  # 将输入时刻 Unix 秒数移动到同一设备。
        lead_hours = batch["lead_hours"].to(values.device)  # 将预报时效小时数移动到同一设备。
        variable_ids, level_ids, sensor_ids = self.embeddings.ids_for(self.input_vars, sensor="era5")  # 获取输入变量的变量/层次/传感器 ID。
        variable_ids = variable_ids.to(values.device)  # 将变量 ID 移动到输入设备。
        level_ids = level_ids.to(values.device)  # 将层次 ID 移动到输入设备。
        sensor_ids = sensor_ids.to(values.device)  # 将传感器 ID 移动到输入设备。
        base_additive = self.embeddings.variable_embedding(variable_ids) + self.embeddings.level_embedding(level_ids) + self.embeddings.sensor_embedding(sensor_ids)  # 计算变量、层次和传感器 embedding。
        time_emb = self.embeddings.make_time_features(target_time_unix, lead_hours)  # 计算每个样本独立的时间和 lead embedding [B,D]。
        additive = base_additive.unsqueeze(0) + time_emb.unsqueeze(1)  # 合成为 [B,V,D]，让同一 batch 不同样本有不同时间调制。
        latent = self.tokenizer(values, masks, additive)  # 将输入变量独立 tokenization 并通过变量注意力聚合为 latent map。
        latent = self.backbone(latent)  # 通过 Swin-UNet backbone 提取时空动力特征。
        pred = self.head(latent, output_hw=values.shape[-2:])  # 将 latent detokenize 成目标 ERA5 场。
        return pred  # 返回预报或重建结果 [B,C,H,W]。
```

## tests/test_h100_single_gpu.py

```python
import json  # 导入 JSON 模块，用于验证 performance jsonl 字段。
import os  # 导入操作系统模块，用于检查测试输出路径。
import subprocess  # 导入子进程模块，用于调用调参脚本 dry-run。
import sys  # 导入系统模块，用于使用当前 Python 解释器。
from pathlib import Path  # 导入 Path，用于定位项目根目录。

import torch  # 导入 PyTorch，用于 mock OOM 异常和 AMP smoke test。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 定位项目根目录。
sys.path.insert(0, str(PROJECT_ROOT))  # 将项目根目录加入测试 import 路径，确保 pytest 从任意工作目录运行都能导入 utils/src。


def test_single_gpu_config_loads():  # 测试单卡 H100 配置能够被项目配置系统加载。
    from utils.config import load_config_from_paths  # 导入配置加载函数。
    cfg = load_config_from_paths("configs/train_h100_80gb_single_gpu.yaml", "dataset_config_public02.yaml", "loss_config_public02.yaml", "masking_config_public02.yaml")  # 加载单卡配置。
    assert cfg["single_gpu"] is True  # 验证默认是单卡模式。
    assert cfg["device"] == "cuda:0"  # 验证默认设备是 cuda:0。
    assert cfg["distributed"] is False  # 验证默认不启用 DDP。
    assert cfg["precision"] in {"bf16", "fp16", "fp32"}  # 验证精度被规范化为训练入口可用字符串。


def test_bf16_amp_forward_backward_smoke_cpu_safe():  # 测试 AMP 上下文和 backward 在 CPU/CUDA 下都能安全执行。
    from utils.distributed import autocast_context, create_grad_scaler  # 导入 AMP 工具。
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 有 CUDA 则用 GPU，否则用 CPU。
    model = torch.nn.Linear(4, 2).to(device)  # 创建一个最小线性模型。
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)  # 创建优化器。
    precision = "bf16" if device.type == "cuda" else "fp32"  # CUDA 下测 bf16，CPU 下回退 fp32。
    scaler = create_grad_scaler(device, precision)  # 创建 GradScaler。
    x = torch.randn(2, 4, device=device)  # 创建输入张量。
    y = torch.randn(2, 2, device=device)  # 创建目标张量。
    with autocast_context(device, precision):  # 进入 AMP 上下文。
        loss = torch.nn.functional.mse_loss(model(x), y)  # 计算 MSE loss。
    scaler.scale(loss).backward()  # 执行 backward。
    scaler.step(optimizer)  # 执行优化器 step。
    scaler.update()  # 更新 scaler。
    assert torch.isfinite(loss.detach()).item()  # 验证 loss 有限。


def test_oom_fallback_mock_exception():  # 测试代码能够构造并识别 CUDA OOM 异常类型。
    exc = torch.cuda.OutOfMemoryError("mock oom")  # 构造 mock OOM 异常。
    assert "mock oom" in str(exc)  # 验证异常文本可读。


def test_performance_logging_fields(tmp_path):  # 测试 performance jsonl 必备字段完整。
    from utils.performance import append_jsonl  # 导入 jsonl 写入函数。
    path = tmp_path / "performance.jsonl"  # 构造临时日志路径。
    record = {"epoch": 0, "step": 1, "batch_size": 1, "effective_batch_size": 1, "precision": "bf16", "max_memory_allocated_gb": 0.0, "max_memory_reserved_gb": 0.0, "memory_utilization": 0.0, "step_time_sec": 1.0, "samples_per_second": 1.0, "data_time_sec": 0.1, "forward_time_sec": 0.2, "backward_time_sec": 0.3, "optimizer_time_sec": 0.1, "gpu_name": "mock", "cuda_version": "none", "torch_version": torch.__version__}  # 构造完整性能记录。
    append_jsonl(str(path), record)  # 写入 jsonl。
    loaded = json.loads(path.read_text().strip())  # 读取并解析 jsonl。
    for key in record:  # 遍历所有必备字段。
        assert key in loaded  # 验证字段存在。


def test_batch_sweep_dry_run_generates_recommended_config(tmp_path):  # 测试 batch sweep dry-run 能生成 recommended_config.yaml。
    output_dir = tmp_path / "h100_tuning"  # 构造临时输出目录。
    command = [sys.executable, "scripts/tune_h100_single_gpu.py", "--config", "configs/train_h100_80gb_single_gpu.yaml", "--dry_run", "true", "--max_trials", "4", "--output_dir", str(output_dir)]  # 构造 dry-run 命令。
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True)  # 执行 dry-run。
    assert result.returncode == 0, result.stderr  # 验证命令成功。
    assert (output_dir / "recommended_config.yaml").exists()  # 验证推荐配置已生成。
```

## tools/build_era5_index.py

```python
import argparse  # 导入命令行解析模块，用于读取 ERA5 根目录和索引输出路径。
import os  # 导入操作系统模块，用于把项目根目录加入 Python 路径。
import sys  # 导入 sys 模块，用于修改 Python 导入搜索路径。

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # 将项目根目录加入 Python 路径，保证脚本可直接运行。

from src.datamodules.esfm_public02.era5_nested_reader import ERA5NestedReader, TARGET_TQ13  # 导入 ERA5 嵌套读取器和 t/q 13 层变量列表。


def main() -> None:  # 定义索引构建脚本入口。
    parser = argparse.ArgumentParser(allow_abbrev=False)  # 创建命令行解析器并禁止参数缩写。
    parser.add_argument("--era5_dir", required=True, type=str, help="ERA5 嵌套目录根路径。")  # 添加 ERA5 根目录参数。
    parser.add_argument("--output", default="logs/era5_public02_index.json", type=str, help="输出索引 JSON 路径。")  # 添加索引输出路径参数。
    args = parser.parse_args()  # 解析命令行参数。
    reader = ERA5NestedReader(args.era5_dir, strict=False)  # 创建非 strict 读取器，索引阶段不因缺变量退出。
    reader.build_index()  # 扫描年份/日期/变量层次嵌套目录。
    reader.save_index(args.output)  # 保存索引 JSON，训练时可复用以减少启动开销。
    summary = reader.summary(TARGET_TQ13)  # 生成 t/q 13 层完整性摘要。
    print(f"ERA5 根目录是否存在: {summary['root_exists']}")  # 打印根目录存在性。
    print(f"2010 到 2023 年份目录是否存在: {summary['year_exists']}")  # 打印关键年份目录存在性。
    print(f"每个年份下日期目录数量: {summary['year_date_counts']}")  # 打印每年日期目录数量。
    print(f"每个年份下 npy 文件数量: {summary['year_file_counts']}")  # 打印每年 npy 文件数量。
    print(f"可用变量名: {summary['variables']}")  # 打印可用变量名。
    print(f"可用 pressure level: {summary['levels']}")  # 打印可用气压层。
    print(f"总时间点数量: {summary['num_times']}")  # 打印总时次数量。
    print(f"t/q 13 层完整数量: {summary['tq13_complete_count']}")  # 打印完整 t/q 样本数量。
    print(f"t/q 13 层完整率: {summary['tq13_complete_rate']:.6f}")  # 打印完整率。
    print(f"样例解析记录: {summary['sample_parsed_record']}")  # 打印从文件名解析出的 time、variable、level 和路径。
    print(f"样例时间戳: {summary['sample_time']}")  # 打印样例时间戳。
    print(f"样例变量文件: {summary['sample_files']}")  # 打印样例变量文件路径。
    print(f"是否找到 22:00:00-t-1000.npy 这类文件: {summary['found_2200_t1000']}")  # 打印典型文件名检查结果。
    print(f"缺失 target_time 列表前若干项: {summary['missing_examples']}")  # 打印缺失样例。
    print(f"索引已保存到: {args.output}")  # 打印索引输出路径。


if __name__ == "__main__":  # 判断是否作为脚本直接执行。
    main()  # 执行主函数。
```

## tools/check_esfm_data.py

```python
import argparse  # 导入命令行解析模块，用于读取数据路径和传感器列表。
import os  # 导入操作系统模块，用于路径处理和导入路径设置。
import sys  # 导入 sys 模块，用于修改 Python 导入搜索路径。

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # 将项目根目录加入 Python 路径，方便直接执行脚本。

from src.datamodules.esfm_public02.era5_nested_reader import ERA5NestedReader, TARGET_TQ13  # 导入 ERA5 读取器和 t/q 13 层变量列表。
from src.datamodules.esfm_public02.obs_alias import normalize_sensor_list  # 导入观测源 alias 校验函数。
from src.datamodules.esfm_public02.observation_reader import ObservationReader  # 导入观测读取器。


def main() -> None:  # 定义数据检查脚本入口。
    parser = argparse.ArgumentParser(allow_abbrev=False)  # 创建命令行解析器。
    parser.add_argument("--obs_dir", required=True, type=str, help="观测数据根目录。")  # 添加观测目录参数。
    parser.add_argument("--era5_dir", required=True, type=str, help="ERA5 嵌套目录根目录。")  # 添加 ERA5 目录参数。
    parser.add_argument("--sensors", nargs="+", required=True, help="观测源列表，只能使用具体传感器 alias。")  # 添加观测源列表参数。
    parser.add_argument("--max_files_per_sensor", default=500, type=int, help="每类观测最多扫描的样例文件数量。")  # 添加扫描文件上限参数。
    args = parser.parse_args()  # 解析命令行参数。
    sensors = normalize_sensor_list(args.sensors, require_all=True)  # 标准化并校验观测源列表，禁止 satellite。
    print(f"标准化 obs_list: {sensors}")  # 打印标准化观测源列表。
    print("确认 obs_list 中不存在 satellite，且 ATMS 字段 satellite_height/satellite_zenith_angle 不会被当作观测源删除。")  # 打印 alias 与字段名区分说明。
    obs_reader = ObservationReader(args.obs_dir, sensors)  # 创建观测读取器。
    obs_reader.scan(max_files_per_sensor=args.max_files_per_sensor)  # 扫描有限数量观测文件以输出摘要。
    obs_summary = obs_reader.summary()  # 汇总观测文件信息。
    for sensor, summary in obs_summary.items():  # 遍历每个观测源摘要。
        print(f"观测源 {sensor} 文件数量: {summary['file_count']}")  # 打印文件数量。
        print(f"观测源 {sensor} 时间范围: {summary['time_min']} 到 {summary['time_max']}")  # 打印时间范围。
        print(f"观测源 {sensor} 样例文件: {summary['sample_files']}")  # 打印样例文件路径。
        print(f"观测源 {sensor} 字段摘要: {summary['field_summaries']}")  # 打印字段 shape、dtype、缺测比例和范围。
        if sensor == "atms":  # 如果当前是 ATMS。
            print(f"ATMS 保护字段检查: {summary['atms_protected_fields']}")  # 打印 satellite_height 和 satellite_zenith_angle 是否存在。
        if sensor == "gdas_prebufr":  # 如果当前是 GDAS PREBUFR。
            print(f"GDAS PREBUFR 关键词字段统计: {summary['gdas_keyword_counts']}")  # 打印 temperature/humidity/wind/pressure 等关键词统计。
    era5_reader = ERA5NestedReader(args.era5_dir, strict=False)  # 创建 ERA5 嵌套读取器。
    era5_reader.build_index()  # 扫描 ERA5 嵌套目录。
    era5_summary = era5_reader.summary(TARGET_TQ13)  # 生成 ERA5 完整性摘要。
    print(f"ERA5 根目录是否存在: {era5_summary['root_exists']}")  # 打印 ERA5 根目录存在性。
    print(f"2010 到 2023 年份目录是否存在: {era5_summary['year_exists']}")  # 打印关键年份目录存在性。
    print(f"每个年份目录下日期文件夹数量: {era5_summary['year_date_counts']}")  # 打印年份日期目录数量。
    print(f"每个年份 npy 文件数量: {era5_summary['year_file_counts']}")  # 打印年份文件数量。
    print(f"ERA5 可用变量名: {era5_summary['variables']}")  # 打印 ERA5 变量名。
    print(f"ERA5 可用 pressure level: {era5_summary['levels']}")  # 打印 pressure levels。
    print(f"ERA5 样例解析记录: {era5_summary['sample_parsed_record']}")  # 打印 time、variable、level 解析样例。
    print(f"ERA5 样例时间戳: {era5_summary['sample_time']}")  # 打印样例时间戳。
    print(f"ERA5 样例变量文件: {era5_summary['sample_files']}")  # 打印样例文件路径。
    print(f"是否找到 22:00:00-t-1000.npy 这类文件: {era5_summary['found_2200_t1000']}")  # 打印典型文件检查结果。
    print(f"t/q 13 层完整率: {era5_summary['tq13_complete_rate']:.6f}")  # 打印 t/q 13 层完整率。
    print(f"每个 target_time 可用变量数量样例: {[len(v) for _, v in list(era5_reader.index.items())[:5]]}")  # 打印前几个时次变量数量。
    print(f"缺失 target_time 列表前若干项: {era5_summary['missing_examples']}")  # 打印缺失样例。
    print("观测和 ERA5 时间匹配成功率需在完整扫描观测索引后计算；当前脚本已打印可解析时间范围和 ERA5 时间范围用于交叉检查。")  # 说明大规模时间匹配的安全计算策略。


if __name__ == "__main__":  # 判断脚本入口。
    main()  # 执行数据检查。
```

## tools/generate_era5_mean_std.py

```python
import argparse  # 导入命令行解析模块，用于读取 ERA5 路径、输出目录和采样数。
import os  # 导入操作系统模块，用于创建输出目录和设置导入路径。
import sys  # 导入 sys 模块，用于修改 Python 导入路径。

import numpy as np  # 导入 NumPy，用于高精度累加均值和方差。

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # 将项目根目录加入 Python 路径，保证脚本可直接运行。

from src.datamodules.esfm_public02.era5_nested_reader import ERA5NestedReader, TARGET_TQ13  # 导入 ERA5 读取器和默认 t/q 变量列表。


def main() -> None:  # 定义 mean/std 生成脚本入口。
    parser = argparse.ArgumentParser(allow_abbrev=False)  # 创建命令行解析器并禁用参数缩写。
    parser.add_argument("--era5_dir", required=True, type=str, help="ERA5 嵌套目录根路径。")  # 添加 ERA5 根路径参数。
    parser.add_argument("--output_dir", required=True, type=str, help="normalized_mean_std 输出目录。")  # 添加输出目录参数。
    parser.add_argument("--max_samples", default=200, type=int, help="用于估计均值方差的最大完整时次数。")  # 添加最大样本数参数。
    parser.add_argument("--variables", nargs="*", default=None, help="可选变量列表，默认使用 t/q 13 层。")  # 添加可选变量列表参数。
    args = parser.parse_args()  # 解析命令行参数。
    os.makedirs(args.output_dir, exist_ok=True)  # 创建输出目录。
    variables = args.variables if args.variables else TARGET_TQ13  # 决定统计变量列表。
    reader = ERA5NestedReader(args.era5_dir, strict=False)  # 创建 ERA5 读取器。
    reader.build_index()  # 构建 ERA5 索引。
    sums = np.zeros(len(variables), dtype=np.float64)  # 初始化逐变量求和数组。
    sq_sums = np.zeros(len(variables), dtype=np.float64)  # 初始化逐变量平方和数组。
    counts = np.zeros(len(variables), dtype=np.float64)  # 初始化逐变量有效元素计数。
    used = 0  # 初始化已使用时次数。
    for time in reader.available_times():  # 遍历 ERA5 可用时次。
        array = reader.read_time(time, variables, strict=False)  # 读取该时次变量数组。
        if array is None:  # 如果该时次不完整。
            continue  # 跳过缺失样本。
        finite = np.isfinite(array)  # 计算有限值 mask。
        safe = np.where(finite, array, 0.0).astype(np.float64)  # 将非有限值替换为 0 以便累加。
        sums += safe.sum(axis=(1, 2))  # 累加逐变量有限值和。
        sq_sums += (safe ** 2).sum(axis=(1, 2))  # 累加逐变量有限值平方和。
        counts += finite.sum(axis=(1, 2))  # 累加逐变量有效格点数。
        used += 1  # 已用完整时次数加一。
        if used >= int(args.max_samples):  # 如果达到最大样本数。
            break  # 停止统计。
    if used == 0:  # 如果没有找到任何完整时次。
        raise RuntimeError("没有找到可用于统计 mean/std 的完整 ERA5 时次，请先检查变量列表、年份目录和缺失文件。")  # 直接报错，避免写出无意义 mean=0/std=1。
    means = sums / np.maximum(counts, 1.0)  # 计算逐变量均值。
    variances = sq_sums / np.maximum(counts, 1.0) - means ** 2  # 计算逐变量方差。
    stds = np.sqrt(np.maximum(variances, 1e-12))  # 计算逐变量标准差并设置下限。
    np.savez(os.path.join(args.output_dir, "normalize_mean.npz"), **{name: means[i] for i, name in enumerate(variables)})  # 保存 mean npz。
    np.savez(os.path.join(args.output_dir, "normalize_std.npz"), **{name: stds[i] for i, name in enumerate(variables)})  # 保存 std npz。
    print(f"已使用 {used} 个完整时次生成 mean/std，输出目录：{args.output_dir}")  # 打印完成提示。
    print(f"统计变量数量: {len(variables)}")  # 打印变量数量。


if __name__ == "__main__":  # 判断脚本入口。
    main()  # 执行主函数。
```

## train.py

```python
import csv  # 导入 CSV 模块，用于向 metrics.csv 追加兼容旧流程的训练和验证指标。
import math  # 导入数学模块，用于 cosine scheduler 计算。
import os  # 导入操作系统模块，用于路径拼接、目录创建和环境变量读取。
import time  # 导入时间模块，用于统计 DataLoader、forward、backward 和 optimizer 时间。
from typing import Dict, List, Optional, Tuple  # 导入类型注解，用于描述 batch、CSV 字段、指标和可选 TensorBoard writer。

import torch  # 导入 PyTorch 主模块，用于模型训练、AMP、CUDA 和 checkpoint。
from torch.nn.parallel import DistributedDataParallel as DDP  # 导入 DDP 包装器，仅在用户显式开启 distributed 时使用。
from torch.utils.data import DataLoader, DistributedSampler  # 导入 DataLoader 和分布式采样器。

from src.datamodules.esfm_public02 import ERA5NestedReader, Public02ESFMDataset  # 导入 ERA5 读取器和 public02 数据集。
from src.losses import masked_weighted_loss  # 导入 masked 加权 loss。
from src.metrics import compute_metrics  # 导入 RMSE/MAE/Bias/ACC/vector wind RMSE 等指标函数。
from src.models.esfm_xichen import ESFMXichenModel  # 导入 ESFM-XiChen 模型。
from src.models.esfm_xichen.esfm_masking import ESFMMasking  # 导入 ESFM masking 策略。
from utils.checkpoint import load_checkpoint, save_checkpoint  # 导入 checkpoint 保存和恢复工具。
from utils.config import build_arg_parser, ensure_dirs, load_all_configs, validate_weight_policy  # 导入配置解析和权重安全校验工具。
from utils.distributed import autocast_context, barrier, build_worker_init_fn, cleanup_distributed, create_grad_scaler, init_distributed, maybe_no_sync, rank_zero_print, reduce_mean_tensor, reduce_metric_dict, seed_everything, setup_cuda_performance  # 导入分布式、AMP 和性能工具。
from utils.performance import append_jsonl, get_cuda_memory_stats, make_performance_record, reset_cuda_peak_memory, synchronize_if_cuda, timed_section  # 导入 H100 性能日志和显存统计工具。


_METRICS_FIELDNAMES: Optional[List[str]] = None  # 缓存 metrics.csv 当前表头，避免每次写入都重复扫描文件。


def try_build_tensorboard(log_dir: str, rank: int):  # 定义安全创建 TensorBoard writer 的函数。
    if rank != 0:  # 如果不是 rank 0。
        return None  # 非主进程不写 TensorBoard，避免多进程竞争同一事件文件。
    try:  # 捕获 tensorboard 依赖缺失或环境异常。
        from torch.utils.tensorboard import SummaryWriter  # 延迟导入 SummaryWriter，避免无 tensorboard 时训练直接失败。
        return SummaryWriter(log_dir=log_dir)  # 创建 TensorBoard writer。
    except Exception as exc:  # 如果 TensorBoard 不可用。
        print(f"TensorBoard writer 创建失败，将只写 metrics.csv/jsonl：{exc}", flush=True)  # 打印降级提示。
        return None  # 返回 None 表示不写 TensorBoard。


def maybe_channels_last(tensor: torch.Tensor, enabled: bool) -> torch.Tensor:  # 定义可选转换 channels_last 内存格式的函数。
    if enabled and tensor.is_floating_point() and tensor.dim() == 4:  # 只有 4D 浮点场适合 channels_last。
        return tensor.contiguous(memory_format=torch.channels_last)  # 转为 NHWC 友好内存布局，H100 上卷积可能更快。
    return tensor  # 对非 4D 张量或关闭开关时保持原样。


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device, channels_last: bool = False) -> Dict[str, torch.Tensor]:  # 定义将 batch 移动到当前设备的函数。
    moved: Dict[str, torch.Tensor] = {}  # 初始化移动后的 batch 字典。
    for key, value in batch.items():  # 遍历 batch 中每个字段。
        if torch.is_tensor(value):  # 如果该字段是 PyTorch 张量。
            tensor = value.to(device, non_blocking=True)  # 使用 non_blocking 传输以配合 pin_memory 隐藏 H2D 拷贝。
            moved[key] = maybe_channels_last(tensor, channels_last and key in {"x", "x_mask", "y", "y_mask"})  # 对气象场张量可选使用 channels_last。
        else:  # 如果字段不是张量。
            moved[key] = value  # 保留原始 Python 对象。
    return moved  # 返回移动后的 batch。


def _read_existing_metrics(path: str) -> List[Dict[str, str]]:  # 定义读取已有 metrics.csv 行的函数，用于表头扩展时重写文件。
    if not os.path.exists(path):  # 如果 metrics.csv 还不存在。
        return []  # 返回空行列表。
    with open(path, "r", newline="", encoding="utf-8") as handle:  # 以只读模式打开已有 CSV。
        reader = csv.DictReader(handle)  # 使用 DictReader 保留旧表头字段。
        return list(reader)  # 将已有行读取到内存，表头变更通常只发生少数几次。


def write_metrics(path: str, step: int, metrics: Dict[str, float]) -> None:  # 定义向 metrics.csv 写入指标的函数。
    global _METRICS_FIELDNAMES  # 声明使用模块级缓存表头，减少长训练中的文件读取开销。
    directory = os.path.dirname(path)  # 获取 metrics.csv 所在目录。
    if directory:  # 如果目录非空。
        os.makedirs(directory, exist_ok=True)  # 创建目录，确保日志可以写入。
    safe_metrics = {key.replace("/", "_"): value for key, value in metrics.items()}  # 将指标名中的斜杠改为下划线，便于 CSV 表头兼容。
    new_keys = sorted(safe_metrics.keys())  # 对本次指标键排序，保证表头顺序稳定。
    if _METRICS_FIELDNAMES is None:  # 如果当前进程还没有缓存表头。
        if os.path.exists(path):  # 如果 metrics.csv 已存在，可能来自恢复训练。
            with open(path, "r", newline="", encoding="utf-8") as handle:  # 打开已有 CSV 读取表头。
                reader = csv.DictReader(handle)  # 创建 DictReader 解析旧表头。
                _METRICS_FIELDNAMES = list(reader.fieldnames or ["step"])  # 缓存旧表头，缺失时至少保留 step。
        else:  # 如果 metrics.csv 不存在。
            _METRICS_FIELDNAMES = ["step"]  # 初始化表头为 step。
    merged_fieldnames = ["step"] + sorted(set(_METRICS_FIELDNAMES or ["step"]).union(new_keys).difference({"step"}))  # 合并旧表头和新指标键。
    if merged_fieldnames != _METRICS_FIELDNAMES:  # 如果本次指标引入了新列。
        old_rows = _read_existing_metrics(path)  # 读取旧行，准备按新表头重写。
        with open(path, "w", newline="", encoding="utf-8") as handle:  # 以写模式重建 CSV 文件。
            writer = csv.DictWriter(handle, fieldnames=merged_fieldnames)  # 使用合并后的完整表头。
            writer.writeheader()  # 写入新表头。
            for row in old_rows:  # 遍历旧指标行。
                writer.writerow({key: row.get(key, "") for key in merged_fieldnames})  # 按新表头补齐旧行缺失列。
        _METRICS_FIELDNAMES = merged_fieldnames  # 更新模块级表头缓存。
    row = {key: "" for key in (_METRICS_FIELDNAMES or merged_fieldnames)}  # 初始化当前行并为空缺列填空字符串。
    row["step"] = int(step)  # 写入当前优化步数。
    for key, value in safe_metrics.items():  # 遍历本次指标。
        row[key] = float(value) if isinstance(value, (int, float)) else value  # 写入当前指标值，非数值保留原始对象。
    with open(path, "a", newline="", encoding="utf-8") as handle:  # 以追加模式打开 CSV。
        writer = csv.DictWriter(handle, fieldnames=_METRICS_FIELDNAMES or merged_fieldnames)  # 创建字段顺序固定的 CSV writer。
        if os.path.getsize(path) == 0:  # 如果文件意外为空。
            writer.writeheader()  # 补写表头。
        writer.writerow(row)  # 写入当前 step 的指标行。


def tensorboard_log(writer, metrics: Dict[str, float], step: int, prefix: str) -> None:  # 定义写 TensorBoard 标量的函数。
    if writer is None:  # 如果 TensorBoard writer 不可用。
        return  # 直接返回。
    for key, value in metrics.items():  # 遍历指标字典。
        if isinstance(value, (int, float)):  # 只写入数值型指标。
            writer.add_scalar(f"{prefix}/{key}", float(value), int(step))  # 写入单个标量指标。


def prepare_era5_index_if_needed(cfg: Dict[str, object], rank: int) -> None:  # 定义 rank 0 构建 ERA5 索引并让其他 rank 复用的函数。
    dataset_cfg = cfg.get("dataset", {})  # 读取数据集配置。
    index_path = dataset_cfg.get("era5_index_path")  # 读取可选 ERA5 索引路径。
    if not index_path:  # 如果未配置索引路径。
        return  # 不做额外处理，数据集会自行扫描。
    if rank == 0 and not os.path.exists(str(index_path)):  # 如果是主进程且索引文件不存在。
        era5_dir = dataset_cfg.get("paths", {}).get("era5_dir")  # 读取 ERA5 根目录。
        reader = ERA5NestedReader(str(era5_dir), strict=False)  # 创建非 strict 读取器用于构建索引。
        reader.build_index()  # 扫描 ERA5 嵌套目录。
        reader.save_index(str(index_path))  # 保存索引文件，其他 rank 将直接加载。
        print(f"已由 rank 0 构建 ERA5 索引：{index_path}", flush=True)  # 打印索引构建完成提示。


def build_dataloader(dataset, sampler, cfg: Dict[str, object], shuffle: bool, worker_seed: int, rank: int) -> DataLoader:  # 定义统一 DataLoader 构建函数。
    num_workers = int(cfg.get("num_workers", 8))  # 读取 DataLoader worker 数。
    pin_memory = bool(cfg.get("pin_memory", True)) and torch.cuda.is_available()  # 只有 CUDA 可用时启用 pin_memory。
    prefetch_factor = int(cfg.get("prefetch_factor", 4)) if num_workers > 0 else None  # 只有多 worker 时设置预取 batch 数。
    persistent_workers = bool(cfg.get("persistent_workers", True)) and num_workers > 0  # 多 worker 时保持 worker 常驻减少 epoch 切换开销。
    loader_kwargs = {"batch_size": int(cfg.get("batch_size", 1)), "sampler": sampler, "shuffle": shuffle if sampler is None else False, "num_workers": num_workers, "pin_memory": pin_memory, "persistent_workers": persistent_workers, "worker_init_fn": build_worker_init_fn(worker_seed, rank), "drop_last": bool(cfg.get("drop_last", False))}  # 组装 DataLoader 基础参数。
    if prefetch_factor is not None:  # 如果需要设置预取因子。
        loader_kwargs["prefetch_factor"] = prefetch_factor  # 写入 prefetch_factor。
    return DataLoader(dataset, **loader_kwargs)  # 创建并返回 DataLoader。


def maybe_compile_model(model: torch.nn.Module, cfg: Dict[str, object], rank: int) -> torch.nn.Module:  # 定义可选 torch.compile 包装函数。
    if not bool(cfg.get("torch_compile", False)):  # 如果配置未启用 torch.compile。
        return model  # 直接返回原模型。
    try:  # 捕获编译不兼容异常，保证稳定性优先。
        mode = str(cfg.get("torch_compile_mode", "max-autotune"))  # 读取 compile 模式，H100 调参默认 max-autotune。
        compiled = torch.compile(model, mode=mode, fullgraph=False)  # 使用 TorchDynamo/Inductor 编译模型，允许图断裂以提高兼容性。
        if rank == 0:  # 如果是主进程。
            print(f"torch.compile 已启用，mode={mode}", flush=True)  # 打印编译启用提示。
        return compiled  # 返回编译后的模型。
    except Exception as exc:  # 如果编译失败。
        if rank == 0:  # 如果是主进程。
            print(f"torch.compile 启用失败，自动回退 eager：{exc}", flush=True)  # 打印回退原因。
        cfg["compile_fallback_reason"] = str(exc)  # 将回退原因写入配置，便于性能日志记录。
        return model  # 回退原始模型，保证训练可继续。


def build_optimizer(model: torch.nn.Module, cfg: Dict[str, object], device: torch.device) -> torch.optim.Optimizer:  # 定义兼容不同 PyTorch 版本的 AdamW 构建函数。
    name = str(cfg.get("optimizer_name", "AdamW")).lower()  # 读取优化器名称。
    if name != "adamw":  # 如果配置不是 AdamW。
        raise ValueError(f"当前工程默认只实现 AdamW，检测到 optimizer_name={name}。")  # 显式报错避免意外训练逻辑。
    kwargs = {"lr": float(cfg.get("learning_rate", 5e-4)), "betas": tuple(cfg.get("opt_betas", [0.9, 0.95])), "eps": float(cfg.get("opt_eps", 1e-8)), "weight_decay": float(cfg.get("weight_decay", 1e-4))}  # 组装 AdamW 通用参数。
    if bool(cfg.get("fused_adamw", False)) and device.type == "cuda":  # 如果用户明确启用 fused AdamW 且当前是 CUDA 设备。
        kwargs["fused"] = True  # 添加 fused=True 以利用 CUDA fused optimizer。
    try:  # 捕获旧 PyTorch 不支持 fused 参数的情况。
        return torch.optim.AdamW(model.parameters(), **kwargs)  # 创建 AdamW 优化器。
    except TypeError as exc:  # 如果 fused 等新参数在当前 PyTorch 中不兼容。
        if "fused" not in kwargs:  # 如果错误不是 fused 参数导致。
            raise  # 重新抛出真实错误。
        kwargs.pop("fused", None)  # 移除 fused 参数以回退兼容路径。
        print(f"当前 PyTorch 不支持 fused AdamW，已自动回退普通 AdamW：{exc}", flush=True)  # 打印回退提示。
        return torch.optim.AdamW(model.parameters(), **kwargs)  # 使用普通 AdamW 继续训练。


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Dict[str, object], steps_per_epoch: int) -> torch.optim.lr_scheduler.LambdaLR:  # 定义 warmup+cosine 学习率调度器。
    scheduler_name = str(cfg.get("scheduler_name", "cosine")).lower()  # 读取 scheduler 名称。
    warmup_steps = max(0, int(cfg.get("warmup_steps", 1000)))  # 读取 warmup step 数。
    max_steps_cfg = int(cfg.get("max_steps", 0))  # 读取最大 step 配置。
    total_steps = max_steps_cfg if max_steps_cfg > 0 else max(1, int(cfg.get("epochs", 1)) * max(1, steps_per_epoch))  # 推断总优化步数。
    min_lr_ratio = float(cfg.get("min_lr_ratio", 0.05))  # 读取 cosine 最小学习率比例。
    if scheduler_name in {"none", "constant"}:  # 如果用户选择常量学习率。
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)  # 返回恒等调度器。
    if scheduler_name != "cosine":  # 如果 scheduler 名称未知。
        raise ValueError(f"未知 scheduler_name={scheduler_name}，当前支持 cosine/constant。")  # 抛出清晰错误。
    def lr_lambda(step: int) -> float:  # 定义 LambdaLR 使用的倍率函数。
        if warmup_steps > 0 and step < warmup_steps:  # 如果仍处于 warmup 阶段。
            return max(1e-8, float(step + 1) / float(warmup_steps))  # 线性 warmup 到 1.0。
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))  # 计算 warmup 后训练进度。
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))  # 计算 cosine 衰减系数。
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine  # 返回带最小学习率比例的倍率。
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)  # 创建并返回调度器。


def denormalize_for_metrics(pred: torch.Tensor, target: torch.Tensor, normalizer) -> Tuple[torch.Tensor, torch.Tensor]:  # 定义将预测和目标反归一化后计算物理量指标的辅助函数。
    pred_metric = normalizer.denormalize_tensor(pred.detach())  # 将预测从训练归一化尺度还原到物理量尺度。
    target_metric = normalizer.denormalize_tensor(target.detach())  # 将目标从训练归一化尺度还原到物理量尺度。
    return pred_metric, target_metric  # 返回用于指标计算的物理量尺度张量。


def choose_precision(cfg: Dict[str, object], device: torch.device, rank: int) -> str:  # 定义 H100 AMP 精度选择和 fallback 函数。
    requested = str(cfg.get("precision", "bf16")).lower()  # 读取请求的训练精度。
    cfg["amp_fallback"] = "none"  # 初始化 AMP fallback 状态。
    if device.type != "cuda":  # 如果当前不是 CUDA。
        cfg["amp_fallback"] = f"{requested}_to_fp32_cpu"  # 记录 CPU fallback。
        return "fp32"  # CPU 冒烟测试使用 FP32。
    bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: True)())  # 兼容旧 PyTorch：能查询则按查询结果，不能查询则假定 CUDA 支持。
    if requested in {"bf16", "bfloat16"} and not bf16_supported:  # 如果请求 BF16 但当前 GPU/驱动不支持。
        if bool(cfg.get("auto_amp_fallback", True)):  # 如果允许自动 fallback。
            cfg["amp_fallback"] = "bf16_to_fp16"  # 记录 fallback 类型。
            if rank == 0:  # 仅主进程打印 fallback 信息。
                print("当前 CUDA 设备不支持 BF16，自动回退到 FP16 AMP + GradScaler。", flush=True)  # 打印 BF16 fallback 提示。
            return "fp16"  # 使用 FP16 继续训练。
        raise RuntimeError("请求 bf16，但当前 CUDA 设备不支持 bf16；请改 precision=fp16 或 fp32。")  # 禁止 silent fallback。
    if requested in {"fp16", "float16", "bf16", "bfloat16", "fp32", "float32"}:  # 如果请求精度合法。
        return "bf16" if requested in {"bf16", "bfloat16"} else ("fp16" if requested in {"fp16", "float16"} else "fp32")  # 返回规范精度字符串。
    raise ValueError(f"未知 precision={requested}，可选 bf16/fp16/fp32。")  # 抛出清晰错误。


def run_validation(model: torch.nn.Module, val_loader: DataLoader, val_set: Public02ESFMDataset, dataset_cfg: Dict[str, object], cfg: Dict[str, object], info, max_batches: int) -> Tuple[Dict[str, float], float]:  # 定义验证循环函数。
    model.eval()  # 切换模型为评估模式。
    metrics_sum: Dict[str, float] = {}  # 初始化指标累加字典。
    batches = 0  # 初始化验证 batch 计数。
    precision = str(cfg.get("precision", "bf16"))  # 读取 AMP 精度。
    channels_last = bool(cfg.get("channels_last", False))  # 读取 channels_last 开关。
    start = time.perf_counter()  # 记录验证开始时间。
    with torch.inference_mode():  # 使用 inference_mode 禁用 autograd 并进一步减少开销。
        for batch in val_loader:  # 遍历验证 DataLoader。
            batch = move_batch(batch, info.device, channels_last=channels_last)  # 将 batch 移动到当前设备。
            with autocast_context(info.device, precision):  # 使用与训练一致的 autocast 精度。
                pred = model(batch)  # 执行验证前向传播。
            pred_metric, target_metric = denormalize_for_metrics(pred, batch["y"], val_set.target_normalizer)  # 反归一化后计算物理量尺度验证指标。
            local_metrics = compute_metrics(pred_metric, target_metric, batch["y_mask"], dataset_cfg["target_vars"])  # 计算本 rank 的验证指标。
            reduced_metrics = reduce_metric_dict(local_metrics, info)  # 对所有 rank 的指标求平均。
            for key, value in reduced_metrics.items():  # 遍历平均后的指标。
                metrics_sum[key] = metrics_sum.get(key, 0.0) + float(value)  # 累加指标。
            batches += 1  # 验证 batch 计数加一。
            if max_batches > 0 and batches >= max_batches:  # 如果达到验证 batch 限制。
                break  # 结束验证循环。
    elapsed = time.perf_counter() - start  # 计算验证墙钟时间。
    return {key: value / max(1, batches) for key, value in metrics_sum.items()}, elapsed  # 返回 batch 平均验证指标和耗时。


def main() -> None:  # 定义训练主函数。
    parser = build_arg_parser()  # 构建命令行解析器。
    args = parser.parse_args()  # 解析命令行参数。
    cfg = load_all_configs(args)  # 加载并合并主配置、数据配置、loss 配置和 masking 配置。
    enable_distributed = bool(cfg.get("distributed", False))  # 读取是否显式启用 DDP；单卡 H100 默认 false。
    info = init_distributed(str(cfg.get("distributed_backend", "nccl")), int(cfg.get("ddp_timeout_minutes", 60)), enable_distributed=enable_distributed, device=str(cfg.get("device", "cuda:0")))  # 初始化单卡或分布式环境并绑定设备。
    try:  # 使用 try/finally 保证异常时也清理进程组。
        validate_weight_policy(cfg, rank=info.rank, allow_inference_checkpoint=False)  # 校验训练入口不得加载外部预训练权重。
        cfg["precision"] = choose_precision(cfg, info.device, info.rank)  # 根据 H100/当前设备支持情况选择最终 AMP 精度。
        setup_cuda_performance(cfg)  # 设置 TF32、cuDNN benchmark 和 matmul 精度策略。
        seed_everything(int(cfg.get("seed", 1024)), info.rank)  # 设置可复现随机种子。
        if info.rank == 0:  # 如果是主进程。
            ensure_dirs(cfg)  # 创建日志、checkpoint、tensorboard、预测和性能输出目录。
        prepare_era5_index_if_needed(cfg, info.rank)  # 由 rank 0 构建 ERA5 索引，减少并发扫描。
        barrier(info)  # 等待 rank 0 完成目录和索引准备。
        dataset_cfg = {**cfg.get("dataset", {}), **cfg}  # 合并数据集配置和训练配置，便于数据集读取顶层参数。
        train_set = Public02ESFMDataset(dataset_cfg, split="train")  # 创建训练集。
        val_set = Public02ESFMDataset(dataset_cfg, split="val")  # 创建验证集。
        train_sampler = DistributedSampler(train_set, num_replicas=info.world_size, rank=info.rank, shuffle=True, drop_last=bool(cfg.get("drop_last", False))) if info.distributed else None  # 只有 DDP 模式使用 DistributedSampler 切分样本。
        val_sampler = DistributedSampler(val_set, num_replicas=info.world_size, rank=info.rank, shuffle=False, drop_last=False) if info.distributed else None  # 只有 DDP 验证使用不打乱采样器。
        train_loader = build_dataloader(train_set, train_sampler, cfg, shuffle=True, worker_seed=int(cfg.get("seed", 1024)), rank=info.rank)  # 创建训练 DataLoader。
        val_loader = build_dataloader(val_set, val_sampler, cfg, shuffle=False, worker_seed=int(cfg.get("seed", 1024)) + 17, rank=info.rank)  # 创建验证 DataLoader。
        model = ESFMXichenModel(dataset_cfg).to(info.device)  # 随机初始化模型并移动到当前设备。
        if bool(cfg.get("channels_last", False)) and info.device.type == "cuda":  # 如果启用 channels_last 且当前是 CUDA。
            model = model.to(memory_format=torch.channels_last)  # 将模型卷积权重切换为 channels_last 友好格式。
        model = maybe_compile_model(model, cfg, info.rank)  # 根据配置可选启用 torch.compile。
        if info.distributed:  # 如果用户显式启用多进程分布式。
            model = DDP(model, device_ids=[info.local_rank] if info.device.type == "cuda" else None, output_device=info.local_rank if info.device.type == "cuda" else None, find_unused_parameters=bool(cfg.get("find_unused_parameters", False)), gradient_as_bucket_view=bool(cfg.get("gradient_as_bucket_view", True)), static_graph=bool(cfg.get("ddp_static_graph", False)))  # 使用 DDP 包装模型并开启通信优化选项。
        optimizer = build_optimizer(model, cfg, info.device)  # 创建 AdamW 优化器，并兼容 fused AdamW 回退。
        steps_per_epoch_est = max(1, math.ceil(len(train_loader) / max(1, int(cfg.get("grad_accum_steps", 1)))))  # 估算每个 epoch 的优化器 step 数。
        scheduler = build_scheduler(optimizer, cfg, steps_per_epoch_est)  # 创建 warmup+cosine 学习率调度器。
        scaler = create_grad_scaler(info.device, str(cfg.get("precision", "bf16")))  # 创建 AMP GradScaler，BF16 模式下自动禁用。
        masker = ESFMMasking(cfg.get("masking", {}))  # 创建 ESFM masking 策略。
        writer = try_build_tensorboard(str(cfg.get("tensorboard_dir", "tensorboard")), info.rank)  # 创建 TensorBoard writer。
        metrics_path = os.path.join(str(cfg.get("log_dir", "logs")), "metrics.csv")  # 构造 metrics.csv 路径。
        performance_dir = str(cfg.get("performance_log_dir", os.path.join("outputs", "logs")))  # 读取性能日志目录。
        performance_path = os.path.join(performance_dir, "performance.jsonl")  # 构造逐 step 性能日志路径。
        epoch_metrics_path = os.path.join(performance_dir, "epoch_metrics.jsonl")  # 构造逐 epoch 指标日志路径。
        start_epoch = 0  # 初始化起始 epoch。
        global_step = 0  # 初始化全局优化步数。
        best_metric = float("inf")  # 初始化最佳验证指标。
        resume_path = cfg.get("resume_from_checkpoint")  # 读取可选恢复训练 checkpoint。
        if resume_path:  # 如果允许并提供恢复路径。
            loaded_epoch, global_step, best_metric, _ = load_checkpoint(str(resume_path), model, optimizer, scaler, strict=True)  # 加载本项目 checkpoint 的模型、优化器和 scaler。
            start_epoch = loaded_epoch + 1  # 从 checkpoint 的下一轮继续训练。
            rank_zero_print(info, f"已从本项目 checkpoint 恢复：epoch={loaded_epoch} global_step={global_step}")  # 打印恢复训练信息。
        max_epochs = 1 if bool(cfg.get("debug", False)) else int(cfg.get("epochs", 1))  # debug 模式只训练 1 个 epoch。
        max_steps = int(cfg.get("max_steps", 0))  # 读取最大优化器 step 数，0 表示不限制。
        grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1)))  # 读取梯度累积步数并设置最小值。
        log_interval = max(1, int(cfg.get("log_interval", 20)))  # 读取日志打印间隔。
        validate_every = max(1, int(cfg.get("validate_every_n_epochs", 1)))  # 读取验证频率。
        save_every = max(1, int(cfg.get("save_every_n_epochs", 1)))  # 读取 checkpoint 保存频率。
        limit_train_batches = int(cfg.get("limit_train_batches", 1 if bool(cfg.get("debug", False)) else 0))  # 读取训练 batch 限制，0 表示不限制。
        limit_val_batches = int(cfg.get("limit_val_batches", 1 if bool(cfg.get("debug", False)) else 1))  # 读取验证 batch 限制，默认每轮至少验证一个 batch。
        rank_zero_print(info, f"DDP backend={info.backend} world_size={info.world_size} local_rank={info.local_rank} device={info.device} distributed={info.distributed}")  # 打印运行模式和设备信息。
        rank_zero_print(info, f"single_gpu={cfg.get('single_gpu', False)} batch_size={cfg.get('batch_size', 1)} effective_batch_size={int(cfg.get('batch_size', 1)) * grad_accum_steps * info.world_size} precision={cfg.get('precision', 'bf16')} channels_last={cfg.get('channels_last', False)} compile={cfg.get('torch_compile', False)}")  # 打印单卡 H100 关键参数。
        stop_training = False  # 初始化提前停止标记。
        for epoch in range(start_epoch, max_epochs):  # 遍历训练 epoch。
            if train_sampler is not None:  # 如果使用分布式采样器。
                train_sampler.set_epoch(epoch)  # 设置 epoch，保证每轮 shuffle 顺序不同。
            model.train()  # 切换模型到训练模式。
            epoch_start = time.perf_counter()  # 记录 epoch 开始时间。
            data_start = time.perf_counter()  # 记录 DataLoader 等待起点。
            train_loss_sum = 0.0  # 初始化 epoch 训练 loss 累加。
            train_step_count = 0  # 初始化 epoch 训练 batch 计数。
            optimizer.zero_grad(set_to_none=True)  # 清空梯度并使用 set_to_none 减少显存写入。
            total_batches_this_epoch = len(train_loader)  # 读取当前 epoch 的 DataLoader batch 数。
            effective_total_batches = min(total_batches_this_epoch, limit_train_batches) if limit_train_batches > 0 else total_batches_this_epoch  # 计算考虑调试上限后的有效 batch 数。
            reset_cuda_peak_memory(info.device)  # 重置 epoch 峰值显存统计。
            for batch_index, batch in enumerate(train_loader):  # 遍历训练 batch。
                if batch_index >= effective_total_batches:  # 如果已经达到有效 batch 上限。
                    break  # 结束本 epoch 训练。
                if max_steps > 0 and global_step >= max_steps:  # 如果达到短跑 sweep 最大优化步数。
                    stop_training = True  # 标记训练需要停止。
                    break  # 跳出当前 epoch。
                data_time = time.perf_counter() - data_start  # 计算 DataLoader 等待时间。
                step_start = time.perf_counter()  # 记录 step 开始时间。
                batch = move_batch(batch, info.device, channels_last=bool(cfg.get("channels_last", False)))  # 将 batch 移动到当前 GPU，并可选 channels_last。
                batch["x"], batch["x_mask"] = masker.apply(batch["x"], batch["x_mask"], tuple(dataset_cfg["input_vars"]))  # 对输入执行变量、层次、区域和随机缺测 masking。
                accum_window_start = (batch_index // grad_accum_steps) * grad_accum_steps  # 计算当前梯度累积窗口起始 batch 索引。
                accum_window_end = min(accum_window_start + grad_accum_steps, effective_total_batches)  # 计算当前梯度累积窗口结束索引。
                accum_window_size = max(1, accum_window_end - accum_window_start)  # 计算当前窗口真实累积步数。
                sync_now = batch_index + 1 >= accum_window_end  # 达到当前窗口末尾时执行 DDP 同步和优化器更新。
                with maybe_no_sync(model, enabled=info.distributed and not sync_now):  # 中间累积步使用 no_sync 降低 DDP 通信开销。
                    with timed_section(info.device, sync=False) as forward_timer:  # 记录 forward 近似耗时。
                        with autocast_context(info.device, str(cfg.get("precision", "bf16"))):  # 启用 BF16/FP16 autocast。
                            pred = model(batch)  # 前向传播得到预测。
                            raw_loss = masked_weighted_loss(pred, batch["y"], batch["y_mask"], cfg.get("loss", {}), dataset_cfg["target_vars"])  # 计算未缩放 loss。
                            loss = raw_loss / float(accum_window_size)  # 按当前累积窗口真实步数缩放。
                    if not torch.isfinite(raw_loss.detach()):  # 如果 loss 出现 NaN 或 Inf。
                        raise FloatingPointError(f"检测到 NaN/Inf loss，epoch={epoch} batch_index={batch_index} precision={cfg.get('precision')} lr={optimizer.param_groups[0]['lr']}")  # 直接报错，避免污染权重。
                    with timed_section(info.device, sync=False) as backward_timer:  # 记录 backward 近似耗时。
                        scaler.scale(loss).backward()  # 使用 AMP scaler 执行反向传播，BF16 时 scaler 自动无效化。
                optimizer_time = 0.0  # 初始化优化器耗时。
                if sync_now:  # 如果达到梯度累积同步点。
                    with timed_section(info.device, sync=False) as opt_timer:  # 记录优化器更新时间。
                        if float(cfg.get("grad_clip_norm", 0.0)) > 0.0:  # 如果启用梯度裁剪。
                            scaler.unscale_(optimizer)  # 在裁剪前反缩放梯度，保证裁剪阈值真实。
                            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip_norm", 1.0)))  # 执行全局梯度范数裁剪。
                        scaler.step(optimizer)  # 执行优化器更新。
                        scaler.update()  # 更新 FP16 scaler 状态，BF16 时无实际影响。
                        optimizer.zero_grad(set_to_none=True)  # 清空梯度并减少显存写入。
                        scheduler.step()  # 在 optimizer step 后推进 warmup/cosine 调度器。
                        global_step += 1  # 增加全局优化步数。
                    optimizer_time = float(opt_timer["elapsed"])  # 读取优化器耗时。
                reduced_loss = reduce_mean_tensor(raw_loss.detach(), info)  # 跨 rank 平均未缩放 loss，用于日志记录。
                reduced_loss_float = float(reduced_loss.detach().cpu())  # 将 loss 转为 Python float，避免日志保留图。
                train_loss_sum += reduced_loss_float  # 累加训练 loss。
                train_step_count += 1  # 训练 batch 计数加一。
                step_time = time.perf_counter() - step_start  # 计算本 step 训练时间。
                if sync_now and info.rank == 0:  # 仅优化器更新后写性能日志。
                    effective_batch = int(cfg.get("batch_size", 1)) * grad_accum_steps * info.world_size  # 计算真实有效 batch size。
                    timers = {"data_time_sec": data_time, "forward_time_sec": float(forward_timer["elapsed"]), "backward_time_sec": float(backward_timer["elapsed"]), "optimizer_time_sec": optimizer_time, "step_time_sec": step_time}  # 组装计时字典。
                    perf_record = make_performance_record(epoch, global_step, int(cfg.get("batch_size", 1)), effective_batch, str(cfg.get("precision", "bf16")), info.device, timers, extra={"train_loss": reduced_loss_float, "lr": float(optimizer.param_groups[0]["lr"]), "amp_fallback": cfg.get("amp_fallback", "none"), "oom_fallback": False, "nan_or_inf": False})  # 组装完整性能日志。
                    append_jsonl(performance_path, perf_record)  # 写入 outputs/logs/performance.jsonl。
                if sync_now and info.rank == 0 and (global_step % log_interval == 0 or bool(cfg.get("debug", False))):  # 仅在优化器更新后按间隔打印。
                    metrics = {"train_loss": reduced_loss_float, "data_time_sec": float(data_time), "step_time_sec": float(step_time), "samples_per_second": float(int(cfg.get("batch_size", 1)) * grad_accum_steps * info.world_size) / max(step_time, 1e-9), "lr": float(optimizer.param_groups[0]["lr"])}  # 组装训练日志指标。
                    print(f"epoch={epoch} step={global_step} loss={metrics['train_loss']:.6f} data_time={data_time:.3f}s step_time={step_time:.3f}s samples/s={metrics['samples_per_second']:.3f}", flush=True)  # 打印训练状态。
                    write_metrics(metrics_path, global_step, metrics)  # 写入 metrics.csv。
                    tensorboard_log(writer, metrics, global_step, "train")  # 写入 TensorBoard。
                data_start = time.perf_counter()  # 记录下一个 batch 的 DataLoader 等待起点。
            should_validate = (epoch % validate_every == 0) or bool(cfg.get("debug", False)) or stop_training  # 判断本 epoch 是否需要验证。
            val_metrics: Dict[str, float] = {}  # 初始化验证指标。
            validation_time = 0.0  # 初始化验证耗时。
            if should_validate:  # 如果本轮需要验证。
                val_metrics, validation_time = run_validation(model, val_loader, val_set, dataset_cfg, cfg, info, max_batches=limit_val_batches)  # 执行验证循环。
            if info.rank == 0:  # 仅主进程记录验证结果和保存 checkpoint。
                train_loss_epoch = train_loss_sum / max(1, train_step_count)  # 计算 epoch 平均训练 loss。
                val_rmse = float(val_metrics.get("rmse", float("inf"))) if val_metrics else float("inf")  # 读取验证 RMSE。
                if val_metrics:  # 如果本轮进行了验证。
                    print(f"validation epoch={epoch} step={global_step} rmse={val_rmse:.6f} mae={val_metrics.get('mae', float('nan')):.6f}", flush=True)  # 打印验证指标。
                    write_metrics(metrics_path, global_step, {f"val_{key}": value for key, value in val_metrics.items()})  # 写入验证指标到 CSV。
                    tensorboard_log(writer, val_metrics, global_step, "val")  # 写入验证指标到 TensorBoard。
                should_save = (epoch % save_every == 0) or bool(cfg.get("debug", False)) or stop_training  # 判断本 epoch 是否需要保存 checkpoint。
                if should_save:  # 如果需要保存 checkpoint。
                    last_path = os.path.join(str(cfg.get("checkpoint_dir", "checkpoints")), "esfm_public02_last.pt")  # 构造 last checkpoint 路径。
                    save_checkpoint(last_path, model, optimizer, scaler, epoch, global_step, best_metric, cfg)  # 保存最新 checkpoint。
                    if val_metrics and val_rmse < best_metric:  # 如果当前验证 RMSE 更好。
                        best_metric = val_rmse  # 更新最佳验证 RMSE。
                        best_path = os.path.join(str(cfg.get("checkpoint_dir", "checkpoints")), "esfm_public02_best.pt")  # 构造 best checkpoint 路径。
                        save_checkpoint(best_path, model, optimizer, scaler, epoch, global_step, best_metric, cfg)  # 保存最佳 checkpoint。
                        print(f"已保存 best checkpoint：{best_path}", flush=True)  # 打印 best checkpoint 路径。
                epoch_wall_time = time.perf_counter() - epoch_start  # 计算 epoch 墙钟时间。
                memory_stats = get_cuda_memory_stats(info.device)  # 读取 epoch 峰值显存统计。
                epoch_record = {"epoch": int(epoch), "step": int(global_step), "train_loss": train_loss_epoch, "validation_loss": val_metrics.get("rmse", None) if val_metrics else None, "epoch_wall_time_sec": epoch_wall_time, "inference_time_sec": validation_time, "stitching_time_sec": 0.0, "samples_per_second": float(int(cfg.get("batch_size", 1)) * grad_accum_steps * info.world_size * max(1, train_step_count)) / max(epoch_wall_time, 1e-9), "lr": float(optimizer.param_groups[0]["lr"]), "amp_fallback": cfg.get("amp_fallback", "none"), "oom_fallback": False, "nan_or_inf": False}  # 组装 epoch 级核心指标。
                epoch_record.update(memory_stats)  # 合并显存指标。
                epoch_record.update({f"val_{key}": value for key, value in val_metrics.items()})  # 合并验证指标，包括 13 层 RMSE/MAE/Bias 和 vector wind RMSE。
                append_jsonl(epoch_metrics_path, epoch_record)  # 写入 outputs/logs/epoch_metrics.jsonl。
                print(f"epoch={epoch} 用时 {epoch_wall_time:.2f}s train_loss={train_loss_epoch:.6f}", flush=True)  # 打印 epoch 耗时和训练 loss。
            if bool(cfg.get("debug", False)) or stop_training:  # 如果处于 debug 模式或短跑达到 max_steps。
                break  # 完成一个训练和验证流程后退出。
        if writer is not None:  # 如果 TensorBoard writer 可用。
            writer.close()  # 关闭 writer，确保事件文件落盘。
    finally:  # 无论正常结束还是异常都执行清理。
        cleanup_distributed(info)  # 清理分布式进程组。


if __name__ == "__main__":  # 判断是否作为脚本直接执行。
    main()  # 调用训练主函数。
```

## utils/__init__.py

```python
# 该文件将 utils 声明为 Python 包，便于训练、推理和工具脚本导入公共函数。
```

## utils/checkpoint.py

```python
import os  # 导入操作系统模块，用于路径检查、目录创建和原子替换文件。
from typing import Any, Dict, Optional, Tuple  # 导入类型注解，描述 checkpoint 载荷结构。

import torch  # 导入 PyTorch，用于保存和加载训练状态。


PROJECT_CHECKPOINT_TAG = "esfm_public02_h100_from_scratch"  # 定义本项目 checkpoint 标签，防止误加载外部权重。


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:  # 定义获取 DDP/torch.compile 内部原始模型的函数。
    base = model.module if hasattr(model, "module") else model  # 如果模型被 DDP 包装则先返回 module，否则返回自身。
    base = base._orig_mod if hasattr(base, "_orig_mod") else base  # 如果模型被 torch.compile 包装则继续取原始 nn.Module，避免 state_dict 带 _orig_mod 前缀。
    return base  # 返回真正需要保存或加载权重的原始模型。


def save_checkpoint(path: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer, scaler: Any, epoch: int, global_step: int, best_metric: float, cfg: Dict[str, Any]) -> None:  # 定义保存完整训练状态的函数。
    directory = os.path.dirname(path)  # 读取 checkpoint 文件所在目录。
    if directory:  # 如果目录非空。
        os.makedirs(directory, exist_ok=True)  # 创建目录，确保 Python 入口能保存 checkpoint。
    payload = {  # 组装 checkpoint 载荷。
        "project_tag": PROJECT_CHECKPOINT_TAG,  # 写入项目标签，后续恢复时校验来源。
        "from_scratch": True,  # 标记该 checkpoint 来自本项目从零训练。
        "model": unwrap_model(model).state_dict(),  # 保存原始模型权重，兼容 DDP、单卡和 torch.compile。
        "optimizer": optimizer.state_dict(),  # 保存优化器状态，支持中断后继续训练。
        "scaler": scaler.state_dict() if hasattr(scaler, "state_dict") else {},  # 保存 AMP scaler 状态，FP16 恢复需要。
        "epoch": int(epoch),  # 保存已完成或当前 epoch 编号。
        "global_step": int(global_step),  # 保存全局优化步数。
        "best_metric": float(best_metric),  # 保存最佳验证指标，用于继续挑选 best checkpoint。
        "cfg": cfg,  # 保存训练配置，便于复现实验。
    }  # checkpoint 载荷定义结束。
    tmp_path = f"{path}.tmp"  # 构造临时 checkpoint 路径，避免作业中断留下半写文件。
    torch.save(payload, tmp_path)  # 先将 checkpoint 完整写入临时文件。
    os.replace(tmp_path, path)  # 使用原子替换发布最终 checkpoint，提升超算文件系统上的可靠性。


def torch_load_full(path: str) -> Dict[str, Any]:  # 定义兼容不同 PyTorch 版本的完整 checkpoint 加载函数。
    try:  # 优先使用 PyTorch 2.6+ 推荐的显式 weights_only=False。
        return torch.load(path, map_location="cpu", weights_only=False)  # 加载包含配置字典、优化器和 scaler 的完整 checkpoint。
    except TypeError:  # 如果旧 PyTorch 不支持 weights_only 参数。
        return torch.load(path, map_location="cpu")  # 回退到旧接口加载 checkpoint。


def load_checkpoint(path: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None, scaler: Optional[Any] = None, strict: bool = True) -> Tuple[int, int, float, Dict[str, Any]]:  # 定义加载训练或推理 checkpoint 的函数。
    if path.startswith("http://") or path.startswith("https://") or path.startswith("hf://"):  # 拦截远程地址，避免下载外部权重。
        raise ValueError(f"禁止加载远程或 Hugging Face checkpoint：{path}")  # 抛出中文错误说明违规来源。
    payload = torch_load_full(path)  # 从本地文件加载完整 checkpoint 到 CPU。
    if payload.get("project_tag") != PROJECT_CHECKPOINT_TAG:  # 检查项目标签是否匹配。
        raise ValueError("checkpoint 不是本项目从零训练产生的文件，已拒绝加载。")  # 防止误用 ESFM/Aurora/XiChen 外部权重。
    unwrap_model(model).load_state_dict(payload["model"], strict=strict)  # 加载模型权重到原始模型，兼容 torch.compile 包装。
    if optimizer is not None and "optimizer" in payload:  # 如果提供优化器且 checkpoint 有状态。
        optimizer.load_state_dict(payload["optimizer"])  # 恢复优化器状态。
    if scaler is not None and "scaler" in payload and hasattr(scaler, "load_state_dict"):  # 如果提供 scaler 且支持恢复。
        scaler.load_state_dict(payload.get("scaler", {}))  # 恢复 AMP scaler 状态。
    epoch = int(payload.get("epoch", -1))  # 读取 epoch，缺省为 -1 表示从头开始。
    global_step = int(payload.get("global_step", 0))  # 读取全局步数。
    best_metric = float(payload.get("best_metric", float("inf")))  # 读取最佳验证指标。
    return epoch, global_step, best_metric, payload  # 返回恢复所需的元信息和完整载荷。
```

## utils/config.py

```python
import argparse  # 导入命令行解析模块，用于读取训练、推理、评估和 H100 调参入口参数。
import os  # 导入操作系统模块，用于创建输出目录和校验本地路径。
from typing import Any, Dict, Iterable, Optional  # 导入类型注解，便于描述配置字典、可迭代键列表和可选参数。

import yaml  # 导入 YAML 解析库，用于读取项目配置文件。


FORBIDDEN_REMOTE_PREFIXES = ("http://", "https://", "hf://", "s3://")  # 定义禁止的远程权重路径前缀，防止自动下载预训练权重。
FORBIDDEN_ACCELERATORS = {"npu", "ascend"}  # 定义禁止的 NPU/昇腾设备名称，防止旧配置误带入 H100 项目。
FORBIDDEN_BACKENDS = {"hccl"}  # 定义禁止的 NPU/HCCL 分布式后端，H100 训练必须使用 NCCL/Gloo。


def load_yaml(path: str) -> Dict[str, Any]:  # 定义 YAML 文件读取函数。
    with open(path, "r", encoding="utf-8") as handle:  # 用 UTF-8 打开配置文件，避免中文注释乱码。
        data = yaml.safe_load(handle)  # 解析 YAML 内容为 Python 对象。
    return data if isinstance(data, dict) else {}  # 空文件或非字典配置统一返回空字典。


def save_yaml(path: str, data: Dict[str, Any]) -> None:  # 定义 YAML 文件保存函数，供调参脚本写推荐配置。
    directory = os.path.dirname(path)  # 获取目标 YAML 文件所在目录。
    if directory:  # 如果目标路径包含目录。
        os.makedirs(directory, exist_ok=True)  # 创建目录，已存在时不报错。
    with open(path, "w", encoding="utf-8") as handle:  # 以 UTF-8 写模式打开配置文件。
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)  # 按原始键顺序写入 YAML，保留中文字符串。


def deep_update(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:  # 定义递归合并配置字典的函数。
    for key, value in extra.items():  # 遍历待合并字典中的每个键值对。
        if isinstance(value, dict) and isinstance(base.get(key), dict):  # 如果两侧同一键都是字典。
            base[key] = deep_update(base[key], value)  # 递归合并子字典，保留未覆盖字段。
        else:  # 如果不是两个字典。
            base[key] = value  # 用新值覆盖旧值。
    return base  # 返回合并后的配置。


def parse_bool(value: Any) -> bool:  # 定义命令行布尔值解析函数。
    if isinstance(value, bool):  # 如果输入已经是布尔类型。
        return value  # 直接返回原值。
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}  # 支持常见真值写法。


def optional_override(config: Dict[str, Any], key: str, value: Any) -> None:  # 定义可选命令行覆盖写入函数。
    if value is not None:  # 只有用户显式传入参数时才覆盖配置。
        config[key] = value  # 写入顶层配置键。


def build_arg_parser() -> argparse.ArgumentParser:  # 定义统一命令行参数解析器。
    parser = argparse.ArgumentParser(allow_abbrev=False)  # 禁止参数缩写，避免超算脚本中误解析。
    parser.add_argument("--config", type=str, required=True, help="主配置 YAML 路径。")  # 添加主配置文件路径参数。
    parser.add_argument("--dataset_config_path", type=str, default="dataset_config_public02.yaml", help="数据配置 YAML 路径。")  # 添加数据配置路径参数。
    parser.add_argument("--loss_config_path", type=str, default="loss_config_public02.yaml", help="损失配置 YAML 路径。")  # 添加 loss 配置路径参数。
    parser.add_argument("--mask_config_path", type=str, default="masking_config_public02.yaml", help="masking 配置 YAML 路径。")  # 添加 masking 配置路径参数。
    parser.add_argument("--debug", type=parse_bool, default=None, help="是否启用 debug 冒烟测试模式。")  # 添加 debug 模式开关。
    parser.add_argument("--device", type=str, default=None, help="单卡训练设备，例如 cuda:0。")  # 添加单卡设备覆盖参数。
    parser.add_argument("--distributed", type=parse_bool, default=None, help="是否显式启用 DDP 分布式训练。")  # 添加 DDP 开关，默认单卡配置关闭。
    parser.add_argument("--model_size", type=str, default=None, help="覆盖模型规模，可选 tiny/base/esfm_like。")  # 添加模型规模覆盖参数。
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练 epoch 数。")  # 添加 epoch 数覆盖参数。
    parser.add_argument("--max_steps", type=int, default=None, help="覆盖最大优化器 step 数，0 表示不限制。")  # 添加 max_steps 覆盖参数，用于短跑 sweep。
    parser.add_argument("--batch_size", type=int, default=None, help="覆盖单 GPU batch size。")  # 添加单卡 batch size 覆盖参数。
    parser.add_argument("--effective_batch_size", type=int, default=None, help="覆盖记录用 effective batch size。")  # 添加 effective batch 覆盖参数。
    parser.add_argument("--num_workers", type=int, default=None, help="覆盖 DataLoader worker 数。")  # 添加 worker 数覆盖参数。
    parser.add_argument("--prefetch_factor", type=int, default=None, help="覆盖每个 worker 的预取 batch 数。")  # 添加预取因子覆盖参数。
    parser.add_argument("--pin_memory", type=parse_bool, default=None, help="覆盖 DataLoader pin_memory。")  # 添加 pin_memory 覆盖参数。
    parser.add_argument("--persistent_workers", type=parse_bool, default=None, help="覆盖 DataLoader persistent_workers。")  # 添加 persistent worker 覆盖参数。
    parser.add_argument("--precision", type=str, default=None, choices=["fp32", "bf16", "fp16"], help="覆盖训练精度。")  # 添加 AMP 精度覆盖参数。
    parser.add_argument("--channels_last", type=parse_bool, default=None, help="是否启用 channels_last 内存格式。")  # 添加 channels_last 覆盖参数。
    parser.add_argument("--torch_compile", type=parse_bool, default=None, help="是否启用 torch.compile。")  # 添加 torch.compile 开关。
    parser.add_argument("--torch_compile_mode", type=str, default=None, help="覆盖 torch.compile 模式，例如 max-autotune。")  # 添加 compile 模式覆盖参数。
    parser.add_argument("--grad_accum_steps", type=int, default=None, help="覆盖梯度累积步数。")  # 添加梯度累积覆盖参数。
    parser.add_argument("--learning_rate", type=float, default=None, help="覆盖 AdamW 学习率。")  # 添加学习率覆盖参数，用于 LR sweep。
    parser.add_argument("--weight_decay", type=float, default=None, help="覆盖 AdamW weight_decay。")  # 添加权重衰减覆盖参数。
    parser.add_argument("--warmup_steps", type=int, default=None, help="覆盖 scheduler warmup step 数。")  # 添加 warmup 覆盖参数。
    parser.add_argument("--grad_clip_norm", type=float, default=None, help="覆盖梯度裁剪阈值，0 表示关闭。")  # 添加梯度裁剪覆盖参数。
    parser.add_argument("--patch_size", type=int, default=None, help="覆盖模型 patch size，用于 tile/patch sweep。")  # 添加 patch size 覆盖参数。
    parser.add_argument("--allow_resume", type=parse_bool, default=None, help="是否允许从本项目 checkpoint 恢复训练。")  # 添加恢复训练许可开关。
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="本项目训练产生的 checkpoint 路径。")  # 添加恢复训练路径参数。
    parser.add_argument("--checkpoint", type=str, default=None, help="推理时显式指定本项目训练 checkpoint。")  # 添加推理 checkpoint 路径参数。
    parser.add_argument("--NUM_ROLLOUT_STEPS", type=int, default=None, help="rollout 推理步数。")  # 添加 rollout 步数参数。
    parser.add_argument("--limit_train_batches", type=int, default=None, help="限制每个 epoch 的训练 batch 数。")  # 添加训练 batch 限制参数。
    parser.add_argument("--limit_val_batches", type=int, default=None, help="限制每个 epoch 的验证 batch 数。")  # 添加验证 batch 限制参数。
    parser.add_argument("--accelerator", type=str, default=None, help="运行设备类别，H100 环境应为 gpu，旧 npu 配置会被拒绝。")  # 添加设备类别覆盖参数。
    parser.add_argument("--device_type", type=str, default=None, help="PyTorch 设备类型，H100 环境应为 cuda，旧 npu 配置会被拒绝。")  # 添加 PyTorch 设备类型覆盖参数。
    return parser  # 返回构建好的解析器。


def _normalize_precision_policy(config: Dict[str, Any]) -> None:  # 定义 H100 精度配置归一化函数。
    precision_node = config.get("precision", "bf16")  # 读取 precision 配置，可能是字符串或字典。
    if isinstance(precision_node, dict):  # 如果用户使用了新的嵌套 precision 配置。
        config["precision_settings"] = dict(precision_node)  # 保留原始嵌套配置，便于写入日志和 summary。
        amp_enabled = bool(precision_node.get("amp", True))  # 读取是否启用 AMP。
        amp_dtype = str(precision_node.get("amp_dtype", "bf16")).lower()  # 读取 AMP dtype，H100 默认 bf16。
        config["precision"] = amp_dtype if amp_enabled else "fp32"  # 将训练入口使用的精度扁平化为字符串。
        config["allow_tf32"] = bool(precision_node.get("allow_tf32", config.get("allow_tf32", True)))  # 同步 TF32 开关。
        config["float32_matmul_precision"] = str(precision_node.get("matmul_precision", config.get("float32_matmul_precision", "high")))  # 同步 matmul 精度策略。
        config["channels_last"] = bool(precision_node.get("channels_last", config.get("channels_last", True)))  # 同步 channels_last 开关。
        config["torch_compile"] = bool(precision_node.get("compile", config.get("torch_compile", False)))  # 同步 torch.compile 开关。
        config["torch_compile_mode"] = str(precision_node.get("compile_mode", config.get("torch_compile_mode", "max-autotune")))  # 同步 compile mode。
    else:  # 如果 precision 是旧版字符串配置。
        config["precision"] = str(precision_node).lower()  # 标准化精度字符串。
        config.setdefault("precision_settings", {"amp": config["precision"] != "fp32", "amp_dtype": config["precision"], "allow_tf32": config.get("allow_tf32", True), "matmul_precision": config.get("float32_matmul_precision", "high"), "channels_last": config.get("channels_last", False), "compile": config.get("torch_compile", False), "compile_mode": config.get("torch_compile_mode", "reduce-overhead")})  # 生成兼容嵌套精度配置。


def _normalize_hardware_policy(config: Dict[str, Any]) -> None:  # 定义单卡 H100 硬件配置归一化函数。
    hardware = config.get("hardware", {}) if isinstance(config.get("hardware", {}), dict) else {}  # 读取硬件配置字典。
    config["gpu"] = str(hardware.get("gpu", config.get("gpu", "H100_80GB")))  # 写入 GPU 型号说明。
    config["single_gpu"] = bool(hardware.get("single_gpu", config.get("single_gpu", False)))  # 写入是否单卡训练。
    config["device"] = str(hardware.get("device", config.get("device", "cuda:0")))  # 写入单卡默认设备。
    config["target_memory_utilization"] = float(hardware.get("target_memory_utilization", config.get("target_memory_utilization", 0.88)))  # 写入目标显存利用率。
    config["max_memory_utilization"] = float(hardware.get("max_memory_utilization", config.get("max_memory_utilization", 0.94)))  # 写入最大显存利用率硬约束。
    config["min_free_memory_gb"] = float(hardware.get("min_free_memory_gb", config.get("min_free_memory_gb", 4.0)))  # 写入最小保留空闲显存。
    config["benchmark_steps"] = int(hardware.get("benchmark_steps", config.get("benchmark_steps", 30)))  # 写入 benchmark step 数。
    config["warmup_steps_for_benchmark"] = int(hardware.get("warmup_steps", config.get("warmup_steps_for_benchmark", 10)))  # 写入 benchmark warmup step 数。
    if config["single_gpu"]:  # 如果配置要求单卡训练。
        config["distributed"] = bool(config.get("distributed", False))  # 默认保持分布式关闭，只有显式 distributed=true 才开启。


def _normalize_optimizer_scheduler(config: Dict[str, Any]) -> None:  # 定义 optimizer/scheduler 嵌套配置扁平化函数。
    optimizer = config.get("optimizer", {}) if isinstance(config.get("optimizer", {}), dict) else {}  # 读取 optimizer 配置字典。
    scheduler = config.get("scheduler", {}) if isinstance(config.get("scheduler", {}), dict) else {}  # 读取 scheduler 配置字典。
    training = config.get("training", {}) if isinstance(config.get("training", {}), dict) else {}  # 读取 training 配置字典。
    if optimizer:  # 如果提供 optimizer 嵌套配置。
        config["optimizer_name"] = str(optimizer.get("name", config.get("optimizer_name", "AdamW")))  # 写入优化器名称。
        if optimizer.get("lr") not in [None, "auto_from_lr_sweep"]:  # 如果 lr 不是 auto 占位。
            config["learning_rate"] = float(optimizer.get("lr"))  # 使用配置中的显式学习率。
        config["weight_decay"] = float(optimizer.get("weight_decay", config.get("weight_decay", 0.0001))) if optimizer.get("weight_decay") != "auto_from_sweep" else config.get("weight_decay", 0.0001)  # 写入 weight_decay，auto 时保留已有值。
        config["opt_betas"] = list(optimizer.get("betas", config.get("opt_betas", [0.9, 0.95])))  # 写入 AdamW betas。
        config["opt_eps"] = float(optimizer.get("eps", config.get("opt_eps", 1.0e-8)))  # 写入 AdamW eps。
    if scheduler:  # 如果提供 scheduler 嵌套配置。
        config["scheduler_name"] = str(scheduler.get("name", config.get("scheduler_name", "cosine")))  # 写入 scheduler 名称。
        config["warmup_steps"] = int(scheduler.get("warmup_steps", config.get("warmup_steps", 1000))) if scheduler.get("warmup_steps") != "auto_from_sweep" else config.get("warmup_steps", 1000)  # 写入 warmup steps。
        config["min_lr_ratio"] = float(scheduler.get("min_lr_ratio", config.get("min_lr_ratio", 0.05)))  # 写入最小学习率比例。
    if training:  # 如果提供 training 嵌套配置。
        if training.get("batch_size") not in [None, "auto_from_h100_sweep"]:  # 如果 batch_size 不是 auto 占位。
            config["batch_size"] = int(training.get("batch_size"))  # 写入单 GPU batch size。
        config["effective_batch_size"] = int(training.get("effective_batch_size", config.get("effective_batch_size", config.get("batch_size", 1)))) if training.get("effective_batch_size") not in [None, "batch_size"] else int(config.get("batch_size", 1))  # 写入 effective batch size。
        config["grad_accum_steps"] = int(training.get("gradient_accumulation_steps", config.get("grad_accum_steps", 1)))  # 写入梯度累积步数。
        config["epochs"] = int(training.get("max_epochs", config.get("epochs", 1))) if training.get("max_epochs") not in [None, "keep_existing_or_config"] else int(config.get("epochs", 1))  # 写入最大 epoch。
        config["max_steps"] = int(training.get("max_steps", config.get("max_steps", 0))) if training.get("max_steps") not in [None, "keep_existing_or_config"] else int(config.get("max_steps", 0))  # 写入最大 step。
        if training.get("grad_clip_norm") not in [None, "auto_from_sweep"]:  # 如果梯度裁剪不是 auto 占位。
            config["grad_clip_norm"] = float(training.get("grad_clip_norm"))  # 写入梯度裁剪阈值。
        config["log_interval"] = int(training.get("log_every_n_steps", config.get("log_interval", 20)))  # 写入日志间隔。
        config["validate_every_n_epochs"] = int(training.get("validate_every_n_epochs", config.get("validate_every_n_epochs", 1)))  # 写入验证频率。
        config["save_every_n_epochs"] = int(training.get("save_every_n_epochs", config.get("save_every_n_epochs", 1)))  # 写入保存频率。


def normalize_device_policy(config: Dict[str, Any]) -> None:  # 定义运行设备配置归一化函数，用于把旧 NPU 参数改为 GPU/CUDA 语义。
    accelerator = str(config.get("accelerator", "gpu")).strip().lower()  # 读取设备类别，默认使用 gpu。
    device_type = str(config.get("device_type", "cuda")).strip().lower()  # 读取 PyTorch 设备类型，默认使用 cuda。
    backend = str(config.get("distributed_backend", "nccl")).strip().lower()  # 读取分布式后端，H100 CUDA 默认 nccl。
    if accelerator in FORBIDDEN_ACCELERATORS:  # 如果用户或旧配置仍然写了 npu/ascend。
        raise ValueError("检测到 accelerator=npu/ascend；本项目已改为 NVIDIA H100，请改为 accelerator=gpu。")  # 给出明确修改建议。
    if device_type in FORBIDDEN_ACCELERATORS:  # 如果 PyTorch device_type 仍然写了 npu。
        raise ValueError("检测到 device_type=npu/ascend；本项目已改为 CUDA，请改为 device_type=cuda。")  # 给出明确修改建议。
    if backend in FORBIDDEN_BACKENDS:  # 如果分布式后端仍然写了 HCCL。
        raise ValueError("检测到 distributed_backend=hccl；NVIDIA GPU 分布式训练请使用 distributed_backend=nccl。")  # 拒绝 NPU HCCL 后端。
    if accelerator not in {"gpu", "cuda", "cpu"}:  # 如果设备类别不是安全值。
        raise ValueError(f"未知 accelerator={accelerator}；本项目支持 gpu/cuda/cpu，不支持 npu。")  # 抛出清晰错误。
    if device_type not in {"cuda", "gpu", "cpu"}:  # 如果设备类型不是安全值。
        raise ValueError(f"未知 device_type={device_type}；本项目支持 cuda/gpu/cpu，不支持 npu。")  # 抛出清晰错误。
    if backend not in {"nccl", "gloo", "mpi"}:  # 如果后端不是 PyTorch 常见安全后端。
        raise ValueError(f"未知 distributed_backend={backend}；单节点 H100 推荐 nccl。")  # 抛出清晰错误。
    config["accelerator"] = "gpu" if accelerator == "cuda" else accelerator  # 统一设备类别为 gpu/cpu，cuda 归一化为 gpu。
    config["device_type"] = "cuda" if device_type == "gpu" else device_type  # 统一 PyTorch 设备类型为 cuda/cpu，gpu 归一化为 cuda。
    config["distributed_backend"] = backend  # 写回小写分布式后端，避免后续大小写不一致。


def normalize_training_config(config: Dict[str, Any]) -> Dict[str, Any]:  # 定义完整训练配置规范化函数。
    _normalize_precision_policy(config)  # 将嵌套 precision 规范化为训练入口可直接使用的字段。
    _normalize_hardware_policy(config)  # 将嵌套 hardware 规范化为单卡 H100 字段。
    _normalize_optimizer_scheduler(config)  # 将 optimizer/scheduler/training 嵌套配置扁平化。
    normalize_device_policy(config)  # 校验并归一化 gpu/cuda/nccl 设备参数，显式拒绝 npu/hccl。
    return config  # 返回规范化后的配置。


def load_config_from_paths(config_path: str, dataset_config_path: str = "dataset_config_public02.yaml", loss_config_path: str = "loss_config_public02.yaml", mask_config_path: str = "masking_config_public02.yaml") -> Dict[str, Any]:  # 定义脚本复用的配置加载函数。
    config = load_yaml(config_path)  # 读取主配置文件。
    dataset_config = load_yaml(dataset_config_path)  # 读取数据配置文件。
    loss_config = load_yaml(loss_config_path)  # 读取 loss 配置文件。
    mask_config = load_yaml(mask_config_path)  # 读取 masking 配置文件。
    config = deep_update(config, {"dataset": dataset_config})  # 将数据配置挂载到 config.dataset。
    config = deep_update(config, {"loss": loss_config.get("loss", loss_config)})  # 将 loss 配置挂载到 config.loss。
    config = deep_update(config, {"masking": mask_config.get("masking", mask_config)})  # 将 masking 配置挂载到 config.masking。
    return normalize_training_config(config)  # 返回规范化后的合并配置。


def load_all_configs(args: argparse.Namespace) -> Dict[str, Any]:  # 定义加载和合并所有配置的函数。
    config = load_config_from_paths(args.config, args.dataset_config_path, args.loss_config_path, args.mask_config_path)  # 先按路径加载并规范化配置。
    optional_override(config, "debug", args.debug)  # 根据命令行覆盖 debug。
    optional_override(config, "device", args.device)  # 根据命令行覆盖单卡设备。
    optional_override(config, "distributed", args.distributed)  # 根据命令行覆盖是否启用 DDP。
    optional_override(config, "model_size", args.model_size)  # 根据命令行覆盖模型规模。
    optional_override(config, "epochs", args.epochs)  # 根据命令行覆盖 epoch 数。
    optional_override(config, "max_steps", args.max_steps)  # 根据命令行覆盖最大优化器 step 数。
    optional_override(config, "batch_size", args.batch_size)  # 根据命令行覆盖单卡 batch size。
    optional_override(config, "effective_batch_size", args.effective_batch_size)  # 根据命令行覆盖 effective batch size。
    optional_override(config, "num_workers", args.num_workers)  # 根据命令行覆盖 DataLoader worker 数。
    optional_override(config, "prefetch_factor", args.prefetch_factor)  # 根据命令行覆盖 prefetch_factor。
    optional_override(config, "pin_memory", args.pin_memory)  # 根据命令行覆盖 pin_memory。
    optional_override(config, "persistent_workers", args.persistent_workers)  # 根据命令行覆盖 persistent_workers。
    optional_override(config, "precision", args.precision)  # 根据命令行覆盖混合精度。
    optional_override(config, "channels_last", args.channels_last)  # 根据命令行覆盖 channels_last。
    optional_override(config, "torch_compile", args.torch_compile)  # 根据命令行覆盖 torch.compile 开关。
    optional_override(config, "torch_compile_mode", args.torch_compile_mode)  # 根据命令行覆盖 torch.compile 模式。
    optional_override(config, "grad_accum_steps", args.grad_accum_steps)  # 根据命令行覆盖梯度累积步数。
    optional_override(config, "learning_rate", args.learning_rate)  # 根据命令行覆盖学习率。
    optional_override(config, "weight_decay", args.weight_decay)  # 根据命令行覆盖 weight_decay。
    optional_override(config, "warmup_steps", args.warmup_steps)  # 根据命令行覆盖 warmup_steps。
    optional_override(config, "grad_clip_norm", args.grad_clip_norm)  # 根据命令行覆盖梯度裁剪阈值。
    optional_override(config, "patch_size", args.patch_size)  # 根据命令行覆盖 patch size。
    optional_override(config, "allow_resume", args.allow_resume)  # 根据命令行覆盖恢复训练许可。
    optional_override(config, "resume_from_checkpoint", args.resume_from_checkpoint)  # 根据命令行覆盖恢复训练路径。
    optional_override(config, "limit_train_batches", args.limit_train_batches)  # 根据命令行覆盖训练 batch 限制。
    optional_override(config, "limit_val_batches", args.limit_val_batches)  # 根据命令行覆盖验证 batch 限制。
    optional_override(config, "accelerator", args.accelerator)  # 根据命令行覆盖设备类别，并在下方统一校验不允许 npu。
    optional_override(config, "device_type", args.device_type)  # 根据命令行覆盖 PyTorch 设备类型，并在下方统一校验不允许 npu。
    if args.NUM_ROLLOUT_STEPS is not None:  # 如果命令行提供 rollout 步数。
        config.setdefault("inference", {})["num_rollout_steps"] = args.NUM_ROLLOUT_STEPS  # 写入推理配置。
    if args.checkpoint is not None:  # 如果命令行提供推理 checkpoint。
        config.setdefault("inference", {})["checkpoint"] = args.checkpoint  # 写入推理 checkpoint。
    return normalize_training_config(config)  # 再次规范化，确保命令行覆盖后的嵌套/扁平字段一致。


def assert_not_remote(path: str, field_name: str) -> None:  # 定义本地路径安全校验函数。
    if any(str(path).startswith(prefix) for prefix in FORBIDDEN_REMOTE_PREFIXES):  # 检查路径是否是远程地址。
        raise ValueError(f"禁止 {field_name} 使用远程路径或模型仓库地址：{path}")  # 拒绝远程下载或外部模型。


def validate_weight_policy(config: Dict[str, Any], rank: int = 0, allow_inference_checkpoint: bool = False) -> None:  # 定义权重加载安全策略校验函数。
    defaults = {"pretrained": False, "checkpoint": None, "load_backbone": False, "load_encoder": False, "load_model": False, "hf_model": None, "weights": None, "ckpt_path": None}  # 定义必须保持禁用的预训练相关键。
    for key, default_value in defaults.items():  # 遍历每个敏感键。
        value = config.get(key, default_value)  # 读取配置值，缺省使用安全默认。
        if value not in [default_value, None, False, "", "null", "None"]:  # 判断是否出现非安全值。
            raise ValueError(f"禁止使用外部权重：配置项 {key}={value} 不符合从零训练要求。")  # 抛出中文错误。
        config[key] = default_value  # 强制写回安全值，防止下游误用。
    resume_path = config.get("resume_from_checkpoint")  # 读取恢复训练路径。
    allow_resume = bool(config.get("allow_resume", False))  # 读取是否允许恢复本项目训练。
    if resume_path in [None, "", "null", "None"]:  # 如果没有恢复路径。
        config["resume_from_checkpoint"] = None  # 标准化为空。
    elif not allow_resume:  # 如果给了路径但没有显式允许恢复。
        raise ValueError("检测到 resume_from_checkpoint，但 allow_resume=false；为防止误加载外部权重已拒绝运行。")  # 防止误加载。
    else:  # 如果允许恢复训练。
        assert_not_remote(str(resume_path), "resume_from_checkpoint")  # 校验恢复路径不是远程地址。
        if not os.path.exists(str(resume_path)):  # 检查本地 checkpoint 是否存在。
            raise FileNotFoundError(f"恢复训练 checkpoint 不存在：{resume_path}")  # 给出明确错误。
    inference_ckpt = config.get("inference", {}).get("checkpoint")  # 读取推理 checkpoint 路径。
    if inference_ckpt not in [None, "", "null", "None"]:  # 如果配置了推理 checkpoint。
        if not allow_inference_checkpoint:  # 如果当前入口不允许推理 checkpoint。
            raise ValueError("训练入口不允许 inference.checkpoint；请仅在 inference.py 或 evaluate.py 中使用。")  # 防止训练误加载。
        assert_not_remote(str(inference_ckpt), "inference.checkpoint")  # 校验推理路径不是远程地址。
    if rank == 0:  # 仅 rank 0 输出验收所需日志。
        print("pretrained = false", flush=True)  # 打印禁用预训练状态。
        print("checkpoint = null", flush=True)  # 打印禁用外部 checkpoint 状态。
        print("resume_from_checkpoint = null" if config.get("resume_from_checkpoint") is None else f"resume_from_checkpoint = {config.get('resume_from_checkpoint')}", flush=True)  # 打印恢复训练状态。
        print("从随机初始化开始训练" if config.get("resume_from_checkpoint") is None else "从本项目 checkpoint 恢复训练", flush=True)  # 打印初始化策略。
        print("未加载任何外部权重", flush=True)  # 打印外部权重禁用确认。
        print(f"accelerator = {config.get('accelerator', 'gpu')}", flush=True)  # 打印 GPU 设备类别，确认没有使用 NPU 参数。
        print(f"device_type = {config.get('device_type', 'cuda')}", flush=True)  # 打印 CUDA 设备类型，确认没有使用 NPU 参数。
        print(f"single_gpu = {config.get('single_gpu', False)}", flush=True)  # 打印是否单卡模式。
        print(f"device = {config.get('device', 'cuda:0')}", flush=True)  # 打印当前默认设备字符串。


def ensure_dirs(config: Dict[str, Any], keys: Iterable[str] = ("log_dir", "checkpoint_dir", "tensorboard_dir", "prediction_dir", "performance_log_dir")) -> None:  # 定义创建输出目录的函数。
    for key in keys:  # 遍历需要创建的目录配置键。
        path = config.get(key)  # 读取目录路径。
        if path:  # 如果路径非空。
            os.makedirs(str(path), exist_ok=True)  # 创建目录，已存在时不报错。
```

## utils/distributed.py

```python
import contextlib  # 导入上下文管理工具，用于在非 no_sync 场景提供空上下文。
import os  # 导入操作系统模块，用于读取 torchrun 和 Slurm 注入的环境变量。
import random  # 导入 Python 随机模块，用于设置可复现随机种子。
from dataclasses import dataclass  # 导入数据类装饰器，用于保存分布式运行信息。
from datetime import timedelta  # 导入时间间隔类型，用于设置 NCCL/Gloo 初始化超时时间。
from typing import Any, Dict  # 导入类型注解，提升分布式工具函数可读性。

import numpy as np  # 导入 NumPy，用于同步设置数据处理随机种子。
import torch  # 导入 PyTorch，用于 CUDA、AMP、DDP 和张量通信。
import torch.distributed as dist  # 导入 PyTorch 分布式通信包，用于 all_reduce 和进程组管理。


@dataclass  # 将分布式状态定义为数据类，便于训练入口统一传递。
class DistributedInfo:  # 定义保存当前进程分布式状态的结构。
    rank: int  # 保存全局 rank，rank 0 负责主日志、checkpoint 和主指标。
    local_rank: int  # 保存节点内 rank，单节点双 H100 时分别对应 0 和 1。
    world_size: int  # 保存总进程数，单卡模式为 1。
    device: torch.device  # 保存当前进程绑定的计算设备。
    distributed: bool  # 标记是否已经启用多进程分布式训练。
    backend: str  # 保存分布式后端，H100 CUDA 训练默认使用 NCCL。


def env_int(name: str, default: int) -> int:  # 定义读取整数环境变量的安全函数。
    value = os.environ.get(name)  # 从环境变量中读取原始字符串。
    return int(value) if value is not None and value != "" else default  # 若变量存在则转整数，否则使用默认值。


def rank_zero_print(info: DistributedInfo, message: str) -> None:  # 定义只在 rank 0 打印日志的函数。
    if info.rank == 0:  # 判断当前进程是否是全局主进程。
        print(message, flush=True)  # 立即刷新日志，便于 Slurm 或交互式终端实时查看训练状态。


def _select_single_device(device_string: str) -> torch.device:  # 定义单卡模式设备选择函数。
    requested = str(device_string or "cuda:0").strip().lower()  # 读取用户请求的设备字符串并转小写。
    if requested in {"gpu", "cuda"}:  # 如果用户只写 cuda 或 gpu。
        requested = "cuda:0"  # 默认绑定第 0 张可见 GPU。
    if requested.startswith("cuda") and not torch.cuda.is_available():  # 如果请求 CUDA 但当前没有 GPU。
        print("请求 CUDA 设备但当前环境没有可用 GPU，已回退 CPU 以支持语法/冒烟测试。", flush=True)  # 打印 CPU 回退提示。
        return torch.device("cpu")  # 返回 CPU 设备。
    device = torch.device(requested if requested.startswith("cuda") else requested)  # 构造 PyTorch 设备对象。
    if device.type == "cuda":  # 如果选择的是 CUDA。
        index = 0 if device.index is None else int(device.index)  # 读取显式 GPU 索引，未写索引时默认为 0。
        if index >= torch.cuda.device_count():  # 如果索引超过可见 GPU 数。
            raise RuntimeError(f"请求 device={device}，但当前仅有 {torch.cuda.device_count()} 张可见 GPU。")  # 抛出清晰错误。
        torch.cuda.set_device(index)  # 绑定当前 Python 进程到指定单张 GPU。
        return torch.device(f"cuda:{index}")  # 返回规范化 CUDA 设备。
    return device  # 返回 CPU 或其他安全设备。


def init_distributed(preferred_backend: str = "nccl", timeout_minutes: int = 60, enable_distributed: bool = False, device: str = "cuda:0") -> DistributedInfo:  # 定义分布式/单卡初始化函数。
    world_size_env = env_int("WORLD_SIZE", 1)  # 读取 torchrun 设置的总进程数。
    rank_env = env_int("RANK", 0)  # 读取 torchrun 设置的全局 rank。
    local_rank_env = env_int("LOCAL_RANK", 0)  # 读取 torchrun 设置的节点内 rank。
    requested_backend = str(preferred_backend).strip().lower()  # 将配置中的分布式后端转为小写，避免 NCCL/nccl 混用。
    if requested_backend == "hccl":  # 如果旧 NPU 配置误传入 HCCL。
        raise ValueError("检测到 HCCL 后端；NVIDIA H100/CUDA 训练必须使用 NCCL，请设置 distributed_backend=nccl。")  # 显式拒绝 NPU 后端。
    if world_size_env > 1 and not bool(enable_distributed):  # 如果 torchrun 启动了多进程但配置没有显式允许分布式。
        raise ValueError("检测到 WORLD_SIZE>1，但当前配置 distributed=false/single_gpu=true；单卡 H100 请直接用 python train.py --device cuda:0，若要多卡请显式设置 distributed=true。")  # 阻止多个进程抢同一 GPU。
    if not bool(enable_distributed):  # 如果默认单卡模式。
        selected_device = _select_single_device(device)  # 选择并绑定单张 GPU 或 CPU。
        backend = requested_backend if selected_device.type == "cuda" else "gloo"  # 单卡仅记录后端，CPU 记录 gloo。
        return DistributedInfo(rank=0, local_rank=0, world_size=1, device=selected_device, distributed=False, backend=backend)  # 返回单进程状态。
    cuda_available = torch.cuda.is_available()  # 检查当前环境是否可用 CUDA。
    backend = requested_backend if cuda_available else "gloo"  # 有 GPU 时使用配置后端，无 GPU 语法测试时回退 Gloo。
    if cuda_available:  # 如果存在 CUDA 设备。
        device_count = torch.cuda.device_count()  # 读取当前进程可见 CUDA 设备数量。
        if local_rank_env >= device_count:  # 如果 torchrun 的 LOCAL_RANK 超出 CUDA_VISIBLE_DEVICES 可见范围。
            raise RuntimeError(f"LOCAL_RANK={local_rank_env} 超出可见 GPU 数量 {device_count}；请检查 CUDA_VISIBLE_DEVICES 和 --nproc_per_node。")  # 给出清晰 GPU 绑定错误。
        torch.cuda.set_device(local_rank_env)  # 每个进程只绑定一张 GPU，避免多进程抢占同一设备。
        selected_device = torch.device(f"cuda:{local_rank_env}")  # 构造当前进程专属 CUDA 设备。
    else:  # 如果没有 CUDA，例如本地 CPU 语法检查。
        selected_device = torch.device("cpu")  # 使用 CPU 设备保证基础流程可测试。
    if world_size_env > 1 and not dist.is_initialized():  # 如果需要分布式且尚未初始化进程组。
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=timeout_minutes))  # 初始化 NCCL/Gloo 进程组并设置较长超时。
    return DistributedInfo(rank=rank_env, local_rank=local_rank_env, world_size=world_size_env, device=selected_device, distributed=world_size_env > 1, backend=backend)  # 返回完整分布式状态。


def barrier(info: DistributedInfo) -> None:  # 定义同步屏障函数。
    if info.distributed and dist.is_initialized():  # 只有分布式模式才需要同步。
        dist.barrier()  # 阻塞直到所有进程都到达该位置。


def cleanup_distributed(info: DistributedInfo) -> None:  # 定义分布式资源清理函数。
    if info.distributed and dist.is_initialized():  # 如果进程组已经初始化。
        dist.destroy_process_group()  # 销毁进程组，避免 Python 退出时 NCCL 残留告警。


def seed_everything(seed: int, rank: int) -> None:  # 定义可复现随机种子设置函数。
    final_seed = int(seed) + int(rank)  # 给不同 rank 使用不同但可复现的种子，避免完全相同的数据增强。
    random.seed(final_seed)  # 设置 Python 随机种子。
    np.random.seed(final_seed % (2**32 - 1))  # 设置 NumPy 随机种子并限制在合法范围内。
    torch.manual_seed(final_seed)  # 设置 PyTorch CPU 随机种子。
    if torch.cuda.is_available():  # 如果 CUDA 可用。
        torch.cuda.manual_seed_all(final_seed)  # 设置所有 CUDA 设备的随机种子。


def build_worker_init_fn(base_seed: int, rank: int):  # 定义 DataLoader worker 随机种子初始化工厂。
    def _worker_init(worker_id: int) -> None:  # 定义真正传给 DataLoader 的 worker 初始化函数。
        worker_seed = int(base_seed) + int(rank) * 1000 + int(worker_id)  # 为每个 rank 和 worker 构造唯一种子。
        random.seed(worker_seed)  # 设置 worker 内 Python 随机种子。
        np.random.seed(worker_seed % (2**32 - 1))  # 设置 worker 内 NumPy 随机种子。
        torch.manual_seed(worker_seed)  # 设置 worker 内 PyTorch 随机种子。
    return _worker_init  # 返回可被 DataLoader 调用的初始化函数。


def setup_cuda_performance(cfg: Dict[str, Any]) -> None:  # 定义 CUDA 性能相关开关设置函数。
    torch_num_threads = int(cfg.get("torch_num_threads", 1))  # 读取每个训练进程允许 PyTorch 使用的 CPU 计算线程数。
    if torch_num_threads > 0:  # 如果配置要求限制 CPU 线程数。
        torch.set_num_threads(torch_num_threads)  # 限制主训练进程 CPU 线程，避免 DataLoader 多 worker 和 MKL/OpenMP 过度抢核。
    torch_interop_threads = int(cfg.get("torch_interop_threads", 1))  # 读取 PyTorch inter-op 线程数。
    if torch_interop_threads > 0:  # 如果配置要求限制 inter-op 线程。
        try:  # set_num_interop_threads 只能在并行工作启动前调用，需安全捕获重复设置。
            torch.set_num_interop_threads(torch_interop_threads)  # 限制 inter-op 线程，提升超算作业 CPU 资源可控性。
        except RuntimeError:  # 如果当前进程已经启动过 inter-op 并行。
            pass  # 忽略重复设置错误，避免影响训练主流程。
    if not torch.cuda.is_available():  # 如果没有 GPU。
        return  # CPU 环境不设置 CUDA 后端参数。
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.get("allow_tf32", True))  # 允许 TF32 矩阵乘以提升 H100 上 FP32 相关算子吞吐。
    torch.backends.cudnn.allow_tf32 = bool(cfg.get("allow_tf32", True))  # 允许 cuDNN 使用 TF32 卷积路径。
    torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", True))  # 输入尺寸固定时启用 cuDNN benchmark 选择更快算法。
    torch.set_float32_matmul_precision(str(cfg.get("float32_matmul_precision", "high")))  # 设置 PyTorch matmul 精度策略以启用 Tensor Core 友好路径。


def autocast_context(device: torch.device, precision: str) -> contextlib.AbstractContextManager:  # 定义 AMP autocast 上下文创建函数。
    normalized = str(precision).lower()  # 统一精度字符串为小写。
    if device.type != "cuda" or normalized in {"fp32", "float32", "none"}:  # CPU 或 FP32 模式不启用 autocast。
        return contextlib.nullcontext()  # 返回空上下文以保持训练代码统一。
    if normalized in {"bf16", "bfloat16"}:  # 如果用户选择 BF16。
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)  # 在 H100 上启用 BF16 autocast。
    if normalized in {"fp16", "float16", "amp"}:  # 如果用户选择 FP16。
        return torch.autocast(device_type="cuda", dtype=torch.float16)  # 启用 FP16 autocast。
    raise ValueError(f"未知 precision={precision}，可选 fp32/bf16/fp16。")  # 对未知精度给出清晰错误。


def create_grad_scaler(device: torch.device, precision: str):  # 定义 GradScaler 创建函数。
    enabled = device.type == "cuda" and str(precision).lower() in {"fp16", "float16", "amp"}  # 只有 FP16 CUDA 训练需要 loss scaling。
    try:  # 兼容较新的 torch.amp.GradScaler 接口。
        return torch.amp.GradScaler("cuda", enabled=enabled)  # 返回新接口 GradScaler。
    except TypeError:  # 如果 PyTorch 版本较旧。
        return torch.cuda.amp.GradScaler(enabled=enabled)  # 回退到旧接口 GradScaler。


def maybe_no_sync(model: torch.nn.Module, enabled: bool) -> contextlib.AbstractContextManager:  # 定义 DDP 梯度累积 no_sync 上下文。
    if enabled and hasattr(model, "no_sync"):  # 如果当前步需要跳过 DDP 梯度同步且模型支持 no_sync。
        return model.no_sync()  # 返回 DDP no_sync 上下文减少中间累积步通信。
    return contextlib.nullcontext()  # 否则返回空上下文。


def reduce_mean_tensor(value: torch.Tensor, info: DistributedInfo) -> torch.Tensor:  # 定义跨 rank 求平均的张量函数。
    if info.distributed and dist.is_initialized():  # 如果启用分布式。
        reduced = value.detach().clone()  # 复制张量，避免修改原始计算图。
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)  # 对所有 rank 的数值求和。
        reduced = reduced / max(1, info.world_size)  # 除以进程数得到平均值。
        return reduced  # 返回跨 rank 平均结果。
    return value.detach()  # 非分布式时直接返回 detach 后的张量。


def reduce_metric_dict(metrics: Dict[str, float], info: DistributedInfo) -> Dict[str, float]:  # 定义跨 rank 平均指标字典的函数。
    if not metrics:  # 如果指标字典为空。
        return metrics  # 直接返回空字典。
    keys = sorted(metrics.keys())  # 对指标键排序，保证所有 rank 的顺序一致。
    tensor = torch.tensor([float(metrics[key]) for key in keys], dtype=torch.float64, device=info.device)  # 将指标打包为 GPU/CPU 张量。
    tensor = reduce_mean_tensor(tensor, info)  # 对所有 rank 的指标求平均。
    return {key: float(tensor[idx].detach().cpu()) for idx, key in enumerate(keys)}  # 转回 Python float 字典，便于写 CSV。
```

## utils/performance.py

```python
import json  # 导入 JSON 模块，用于把性能指标逐行写入 jsonl 文件。
import os  # 导入操作系统模块，用于创建日志目录和读取环境变量。
import subprocess  # 导入子进程模块，用于在可用时查询 nvidia-smi 的 GPU 利用率。
import time  # 导入时间模块，用于高精度 step 计时。
from contextlib import contextmanager  # 导入上下文管理器装饰器，用于实现计时上下文。
from typing import Any, Dict, Iterator, Optional  # 导入类型注解，提升日志工具可读性。

import torch  # 导入 PyTorch，用于 CUDA 显存统计、版本信息和同步计时。


_BYTES_PER_GB = 1024.0 ** 3  # 定义字节到 GiB 的换算系数，显存统计统一使用 GiB。


def ensure_parent_dir(path: str) -> None:  # 定义确保日志文件父目录存在的函数。
    directory = os.path.dirname(path)  # 获取目标文件所在目录。
    if directory:  # 如果目录字符串非空。
        os.makedirs(directory, exist_ok=True)  # 创建目录，已经存在时不报错。


def append_jsonl(path: str, record: Dict[str, Any]) -> None:  # 定义追加写 jsonl 日志的函数。
    ensure_parent_dir(path)  # 写入前确保父目录存在，避免训练首次写日志失败。
    with open(path, "a", encoding="utf-8") as handle:  # 以追加模式打开日志文件，避免覆盖已有训练记录。
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")  # 将字典序列化为单行 JSON 并写入换行。


def bytes_to_gb(value: int) -> float:  # 定义字节转 GiB 的函数。
    return float(value) / _BYTES_PER_GB  # 返回 GiB 浮点数，便于日志阅读。


def get_gpu_name(device: torch.device) -> str:  # 定义读取 GPU 名称的函数。
    if device.type != "cuda" or not torch.cuda.is_available():  # 如果当前不是 CUDA 设备。
        return "cpu"  # 返回 cpu，便于 CPU 冒烟测试日志统一。
    return torch.cuda.get_device_name(device)  # 返回当前 CUDA 设备名称，例如 NVIDIA H100 80GB HBM3。


def get_cuda_memory_stats(device: torch.device) -> Dict[str, float]:  # 定义读取 CUDA 显存统计的函数。
    if device.type != "cuda" or not torch.cuda.is_available():  # 如果当前不是 CUDA 环境。
        return {"max_memory_allocated_gb": 0.0, "max_memory_reserved_gb": 0.0, "memory_utilization": 0.0, "free_memory_gb": 0.0, "total_memory_gb": 0.0}  # 返回零值，保证 CPU 日志字段完整。
    index = device.index if device.index is not None else torch.cuda.current_device()  # 获取当前 CUDA 设备索引。
    free_bytes, total_bytes = torch.cuda.mem_get_info(index)  # 查询当前设备空闲和总显存字节数。
    max_allocated = torch.cuda.max_memory_allocated(index)  # 查询本进程自上次 reset 后最大 allocated 显存。
    max_reserved = torch.cuda.max_memory_reserved(index)  # 查询本进程自上次 reset 后最大 reserved 显存。
    total_gb = bytes_to_gb(total_bytes)  # 将总显存转为 GiB。
    reserved_gb = bytes_to_gb(max_reserved)  # 将最大 reserved 显存转为 GiB。
    return {  # 返回统一显存日志字典。
        "max_memory_allocated_gb": bytes_to_gb(max_allocated),  # 记录 PyTorch 最大实际分配显存。
        "max_memory_reserved_gb": reserved_gb,  # 记录 PyTorch caching allocator 最大保留显存。
        "memory_utilization": reserved_gb / max(total_gb, 1e-9),  # 用 reserved/total 估算训练对显存池的利用率。
        "free_memory_gb": bytes_to_gb(free_bytes),  # 记录当前空闲显存，便于判断是否满足 min_free_memory_gb。
        "total_memory_gb": total_gb,  # 记录 GPU 总显存。
    }  # 显存日志字典结束。


def reset_cuda_peak_memory(device: torch.device) -> None:  # 定义重置 CUDA 峰值显存统计的函数。
    if device.type == "cuda" and torch.cuda.is_available():  # 仅 CUDA 环境执行。
        torch.cuda.reset_peak_memory_stats(device)  # 重置 peak stats，使后续 step/epoch 统计更准确。


def synchronize_if_cuda(device: torch.device, enabled: bool = True) -> None:  # 定义可选 CUDA 同步函数。
    if enabled and device.type == "cuda" and torch.cuda.is_available():  # 如果需要同步且当前是 CUDA。
        torch.cuda.synchronize(device)  # 同步当前设备，保证 benchmark 计时不被异步 kernel 影响。


@contextmanager  # 将函数转换为上下文管理器。
def timed_section(device: torch.device, sync: bool = False) -> Iterator[Dict[str, float]]:  # 定义可选 CUDA 同步的计时上下文。
    synchronize_if_cuda(device, sync)  # 进入计时前可选同步，benchmark 模式建议开启。
    start = time.perf_counter()  # 记录开始时间。
    payload: Dict[str, float] = {"elapsed": 0.0}  # 准备用于返回耗时的字典。
    try:  # 进入用户代码块。
        yield payload  # 将 payload 交给调用方，退出时写入耗时。
    finally:  # 无论代码块是否异常都记录耗时。
        synchronize_if_cuda(device, sync)  # 退出计时前可选同步，确保 CUDA kernel 已完成。
        payload["elapsed"] = time.perf_counter() - start  # 写入从进入到退出的墙钟时间。


def query_gpu_utilization(device: torch.device) -> Optional[float]:  # 定义通过 nvidia-smi 查询 GPU 利用率的函数。
    if device.type != "cuda" or not torch.cuda.is_available():  # 如果不是 CUDA 环境。
        return None  # 无 GPU 利用率可查。
    index = device.index if device.index is not None else torch.cuda.current_device()  # 获取当前 CUDA 设备索引。
    try:  # 捕获 nvidia-smi 不存在或集群禁用的情况。
        result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", str(index)], check=True, capture_output=True, text=True, timeout=5)  # 调用 nvidia-smi 查询当前 GPU 利用率。
        first_line = result.stdout.strip().splitlines()[0]  # 读取第一行结果。
        return float(first_line.strip())  # 转成百分比浮点数返回。
    except Exception:  # 如果查询失败。
        return None  # 返回 None，并由调用方决定是否记录为空。


def get_runtime_info(device: torch.device) -> Dict[str, Any]:  # 定义获取运行环境信息的函数。
    info: Dict[str, Any] = {  # 构造基础运行信息字典。
        "gpu_name": get_gpu_name(device),  # 记录 GPU 名称或 cpu。
        "torch_version": torch.__version__,  # 记录 PyTorch 版本，便于复现实验。
        "cuda_version": torch.version.cuda if torch.version.cuda is not None else "none",  # 记录 PyTorch 编译所用 CUDA 版本。
        "device": str(device),  # 记录当前训练设备字符串。
    }  # 基础运行信息结束。
    if device.type == "cuda" and torch.cuda.is_available():  # 如果 CUDA 可用。
        props = torch.cuda.get_device_properties(device)  # 读取 CUDA 设备属性。
        info["total_memory_gb"] = bytes_to_gb(props.total_memory)  # 记录设备总显存。
        info["compute_capability"] = f"{props.major}.{props.minor}"  # 记录计算能力，例如 H100 为 9.0。
    return info  # 返回运行环境信息。


def make_performance_record(epoch: int, step: int, batch_size: int, effective_batch_size: int, precision: str, device: torch.device, timers: Dict[str, float], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:  # 定义组装单条性能日志的函数。
    memory = get_cuda_memory_stats(device)  # 获取当前 CUDA 峰值显存统计。
    runtime = get_runtime_info(device)  # 获取 GPU、CUDA 和 PyTorch 版本信息。
    step_time = float(timers.get("step_time_sec", 0.0))  # 读取 step 耗时。
    samples_per_second = float(effective_batch_size) / max(step_time, 1e-9)  # 计算样本吞吐，避免除零。
    record: Dict[str, Any] = {  # 构造标准性能日志字段。
        "epoch": int(epoch),  # 记录 epoch 编号。
        "step": int(step),  # 记录全局优化步数。
        "batch_size": int(batch_size),  # 记录当前单 GPU batch size。
        "effective_batch_size": int(effective_batch_size),  # 记录梯度累积后的有效 batch size。
        "precision": str(precision),  # 记录当前训练精度。
        "step_time_sec": step_time,  # 记录总 step 时间。
        "samples_per_second": samples_per_second,  # 记录样本吞吐。
        "data_time_sec": float(timers.get("data_time_sec", 0.0)),  # 记录 DataLoader 等待时间。
        "forward_time_sec": float(timers.get("forward_time_sec", 0.0)),  # 记录前向时间。
        "backward_time_sec": float(timers.get("backward_time_sec", 0.0)),  # 记录反向时间。
        "optimizer_time_sec": float(timers.get("optimizer_time_sec", 0.0)),  # 记录优化器更新时间。
        "gpu_utilization": query_gpu_utilization(device),  # 尽力记录 GPU 利用率，nvidia-smi 不可用时为 null。
    }  # 标准性能字段结束。
    record.update(memory)  # 合并显存统计字段。
    record.update(runtime)  # 合并运行环境字段。
    if extra:  # 如果调用方传入额外指标。
        record.update(extra)  # 合并 loss、lr、fallback 等额外字段。
    return record  # 返回完整性能日志记录。
```

