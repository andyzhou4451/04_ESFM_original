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
