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
