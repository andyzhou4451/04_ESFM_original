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
