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
