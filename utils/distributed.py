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
