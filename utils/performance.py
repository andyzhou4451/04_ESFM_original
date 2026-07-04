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
