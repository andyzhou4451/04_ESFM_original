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
