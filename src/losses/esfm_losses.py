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
