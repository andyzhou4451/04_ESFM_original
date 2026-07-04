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
