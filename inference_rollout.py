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
