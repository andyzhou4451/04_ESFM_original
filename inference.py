import os  # 导入操作系统模块，用于创建输出路径和拼接文件名。
from typing import Dict  # 导入类型注解，用于描述 batch 字典。

import torch  # 导入 PyTorch，用于模型推理和保存结果。
from torch.utils.data import DataLoader  # 导入 DataLoader，用于批量读取测试数据。

from src.datamodules.esfm_public02 import Public02ESFMDataset  # 导入 public02 测试数据集。
from src.metrics import compute_metrics  # 导入评估指标函数。
from src.models.esfm_xichen import ESFMXichenModel  # 导入 ESFM-XiChen 模型。
from utils.checkpoint import load_checkpoint  # 导入本项目 checkpoint 加载函数。
from utils.config import build_arg_parser, ensure_dirs, load_all_configs, validate_weight_policy  # 导入配置解析和权重安全校验函数。
from utils.distributed import autocast_context, seed_everything, setup_cuda_performance  # 导入 AMP、随机种子和 CUDA 性能设置工具。


def move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:  # 定义将 batch 移动到推理设备的函数。
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}  # 对张量执行 non_blocking 传输。


def build_loader(dataset: Public02ESFMDataset, cfg: Dict[str, object]) -> DataLoader:  # 定义推理 DataLoader 构建函数。
    num_workers = int(cfg.get("num_workers", 4))  # 读取推理 DataLoader worker 数。
    pin_memory = bool(cfg.get("pin_memory", True)) and torch.cuda.is_available()  # CUDA 推理时启用锁页内存。
    kwargs = {"batch_size": int(cfg.get("batch_size", 1)), "shuffle": False, "num_workers": num_workers, "pin_memory": pin_memory, "persistent_workers": bool(cfg.get("persistent_workers", True)) and num_workers > 0}  # 组装 DataLoader 参数。
    if num_workers > 0:  # 如果使用多 worker。
        kwargs["prefetch_factor"] = int(cfg.get("prefetch_factor", 4))  # 设置预取 batch 数。
    return DataLoader(dataset, **kwargs)  # 创建并返回 DataLoader。


def main() -> None:  # 定义单步推理主函数。
    parser = build_arg_parser()  # 构建命令行解析器。
    args = parser.parse_args()  # 解析命令行参数。
    cfg = load_all_configs(args)  # 读取并合并配置。
    validate_weight_policy(cfg, rank=0, allow_inference_checkpoint=True)  # 校验不加载外部预训练权重，但允许本项目推理 checkpoint。
    ensure_dirs(cfg)  # 创建预测输出目录和日志目录。
    setup_cuda_performance(cfg)  # 设置 CUDA TF32 等性能开关。
    seed_everything(int(cfg.get("seed", 1024)), 0)  # 设置推理随机种子。
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 选择单卡 CUDA 推理设备，无 CUDA 时回退 CPU 冒烟。
    dataset_cfg = {**cfg.get("dataset", {}), **cfg}  # 合并数据集配置和主配置。
    test_set = Public02ESFMDataset(dataset_cfg, split="test")  # 创建测试数据集。
    loader = build_loader(test_set, cfg)  # 创建测试 DataLoader。
    model = ESFMXichenModel(dataset_cfg).to(device)  # 创建模型结构并移动到设备。
    ckpt_path = cfg.get("inference", {}).get("checkpoint")  # 读取显式推理 checkpoint 路径。
    if ckpt_path:  # 如果用户提供本项目 checkpoint。
        load_checkpoint(str(ckpt_path), model, optimizer=None, scaler=None, strict=True)  # 加载本项目从零训练得到的权重。
        print(f"已加载本项目推理 checkpoint：{ckpt_path}", flush=True)  # 打印 checkpoint 加载信息。
    else:  # 如果没有提供 checkpoint。
        print("未提供 inference.checkpoint，将使用随机初始化模型执行冒烟推理。", flush=True)  # 打印随机权重推理提示。
    model.eval()  # 切换模型到评估模式。
    output_dir = str(cfg.get("prediction_dir", "logs/predictions"))  # 读取预测输出目录。
    os.makedirs(output_dir, exist_ok=True)  # 创建预测输出目录。
    precision = str(cfg.get("precision", "bf16"))  # 读取推理 AMP 精度。
    with torch.no_grad():  # 禁用梯度计算以节省显存。
        for sample_index, batch in enumerate(loader):  # 遍历测试 batch。
            batch = move_batch(batch, device)  # 将 batch 移动到设备。
            with autocast_context(device, precision):  # 使用 BF16/FP16 autocast 加速推理。
                pred = model(batch)  # 执行单步预报，输出仍处于训练归一化尺度。
            pred_physical = test_set.target_normalizer.denormalize_tensor(pred.detach())  # 将预测反归一化到物理量尺度，便于 RMSE/MAE 解读。
            target_physical = test_set.target_normalizer.denormalize_tensor(batch["y"].detach())  # 将目标反归一化到物理量尺度。
            metrics = compute_metrics(pred_physical, target_physical, batch["y_mask"], dataset_cfg["target_vars"])  # 使用物理量尺度计算该 batch 指标。
            save_path = os.path.join(output_dir, f"single_step_{sample_index:05d}.pt")  # 构造单步推理结果路径。
            torch.save({"pred": pred.detach().cpu(), "pred_physical": pred_physical.cpu(), "target": batch["y"].detach().cpu(), "target_physical": target_physical.cpu(), "mask": batch["y_mask"].detach().cpu(), "metrics": metrics}, save_path)  # 保存归一化结果、物理量结果、目标、mask 和指标。
            print(f"sample={sample_index} rmse={metrics['rmse']:.6f} mae={metrics['mae']:.6f} saved={save_path}", flush=True)  # 打印当前样本指标和保存路径。
            if bool(cfg.get("debug", False)):  # 如果 debug 模式。
                break  # 只处理一个 batch。


if __name__ == "__main__":  # 判断脚本入口。
    main()  # 执行单步推理。
