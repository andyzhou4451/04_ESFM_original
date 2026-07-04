#!/usr/bin/env python  # 使用当前环境中的 Python 解释器运行 smoke test。
import argparse  # 导入命令行解析模块，用于读取配置、设备和最大 step。
import os  # 导入操作系统模块，用于创建 mock 数据目录和拼接路径。
import subprocess  # 导入子进程模块，用于调用 train.py 执行真实冒烟训练。
import sys  # 导入系统模块，用于获取当前 Python 解释器路径。
from datetime import datetime, timedelta  # 导入时间模块，用于生成 ERA5 mock 时次。
from pathlib import Path  # 导入 Path，用于稳定定位项目根目录。
from typing import Any, Dict, List  # 导入类型注解，提升脚本可读性。

import numpy as np  # 导入 NumPy，用于生成 mock ERA5 npy 文件和 mean/std npz 文件。
import yaml  # 导入 YAML 模块，用于读取和写出临时 dataset 配置。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 计算项目根目录。


TARGET_VARS = [f"t-{level}" for level in [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]] + [f"q-{level}" for level in [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]]  # 定义 t/q 13 层 mock 变量列表。


def parse_bool(value: Any) -> bool:  # 定义命令行布尔解析函数。
    if isinstance(value, bool):  # 如果输入已经是 bool。
        return value  # 直接返回。
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}  # 支持常见真值写法。


def build_parser() -> argparse.ArgumentParser:  # 定义命令行解析器。
    parser = argparse.ArgumentParser(description="单卡 H100 配置 smoke test，支持真实数据或自动 mock ERA5。", allow_abbrev=False)  # 创建严格解析器。
    parser.add_argument("--config", type=str, default="configs/train_h100_80gb_single_gpu.yaml", help="待测试的单卡 H100 配置。")  # 主配置路径。
    parser.add_argument("--dataset_config_path", type=str, default="dataset_config_public02.yaml", help="数据配置路径。")  # 数据配置路径。
    parser.add_argument("--loss_config_path", type=str, default="loss_config_public02.yaml", help="loss 配置路径。")  # loss 配置路径。
    parser.add_argument("--mask_config_path", type=str, default="masking_config_public02.yaml", help="masking 配置路径。")  # masking 配置路径。
    parser.add_argument("--device", type=str, default="cuda:0", help="smoke test 设备。")  # 设备参数。
    parser.add_argument("--max_steps", type=int, default=5, help="最多训练的优化器 step 数。")  # 最大 step。
    parser.add_argument("--mock_data", type=parse_bool, default=None, help="是否强制生成 mock ERA5 数据；默认在真实 ERA5 不存在时自动生成。")  # mock 数据开关。
    parser.add_argument("--output_dir", type=str, default="outputs/smoke_test", help="smoke test 输出目录。")  # 输出目录。
    return parser  # 返回解析器。


def load_yaml(path: str) -> Dict[str, Any]:  # 定义读取 YAML 的函数。
    with open(path, "r", encoding="utf-8") as handle:  # 打开 YAML 文件。
        data = yaml.safe_load(handle)  # 解析 YAML。
    return data if isinstance(data, dict) else {}  # 返回字典或空字典。


def write_yaml(path: str, data: Dict[str, Any]) -> None:  # 定义写 YAML 的函数。
    os.makedirs(os.path.dirname(path), exist_ok=True)  # 创建输出目录。
    with open(path, "w", encoding="utf-8") as handle:  # 打开输出 YAML。
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)  # 保存 YAML。


def write_mock_time(root: str, timestamp: datetime, offset: float) -> None:  # 定义写入单个 mock ERA5 时次的函数。
    date_dir = os.path.join(root, f"{timestamp.year:04d}", timestamp.strftime("%Y-%m-%d"))  # 构造年/日期嵌套目录。
    os.makedirs(date_dir, exist_ok=True)  # 创建日期目录。
    for channel_index, name in enumerate(TARGET_VARS):  # 遍历每个变量通道。
        variable, level = name.split("-")  # 拆分变量名和 pressure level。
        array = np.full((181, 360), offset + channel_index * 0.001, dtype=np.float32)  # 构造稳定且非零的 mock 变量场。
        path = os.path.join(date_dir, f"{timestamp.strftime('%H:%M:%S')}-{variable}-{level}.npy")  # 构造符合 ERA5 读取器要求的文件名。
        np.save(path, array)  # 保存 npy 文件。


def create_mock_era5(output_dir: str) -> str:  # 定义创建最小 mock ERA5 数据集的函数。
    root = os.path.join(output_dir, "mock_era5")  # 构造 mock ERA5 根目录。
    train_t0 = datetime(2010, 1, 1, 0, 0, 0)  # 定义训练输入时刻。
    val_t0 = datetime(2022, 1, 1, 0, 0, 0)  # 定义验证输入时刻。
    for base_time, base_offset in [(train_t0, 1.0), (train_t0 + timedelta(hours=6), 2.0), (val_t0, 3.0), (val_t0 + timedelta(hours=6), 4.0)]:  # 遍历输入和目标时刻。
        write_mock_time(root, base_time, base_offset)  # 写入该时刻全部 t/q 变量。
    scale_dir = os.path.join(root, "normalized_mean_std")  # 构造归一化统计目录。
    os.makedirs(scale_dir, exist_ok=True)  # 创建统计目录。
    np.savez(os.path.join(scale_dir, "normalize_mean.npz"), **{name: np.array([0.0], dtype=np.float32) for name in TARGET_VARS})  # 写入 mean=0。
    np.savez(os.path.join(scale_dir, "normalize_std.npz"), **{name: np.array([1.0], dtype=np.float32) for name in TARGET_VARS})  # 写入 std=1。
    return root  # 返回 mock ERA5 根目录。


def build_dataset_config(args: argparse.Namespace) -> str:  # 定义构造 smoke test dataset 配置的函数。
    dataset_cfg = load_yaml(args.dataset_config_path)  # 读取原始 dataset 配置。
    era5_dir = dataset_cfg.get("paths", {}).get("era5_dir", "")  # 读取真实 ERA5 路径。
    use_mock = (not os.path.isdir(str(era5_dir))) if args.mock_data is None else bool(args.mock_data)  # 如果真实 ERA5 不存在则自动 mock。
    if use_mock:  # 如果需要 mock 数据。
        mock_root = create_mock_era5(args.output_dir)  # 创建 mock ERA5 数据。
        dataset_cfg.setdefault("paths", {})["era5_dir"] = mock_root  # 将 ERA5 路径改为 mock 根目录。
        dataset_cfg.setdefault("paths", {})["era5_lr_dir"] = mock_root  # 将 ERA5 LR 路径也指向 mock。
        dataset_cfg.setdefault("paths", {})["scale_dir"] = os.path.join(mock_root, "normalized_mean_std")  # 将 scale_dir 指向 mock 统计目录。
        dataset_cfg.setdefault("paths", {})["obs_dir"] = os.path.join(args.output_dir, "mock_obs")  # 将 obs_dir 指向空 mock 目录。
        os.makedirs(dataset_cfg["paths"]["obs_dir"], exist_ok=True)  # 创建空观测目录，避免路径不存在。
        dataset_cfg["era5_index_path"] = os.path.join(args.output_dir, "mock_era5_index.json")  # 将索引文件写到 smoke 输出目录。
        dataset_cfg["splits"] = {"train": [2010, 2011], "val": [2022, 2023], "test": [2022, 2023]}  # 调整年份划分以匹配 mock 数据。
        dataset_cfg["require_scale"] = True  # mock 数据已写入 mean/std，因此强制检查统计文件。
    temp_path = os.path.join(args.output_dir, "dataset_config_smoke.yaml")  # 构造临时 dataset 配置路径。
    write_yaml(temp_path, dataset_cfg)  # 保存临时 dataset 配置。
    return temp_path  # 返回临时 dataset 配置路径。



def build_main_config(args: argparse.Namespace) -> str:  # 定义构造 smoke test 主配置的函数。
    config = load_yaml(args.config)  # 读取用户传入的主配置。
    config["log_dir"] = os.path.join(args.output_dir, "logs")  # 将 metrics.csv 写到 smoke 输出目录。
    config["performance_log_dir"] = os.path.join(args.output_dir, "logs")  # 将 performance.jsonl 和 epoch_metrics.jsonl 写到 smoke 输出目录。
    config["checkpoint_dir"] = os.path.join(args.output_dir, "checkpoints")  # 将 checkpoint 写到 smoke 输出目录。
    config["tensorboard_dir"] = os.path.join(args.output_dir, "tensorboard")  # 将 TensorBoard 写到 smoke 输出目录。
    config["prediction_dir"] = os.path.join(args.output_dir, "predictions")  # 将预测样例写到 smoke 输出目录。
    config["torch_compile"] = False  # smoke test 默认关闭 compile，避免 CPU 或首轮编译耗时影响冒烟。
    if isinstance(config.get("precision"), dict):  # 如果主配置使用嵌套 precision。
        config["precision"]["compile"] = False  # 同步关闭嵌套 compile 开关。
    temp_config_path = os.path.join(args.output_dir, "config_smoke.yaml")  # 构造临时主配置路径。
    write_yaml(temp_config_path, config)  # 保存临时主配置。
    return temp_config_path  # 返回临时主配置路径。

def main() -> None:  # 定义脚本主函数。
    args = build_parser().parse_args()  # 解析命令行参数。
    os.makedirs(args.output_dir, exist_ok=True)  # 创建 smoke 输出目录。
    dataset_path = build_dataset_config(args)  # 构造真实或 mock dataset 配置。
    config_path = build_main_config(args)  # 构造写入 smoke 输出目录的临时主配置。
    command: List[str] = [sys.executable, "train.py", "--config", config_path, "--dataset_config_path", dataset_path, "--loss_config_path", args.loss_config_path, "--mask_config_path", args.mask_config_path, "--device", args.device, "--debug", "true", "--model_size", "tiny", "--batch_size", "1", "--num_workers", "0", "--torch_compile", "false", "--max_steps", str(args.max_steps), "--limit_train_batches", str(args.max_steps), "--limit_val_batches", "1"]  # 构造单卡 smoke 训练命令。
    result = subprocess.run(command, cwd=str(PROJECT_ROOT), text=True, capture_output=True)  # 执行 smoke train.py。
    with open(os.path.join(args.output_dir, "stdout.txt"), "w", encoding="utf-8") as handle:  # 打开 stdout 输出文件。
        handle.write(result.stdout)  # 保存 stdout。
    with open(os.path.join(args.output_dir, "stderr.txt"), "w", encoding="utf-8") as handle:  # 打开 stderr 输出文件。
        handle.write(result.stderr)  # 保存 stderr。
    if result.returncode != 0:  # 如果 smoke test 失败。
        print(result.stdout, flush=True)  # 打印 stdout 便于终端排查。
        print(result.stderr, flush=True)  # 打印 stderr 便于终端排查。
        raise SystemExit(result.returncode)  # 使用 train.py 返回码退出。
    print(f"smoke test 通过，输出目录：{args.output_dir}", flush=True)  # 打印通过信息。


if __name__ == "__main__":  # 判断是否作为脚本运行。
    main()  # 执行主函数。
