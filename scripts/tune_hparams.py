#!/usr/bin/env python  # 使用当前环境中的 Python 解释器运行本脚本。
import argparse  # 导入命令行解析模块，用于读取推荐配置和 sweep 控制参数。
import csv  # 导入 CSV 模块，用于保存 hparam sweep 表格。
import json  # 导入 JSON 模块，用于读取 epoch_metrics.jsonl 和保存结果。
import math  # 导入数学模块，用于 log learning-rate 采样。
import os  # 导入操作系统模块，用于创建 trial 目录和拼接路径。
import random  # 导入随机模块，用于 quasi-random trial 采样。
import subprocess  # 导入子进程模块，用于调用 train.py 执行短跑实验。
import sys  # 导入系统模块，用于获取当前 Python 解释器路径和设置导入路径。
from pathlib import Path  # 导入 Path，用于稳定定位项目根目录。
from typing import Any, Dict, List, Optional  # 导入类型注解，提升脚本可维护性。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 计算项目根目录。
sys.path.insert(0, str(PROJECT_ROOT))  # 将项目根目录加入 Python import 路径。

from utils.config import load_config_from_paths, save_yaml  # 导入配置加载和保存工具。


FIELDS = ["trial_id", "learning_rate", "weight_decay", "warmup_steps", "grad_clip_norm", "objective", "val_rmse", "val_global_vector_wind_rmse", "train_loss", "samples_per_second", "stable", "nan_or_inf", "returncode", "error"]  # 定义 hparam sweep CSV 字段。


def parse_bool(value: Any) -> bool:  # 定义命令行布尔解析函数。
    if isinstance(value, bool):  # 如果输入已经是 bool。
        return value  # 直接返回。
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}  # 支持常见真值写法。


def build_parser() -> argparse.ArgumentParser:  # 定义命令行解析器。
    parser = argparse.ArgumentParser(description="Tuning Playbook 风格 LR / weight decay / warmup / grad clip 短跑 sweep。", allow_abbrev=False)  # 创建严格解析器。
    parser.add_argument("--config", type=str, default="outputs/h100_tuning/recommended_config.yaml", help="batch/dataloader sweep 生成的推荐配置。")  # 主配置路径。
    parser.add_argument("--dataset_config_path", type=str, default="dataset_config_public02.yaml", help="数据配置 YAML 路径。")  # 数据配置路径。
    parser.add_argument("--loss_config_path", type=str, default="loss_config_public02.yaml", help="loss 配置 YAML 路径。")  # loss 配置路径。
    parser.add_argument("--mask_config_path", type=str, default="masking_config_public02.yaml", help="masking 配置 YAML 路径。")  # masking 配置路径。
    parser.add_argument("--device", type=str, default="cuda:0", help="单卡短跑使用的设备。")  # 单卡设备。
    parser.add_argument("--output_dir", type=str, default="outputs/h100_tuning", help="hparam sweep 输出目录。")  # 输出目录。
    parser.add_argument("--num_trials", type=int, default=None, help="覆盖 LR sweep trial 数量。")  # trial 数。
    parser.add_argument("--short_run_steps", type=int, default=None, help="覆盖每个 trial 的训练 step 数。")  # 短跑 step。
    parser.add_argument("--dry_run", type=parse_bool, default=False, help="只生成 trial 配置和 mock 结果，不调用 train.py。")  # dry-run 开关。
    parser.add_argument("--seed", type=int, default=1024, help="quasi-random 采样随机种子。")  # 随机种子。
    return parser  # 返回解析器。


def sample_log_uniform(rng: random.Random, low: float, high: float) -> float:  # 定义 log-uniform 学习率采样函数。
    log_low = math.log10(float(low))  # 计算下界 log10。
    log_high = math.log10(float(high))  # 计算上界 log10。
    return 10 ** rng.uniform(log_low, log_high)  # 在 log 空间均匀采样后还原。


def build_trials(cfg: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:  # 定义构造 hparam trial 的函数。
    tuning = cfg.get("tuning", {}) if isinstance(cfg.get("tuning", {}), dict) else {}  # 读取 tuning 配置块。
    lr_cfg = tuning.get("lr_sweep", {}) if isinstance(tuning.get("lr_sweep", {}), dict) else {}  # 读取 LR sweep 配置。
    wd_cfg = tuning.get("weight_decay_sweep", {}) if isinstance(tuning.get("weight_decay_sweep", {}), dict) else {}  # 读取 weight decay sweep 配置。
    warm_cfg = tuning.get("warmup_sweep", {}) if isinstance(tuning.get("warmup_sweep", {}), dict) else {}  # 读取 warmup sweep 配置。
    clip_cfg = tuning.get("gradient_clip_sweep", {}) if isinstance(tuning.get("gradient_clip_sweep", {}), dict) else {}  # 读取 grad clip sweep 配置。
    num_trials = int(args.num_trials or lr_cfg.get("num_trials", 12))  # 确定 trial 数量。
    min_lr = float(lr_cfg.get("min_lr", 1.0e-6))  # 读取 LR 下界。
    max_lr = float(lr_cfg.get("max_lr", 3.0e-3))  # 读取 LR 上界。
    wd_values = list(wd_cfg.get("values", [0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]))  # 读取 weight decay 候选。
    warmup_values = list(warm_cfg.get("values", [0, 500, 1000, 2000, 4000]))  # 读取 warmup 候选。
    clip_values = list(clip_cfg.get("values", [None, 1.0, 5.0]))  # 读取 grad clip 候选。
    rng = random.Random(int(args.seed))  # 创建可复现随机数发生器。
    trials: List[Dict[str, Any]] = []  # 初始化 trial 列表。
    for trial_id in range(num_trials):  # 生成每个 trial。
        lr = sample_log_uniform(rng, min_lr, max_lr)  # log-uniform 采样学习率。
        wd = float(rng.choice(wd_values))  # 随机选择 weight decay。
        warmup = int(rng.choice(warmup_values))  # 随机选择 warmup steps。
        clip = rng.choice(clip_values)  # 随机选择 grad clip 候选。
        trial = dict(cfg)  # 复制基础推荐配置。
        trial["learning_rate"] = float(lr)  # 写入 trial 学习率。
        trial["weight_decay"] = float(wd)  # 写入 trial weight_decay。
        trial["warmup_steps"] = int(warmup)  # 写入 trial warmup。
        trial["grad_clip_norm"] = 0.0 if clip is None else float(clip)  # null 表示关闭梯度裁剪。
        trial["trial_id"] = int(trial_id)  # 写入 trial 编号。
        trials.append(trial)  # 添加 trial。
    return trials  # 返回 trial 列表。


def read_last_epoch_metrics(path: str) -> Dict[str, Any]:  # 定义读取最后一条 epoch_metrics.jsonl 的函数。
    if not os.path.exists(path):  # 如果文件不存在。
        return {}  # 返回空字典。
    last: Dict[str, Any] = {}  # 初始化最后一条记录。
    with open(path, "r", encoding="utf-8") as handle:  # 打开 jsonl 文件。
        for line in handle:  # 逐行读取。
            if line.strip():  # 跳过空行。
                last = json.loads(line)  # 保存最后一条非空 JSON。
    return last  # 返回最后一条记录。


def run_trial(trial_id: int, trial_cfg: Dict[str, Any], args: argparse.Namespace, short_run_steps: int) -> Dict[str, Any]:  # 定义执行单个 hparam trial 的函数。
    trial_dir = os.path.join(args.output_dir, "hparam_trials", f"trial_{trial_id:03d}")  # 构造 trial 独立目录。
    os.makedirs(trial_dir, exist_ok=True)  # 创建 trial 目录。
    trial_cfg["log_dir"] = os.path.join(trial_dir, "logs")  # 将 metrics.csv 写入 trial 独立日志目录。
    trial_cfg["performance_log_dir"] = os.path.join(trial_dir, "logs")  # 将 performance/epoch jsonl 写入 trial 独立目录。
    trial_cfg["checkpoint_dir"] = os.path.join(trial_dir, "checkpoints")  # 将 checkpoint 写入 trial 独立目录。
    trial_cfg["tensorboard_dir"] = os.path.join(trial_dir, "tensorboard")  # 将 TensorBoard 写入 trial 独立目录。
    trial_cfg["max_steps"] = int(short_run_steps)  # 设置短跑最大优化器 step 数。
    trial_cfg["limit_val_batches"] = int(trial_cfg.get("limit_val_batches", 1))  # 保持轻量验证。
    trial_cfg["single_gpu"] = True  # 强制单卡。
    trial_cfg["distributed"] = False  # 禁用 DDP。
    config_path = os.path.join(trial_dir, "config.yaml")  # 构造 trial 配置路径。
    save_yaml(config_path, trial_cfg)  # 保存 trial 配置。
    record = {field: "" for field in FIELDS}  # 初始化完整字段结果。
    record.update({"trial_id": trial_id, "learning_rate": trial_cfg["learning_rate"], "weight_decay": trial_cfg["weight_decay"], "warmup_steps": trial_cfg["warmup_steps"], "grad_clip_norm": trial_cfg["grad_clip_norm"], "stable": False, "nan_or_inf": False, "returncode": None, "error": ""})  # 写入 trial 超参数。
    if args.dry_run:  # 如果 dry-run。
        synthetic_score = 1.0 / max(float(trial_cfg["learning_rate"]), 1e-12) ** 0.05 + float(trial_cfg["weight_decay"]) * 10.0  # 构造稳定 mock 目标值。
        record.update({"objective": synthetic_score, "val_rmse": synthetic_score, "train_loss": synthetic_score * 0.9, "samples_per_second": 1.0, "stable": True, "returncode": 0, "error": "dry_run_mock"})  # 写入 mock 结果。
        return record  # 返回 mock 记录。
    command = [sys.executable, "train.py", "--config", config_path, "--dataset_config_path", args.dataset_config_path, "--loss_config_path", args.loss_config_path, "--mask_config_path", args.mask_config_path, "--device", args.device, "--max_steps", str(short_run_steps), "--limit_val_batches", str(trial_cfg.get("limit_val_batches", 1))]  # 构造训练短跑命令。
    result = subprocess.run(command, cwd=str(PROJECT_ROOT), text=True, capture_output=True)  # 执行 train.py 并捕获 stdout/stderr。
    record["returncode"] = int(result.returncode)  # 记录进程返回码。
    with open(os.path.join(trial_dir, "stdout.txt"), "w", encoding="utf-8") as handle:  # 打开 stdout 文件。
        handle.write(result.stdout)  # 保存 stdout，便于排查。
    with open(os.path.join(trial_dir, "stderr.txt"), "w", encoding="utf-8") as handle:  # 打开 stderr 文件。
        handle.write(result.stderr)  # 保存 stderr，便于排查。
    if result.returncode != 0:  # 如果短跑失败。
        record["error"] = (result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "train.py failed")  # 保存最后一行错误。
        record["nan_or_inf"] = "nan" in result.stderr.lower() or "inf" in result.stderr.lower()  # 根据错误文本判断是否 NaN/Inf。
        return record  # 返回失败记录。
    metrics = read_last_epoch_metrics(os.path.join(trial_cfg["performance_log_dir"], "epoch_metrics.jsonl"))  # 读取最后一条 epoch 指标。
    val_rmse = metrics.get("val_rmse", metrics.get("validation_loss", None))  # 读取验证 RMSE。
    vector_rmse = metrics.get("val_global_vector_wind_rmse", None)  # 读取全局 vector wind RMSE。
    objective = vector_rmse if vector_rmse is not None else val_rmse  # 优先使用 vector wind RMSE，否则回退 RMSE。
    record.update({"objective": objective, "val_rmse": val_rmse, "val_global_vector_wind_rmse": vector_rmse, "train_loss": metrics.get("train_loss"), "samples_per_second": metrics.get("samples_per_second"), "stable": objective is not None, "nan_or_inf": bool(metrics.get("nan_or_inf", False))})  # 写入成功 trial 指标。
    return record  # 返回 trial 结果。


def choose_best(records: List[Dict[str, Any]]) -> Dict[str, Any]:  # 定义选择最佳 hparam trial 的函数。
    valid = [row for row in records if bool(row.get("stable")) and row.get("objective") not in [None, ""] and not bool(row.get("nan_or_inf"))]  # 过滤稳定且有目标值的 trial。
    if not valid:  # 如果没有稳定 trial。
        raise RuntimeError("没有稳定的 hparam trial，请降低 lr 上界、增加 warmup 或开启梯度裁剪。")  # 给出清晰建议。
    return sorted(valid, key=lambda row: float(row["objective"]))[0]  # 目标越小越好，返回最优 trial。


def write_outputs(records: List[Dict[str, Any]], best: Dict[str, Any], cfg: Dict[str, Any], args: argparse.Namespace) -> None:  # 定义写出 hparam sweep 结果的函数。
    os.makedirs(args.output_dir, exist_ok=True)  # 创建输出目录。
    csv_path = os.path.join(args.output_dir, "hparam_sweep.csv")  # 构造 CSV 路径。
    json_path = os.path.join(args.output_dir, "hparam_sweep.json")  # 构造 JSON 路径。
    final_path = os.path.join(args.output_dir, "recommended_config.yaml")  # 构造更新后的推荐配置路径。
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:  # 打开 CSV 文件。
        writer = csv.DictWriter(handle, fieldnames=FIELDS)  # 创建 CSV writer。
        writer.writeheader()  # 写入表头。
        for row in records:  # 遍历 trial 记录。
            writer.writerow({field: row.get(field, "") for field in FIELDS})  # 写入结果行。
    with open(json_path, "w", encoding="utf-8") as handle:  # 打开 JSON 文件。
        json.dump(records, handle, ensure_ascii=False, indent=2)  # 写入完整结果。
    final_cfg = dict(cfg)  # 复制基础推荐配置。
    final_cfg["learning_rate"] = float(best["learning_rate"])  # 写入最优学习率。
    final_cfg["weight_decay"] = float(best["weight_decay"])  # 写入最优 weight decay。
    final_cfg["warmup_steps"] = int(best["warmup_steps"])  # 写入最优 warmup。
    final_cfg["grad_clip_norm"] = float(best["grad_clip_norm"])  # 写入最优梯度裁剪。
    final_cfg["optimizer"] = {"name": "AdamW", "lr": float(best["learning_rate"]), "weight_decay": float(best["weight_decay"]), "betas": final_cfg.get("opt_betas", [0.9, 0.95]), "eps": final_cfg.get("opt_eps", 1.0e-8)}  # 同步嵌套 optimizer。
    final_cfg["scheduler"] = {"name": "cosine", "warmup_steps": int(best["warmup_steps"]), "min_lr_ratio": final_cfg.get("min_lr_ratio", 0.05)}  # 同步嵌套 scheduler。
    save_yaml(final_path, final_cfg)  # 覆盖保存推荐配置。
    lr_values = [float(row["learning_rate"]) for row in records if row.get("learning_rate") not in [None, ""]]  # 收集所有 LR。
    boundary_note = ""  # 初始化边界提示。
    if lr_values and float(best["learning_rate"]) in {min(lr_values), max(lr_values)}:  # 如果最优 LR 落在搜索边界。
        boundary_note = "\n警告：最优 learning_rate 落在搜索边界，建议扩大 LR 搜索范围后复跑。\n"  # 写入边界警告。
    with open(os.path.join(args.output_dir, "summary.md"), "a", encoding="utf-8") as handle:  # 追加写 summary。
        handle.write("\n## Hparam short-run sweep\n\n")  # 写入小节标题。
        handle.write(f"- trial 数量：{len(records)}\n")  # 写入 trial 数量。
        handle.write(f"- 最优 learning_rate：{best['learning_rate']}\n")  # 写入最优 LR。
        handle.write(f"- 最优 weight_decay：{best['weight_decay']}\n")  # 写入最优 WD。
        handle.write(f"- 最优 warmup_steps：{best['warmup_steps']}\n")  # 写入最优 warmup。
        handle.write(f"- 最优 grad_clip_norm：{best['grad_clip_norm']}\n")  # 写入最优 clip。
        handle.write(f"- 最优 objective：{best.get('objective')}\n")  # 写入最优目标值。
        handle.write(boundary_note)  # 写入边界提示。


def main() -> None:  # 定义脚本主函数。
    args = build_parser().parse_args()  # 解析命令行参数。
    cfg = load_config_from_paths(args.config, args.dataset_config_path, args.loss_config_path, args.mask_config_path)  # 加载推荐配置。
    tuning = cfg.get("tuning", {}) if isinstance(cfg.get("tuning", {}), dict) else {}  # 读取 tuning 配置。
    lr_cfg = tuning.get("lr_sweep", {}) if isinstance(tuning.get("lr_sweep", {}), dict) else {}  # 读取 LR sweep 配置。
    short_run_steps = int(args.short_run_steps or lr_cfg.get("short_run_steps", 500))  # 确定短跑 step 数。
    trials = build_trials(cfg, args)  # 构造 trial 列表。
    records: List[Dict[str, Any]] = []  # 初始化结果列表。
    for trial_id, trial in enumerate(trials):  # 遍历 trial。
        print(f"[hparam trial {trial_id + 1}/{len(trials)}] lr={trial['learning_rate']:.3e} wd={trial['weight_decay']} warmup={trial['warmup_steps']} clip={trial['grad_clip_norm']}", flush=True)  # 打印当前 trial。
        record = run_trial(trial_id, trial, args, short_run_steps)  # 运行短跑或 dry-run。
        records.append(record)  # 保存结果。
    best = choose_best(records)  # 选择最佳 trial。
    write_outputs(records, best, cfg, args)  # 写出 CSV/JSON/summary/recommended_config。
    print(f"Hparam sweep 完成，更新后的推荐配置：{os.path.join(args.output_dir, 'recommended_config.yaml')}", flush=True)  # 打印完成信息。


if __name__ == "__main__":  # 判断是否作为脚本运行。
    main()  # 执行主函数。
