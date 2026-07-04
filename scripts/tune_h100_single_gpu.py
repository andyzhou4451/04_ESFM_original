#!/usr/bin/env python  # 使用当前环境中的 Python 解释器运行本脚本。
import argparse  # 导入命令行解析模块，用于读取配置路径、设备和候选参数。
import csv  # 导入 CSV 模块，用于保存 batch/dataloader/precision sweep 表格。
import itertools  # 导入迭代工具，用于构造候选组合。
import json  # 导入 JSON 模块，用于保存完整 sweep 结果。
import math  # 导入数学模块，用于安全判断数值有效性。
import os  # 导入操作系统模块，用于路径拼接和项目根目录定位。
import sys  # 导入系统模块，用于把项目根目录加入 Python import 路径。
import time  # 导入时间模块，用于 benchmark step 计时。
from pathlib import Path  # 导入 Path，用于跨平台处理项目路径。
from typing import Any, Dict, Iterable, List, Optional  # 导入类型注解，提升调参脚本可维护性。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 计算项目根目录，保证从 scripts/ 目录运行也能导入项目模块。
sys.path.insert(0, str(PROJECT_ROOT))  # 将项目根目录加入 Python 搜索路径。

import torch  # 导入 PyTorch，用于 CUDA benchmark、AMP 和模型训练 step。

from src.datamodules.esfm_public02 import Public02ESFMDataset  # 导入 public02 数据集，用真实数据做短跑 benchmark。
from src.losses import masked_weighted_loss  # 导入 masked loss，用于每个候选配置的 forward/backward。
from src.models.esfm_xichen import ESFMXichenModel  # 导入 ESFM-XiChen 模型。
from src.models.esfm_xichen.esfm_masking import ESFMMasking  # 导入 masking 策略，确保 benchmark 与真实训练一致。
from train import build_dataloader, build_optimizer, maybe_channels_last, maybe_compile_model, move_batch  # 复用训练入口的数据加载、优化器和编译逻辑。
from utils.config import load_config_from_paths, save_yaml, validate_weight_policy  # 导入配置加载、保存和权重安全校验函数。
from utils.distributed import autocast_context, create_grad_scaler, seed_everything, setup_cuda_performance  # 导入 AMP、随机种子和 CUDA 性能开关。
from utils.performance import append_jsonl, get_cuda_memory_stats, query_gpu_utilization, reset_cuda_peak_memory, synchronize_if_cuda  # 导入性能日志、显存统计和 GPU 利用率查询工具。


CSV_FIELDS = ["trial_id", "batch_size", "effective_batch_size", "patch_size", "precision", "num_workers", "prefetch_factor", "pin_memory", "persistent_workers", "channels_last", "torch_compile", "max_memory_allocated_gb", "max_memory_reserved_gb", "memory_utilization", "free_memory_gb", "step_time_mean", "step_time_p50", "step_time_p90", "samples_per_second", "pixels_per_second", "gpu_utilization", "oom", "nan_or_inf", "stable", "error"]  # 定义 sweep CSV 的完整字段。


def parse_bool(value: Any) -> bool:  # 定义命令行布尔解析函数。
    if isinstance(value, bool):  # 如果值已经是 bool。
        return value  # 直接返回。
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}  # 支持常见真值写法。


def build_parser() -> argparse.ArgumentParser:  # 定义命令行解析器构造函数。
    parser = argparse.ArgumentParser(description="单卡 H100 80GB batch/dataloader/precision 自动短跑搜索。", allow_abbrev=False)  # 创建严格参数解析器。
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="主配置 YAML 路径。")  # 读取主配置路径。
    parser.add_argument("--dataset_config_path", type=str, default="dataset_config_public02.yaml", help="数据配置 YAML 路径。")  # 读取数据配置路径。
    parser.add_argument("--loss_config_path", type=str, default="loss_config_public02.yaml", help="loss 配置 YAML 路径。")  # 读取 loss 配置路径。
    parser.add_argument("--mask_config_path", type=str, default="masking_config_public02.yaml", help="masking 配置 YAML 路径。")  # 读取 masking 配置路径。
    parser.add_argument("--device", type=str, default="cuda:0", help="单卡 benchmark 使用的设备。")  # 指定 CUDA 设备。
    parser.add_argument("--output_dir", type=str, default="outputs/h100_tuning", help="sweep 结果输出目录。")  # 指定输出目录。
    parser.add_argument("--batch_sizes", type=str, default="", help="逗号分隔 batch size 候选，空值表示使用配置候选。")  # 指定 batch 候选。
    parser.add_argument("--patch_sizes", type=str, default="", help="逗号分隔 patch/tile size 候选，空值表示使用配置候选。")  # 指定 patch 候选。
    parser.add_argument("--num_workers", type=str, default="", help="逗号分隔 num_workers 候选，空值表示使用配置候选。")  # 指定 worker 候选。
    parser.add_argument("--prefetch_factors", type=str, default="", help="逗号分隔 prefetch_factor 候选，空值表示使用配置候选。")  # 指定 prefetch 候选。
    parser.add_argument("--precisions", type=str, default="", help="逗号分隔 precision 候选，空值表示使用配置候选。")  # 指定精度候选。
    parser.add_argument("--warmup_steps", type=int, default=None, help="覆盖 benchmark warmup steps。")  # 覆盖 warmup 步数。
    parser.add_argument("--benchmark_steps", type=int, default=None, help="覆盖 benchmark 正式统计 steps。")  # 覆盖 benchmark 步数。
    parser.add_argument("--max_trials", type=int, default=128, help="最多 benchmark 的候选组合数量。")  # 限制试验数量，避免组合爆炸。
    parser.add_argument("--dry_run", type=parse_bool, default=False, help="只生成候选和 mock 结果，不执行 CUDA benchmark。")  # 提供无 H100 环境下的 dry-run。
    parser.add_argument("--fail_fast", type=parse_bool, default=False, help="遇到非 OOM 异常时是否立即中止。")  # 控制异常行为。
    return parser  # 返回解析器。


def parse_int_list(raw: str, fallback: Iterable[int]) -> List[int]:  # 定义整数列表解析函数。
    if raw.strip():  # 如果命令行提供了候选字符串。
        return [int(item) for item in raw.split(",") if item.strip()]  # 解析逗号分隔整数。
    return [int(item) for item in fallback]  # 否则使用配置文件候选。


def parse_str_list(raw: str, fallback: Iterable[str]) -> List[str]:  # 定义字符串列表解析函数。
    if raw.strip():  # 如果命令行提供了候选字符串。
        return [str(item).strip() for item in raw.split(",") if item.strip()]  # 解析逗号分隔字符串。
    return [str(item) for item in fallback]  # 否则使用配置文件候选。


def percentile(values: List[float], q: float) -> float:  # 定义简易百分位计算函数，避免额外依赖。
    if not values:  # 如果列表为空。
        return float("nan")  # 返回 NaN 表示无统计。
    sorted_values = sorted(values)  # 对输入值排序。
    index = min(len(sorted_values) - 1, max(0, int(round(q * (len(sorted_values) - 1)))))  # 计算百分位索引。
    return float(sorted_values[index])  # 返回对应百分位值。


def make_trial_configs(cfg: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:  # 定义候选配置生成函数。
    tuning = cfg.get("tuning", {}) if isinstance(cfg.get("tuning", {}), dict) else {}  # 读取 tuning 配置块。
    batch_default = int(cfg.get("batch_size", 1))  # 读取当前默认 batch size。
    fallback_batches = tuning.get("batch_size_candidates", [1, 2, 4, 8, 16, 32])  # 读取配置中的 batch 候选。
    batch_sizes = sorted(set([batch_default] + parse_int_list(args.batch_sizes, fallback_batches)))  # 合并默认 batch 和候选 batch。
    patch_sizes = sorted(set(parse_int_list(args.patch_sizes, tuning.get("patch_size_candidates", [int(cfg.get("patch_size", 4))]))))  # 读取 patch 候选。
    workers = sorted(set(parse_int_list(args.num_workers, tuning.get("num_workers_candidates", [int(cfg.get("num_workers", 8))]))))  # 读取 worker 候选。
    prefetch = sorted(set(parse_int_list(args.prefetch_factors, tuning.get("prefetch_factor_candidates", [int(cfg.get("prefetch_factor", 4))]))))  # 读取 prefetch 候选。
    precisions = parse_str_list(args.precisions, tuning.get("precision_candidates", [str(cfg.get("precision", "bf16"))]))  # 读取精度候选。
    channels_last_candidates = [bool(item) for item in tuning.get("channels_last_candidates", [bool(cfg.get("channels_last", True))])]  # 读取 channels_last 候选。
    compile_candidates = [bool(item) for item in tuning.get("compile_candidates", [False, True])]  # 读取 torch.compile 候选。
    trials: List[Dict[str, Any]] = []  # 初始化候选 trial 列表。
    for combo in itertools.product(batch_sizes, patch_sizes, precisions, workers, prefetch, channels_last_candidates, compile_candidates):  # 遍历候选组合。
        batch_size, patch_size, precision, num_workers, prefetch_factor, channels_last, compile_enabled = combo  # 解包候选组合。
        trial = dict(cfg)  # 浅拷贝基础配置。
        trial["batch_size"] = int(batch_size)  # 写入候选 batch size。
        trial["effective_batch_size"] = int(batch_size)  # 单卡 benchmark 不使用梯度累积，effective=batch。
        trial["grad_accum_steps"] = 1  # benchmark 不使用梯度累积，避免吞吐被误导。
        trial["patch_size"] = int(patch_size)  # 写入候选 patch size。
        trial["precision"] = str(precision)  # 写入候选 precision。
        trial["num_workers"] = int(num_workers)  # 写入候选 DataLoader worker 数。
        trial["prefetch_factor"] = int(prefetch_factor)  # 写入候选 prefetch_factor。
        trial["channels_last"] = bool(channels_last)  # 写入候选 channels_last。
        trial["torch_compile"] = bool(compile_enabled)  # 写入候选 torch.compile。
        trial["debug"] = bool(cfg.get("debug", False))  # 保持 debug 状态。
        trial["single_gpu"] = True  # 强制单卡 benchmark。
        trial["distributed"] = False  # 禁用 DDP。
        trials.append(trial)  # 加入候选列表。
        if len(trials) >= int(args.max_trials):  # 如果达到最大候选数量。
            return trials  # 提前返回，避免组合爆炸。
    return trials  # 返回候选 trial 列表。


def next_batch(iterator, loader):  # 定义循环取 batch 的函数。
    try:  # 尝试从当前 iterator 获取 batch。
        return next(iterator), iterator  # 成功时返回 batch 和原 iterator。
    except StopIteration:  # 如果当前 epoch 数据已耗尽。
        iterator = iter(loader)  # 重新创建 iterator，保证 benchmark step 数足够。
        return next(iterator), iterator  # 返回新 iterator 的第一个 batch。


def run_mock_trial(trial_id: int, cfg: Dict[str, Any]) -> Dict[str, Any]:  # 定义 dry-run mock trial，用于无 H100 环境检查输出格式。
    batch_size = int(cfg.get("batch_size", 1))  # 读取候选 batch size。
    patch_size = int(cfg.get("patch_size", 4))  # 读取候选 patch size。
    synthetic_time = 0.2 / max(1, batch_size) + 0.01 * patch_size  # 构造可重复的模拟 step time。
    reserved = min(79.0, 8.0 + batch_size * 2.5 + patch_size * 0.5)  # 构造模拟 reserved 显存。
    record = {field: "" for field in CSV_FIELDS}  # 初始化包含完整字段的结果字典。
    record.update({"trial_id": trial_id, "batch_size": batch_size, "effective_batch_size": batch_size, "patch_size": patch_size, "precision": cfg.get("precision", "bf16"), "num_workers": cfg.get("num_workers", 8), "prefetch_factor": cfg.get("prefetch_factor", 4), "pin_memory": cfg.get("pin_memory", True), "persistent_workers": cfg.get("persistent_workers", True), "channels_last": cfg.get("channels_last", False), "torch_compile": cfg.get("torch_compile", False), "max_memory_allocated_gb": reserved * 0.85, "max_memory_reserved_gb": reserved, "memory_utilization": reserved / 80.0, "free_memory_gb": 80.0 - reserved, "step_time_mean": synthetic_time, "step_time_p50": synthetic_time, "step_time_p90": synthetic_time * 1.1, "samples_per_second": batch_size / synthetic_time, "pixels_per_second": batch_size * 181 * 360 / synthetic_time, "gpu_utilization": None, "oom": False, "nan_or_inf": False, "stable": True, "error": "dry_run_mock"})  # 写入模拟指标。
    return record  # 返回 mock 结果。


def benchmark_trial(trial_id: int, cfg: Dict[str, Any], device: torch.device, warmup_steps: int, benchmark_steps: int) -> Dict[str, Any]:  # 定义单个候选配置 benchmark 函数。
    record = {field: "" for field in CSV_FIELDS}  # 初始化完整字段结果字典。
    record.update({"trial_id": trial_id, "batch_size": cfg.get("batch_size"), "effective_batch_size": cfg.get("batch_size"), "patch_size": cfg.get("patch_size"), "precision": cfg.get("precision"), "num_workers": cfg.get("num_workers"), "prefetch_factor": cfg.get("prefetch_factor"), "pin_memory": cfg.get("pin_memory", True), "persistent_workers": cfg.get("persistent_workers", True), "channels_last": cfg.get("channels_last", False), "torch_compile": cfg.get("torch_compile", False), "oom": False, "nan_or_inf": False, "stable": False, "error": ""})  # 写入候选基本参数。
    dataset_cfg = {**cfg.get("dataset", {}), **cfg}  # 合并数据配置和候选训练配置。
    try:  # 捕获 OOM、NaN 和其他 trial 异常。
        torch.cuda.empty_cache() if device.type == "cuda" else None  # 开始前清理 CUDA 缓存，减少上个 trial 影响。
        reset_cuda_peak_memory(device)  # 重置峰值显存统计。
        train_set = Public02ESFMDataset(dataset_cfg, split="train")  # 创建训练数据集。
        loader = build_dataloader(train_set, None, cfg, shuffle=True, worker_seed=int(cfg.get("seed", 1024)), rank=0)  # 创建单卡 DataLoader。
        model = ESFMXichenModel(dataset_cfg).to(device)  # 创建随机初始化模型并移动到设备。
        if bool(cfg.get("channels_last", False)) and device.type == "cuda":  # 如果启用 channels_last。
            model = model.to(memory_format=torch.channels_last)  # 将模型卷积权重切换到 channels_last 格式。
        model = maybe_compile_model(model, cfg, rank=0)  # 可选启用 torch.compile，并允许失败回退。
        optimizer = build_optimizer(model, cfg, device)  # 创建 AdamW 优化器。
        scaler = create_grad_scaler(device, str(cfg.get("precision", "bf16")))  # 创建 AMP scaler。
        masker = ESFMMasking(cfg.get("masking", {}))  # 创建 masking 策略。
        iterator = iter(loader)  # 创建 DataLoader iterator。
        step_times: List[float] = []  # 初始化正式统计 step time 列表。
        model.train()  # 切换模型到训练模式。
        for step in range(warmup_steps + benchmark_steps):  # 遍历 warmup + benchmark step。
            batch, iterator = next_batch(iterator, loader)  # 获取下一个 batch，耗尽后自动循环。
            synchronize_if_cuda(device, enabled=True)  # 计时前同步 CUDA，保证短跑统计可信。
            start = time.perf_counter()  # 记录 step 起点。
            batch = move_batch(batch, device, channels_last=bool(cfg.get("channels_last", False)))  # 将 batch 移动到单张 H100。
            batch["x"], batch["x_mask"] = masker.apply(batch["x"], batch["x_mask"], tuple(dataset_cfg["input_vars"]))  # 执行与训练一致的 masking。
            optimizer.zero_grad(set_to_none=True)  # 使用 set_to_none 清梯度，减少显存写入。
            with autocast_context(device, str(cfg.get("precision", "bf16"))):  # 根据候选精度启用 autocast。
                pred = model(batch)  # 执行前向传播。
                loss = masked_weighted_loss(pred, batch["y"], batch["y_mask"], cfg.get("loss", {}), dataset_cfg["target_vars"])  # 计算 masked loss。
            if not torch.isfinite(loss.detach()):  # 检查 loss 是否 NaN/Inf。
                record["nan_or_inf"] = True  # 标记数值异常。
                record["error"] = "nan_or_inf_loss"  # 写入错误原因。
                break  # 结束该 trial。
            scaler.scale(loss).backward()  # 执行 backward，FP16 时使用 GradScaler。
            if float(cfg.get("grad_clip_norm", 0.0)) > 0.0:  # 如果启用梯度裁剪。
                scaler.unscale_(optimizer)  # 裁剪前反缩放梯度。
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip_norm", 1.0)))  # 执行梯度裁剪。
            scaler.step(optimizer)  # 执行优化器更新。
            scaler.update()  # 更新 GradScaler。
            synchronize_if_cuda(device, enabled=True)  # 计时后同步 CUDA，保证 kernel 完成。
            elapsed = time.perf_counter() - start  # 计算 step 耗时。
            if step >= warmup_steps:  # 如果已经过 warmup 阶段。
                step_times.append(elapsed)  # 记录正式统计耗时。
        memory = get_cuda_memory_stats(device)  # 获取显存统计。
        record.update(memory)  # 合并显存字段。
        if step_times and not record["nan_or_inf"]:  # 如果有有效 benchmark step 且无数值异常。
            mean_time = sum(step_times) / len(step_times)  # 计算平均 step time。
            samples_per_second = float(cfg.get("batch_size", 1)) / max(mean_time, 1e-9)  # 计算样本吞吐。
            pixels_per_second = samples_per_second * len(dataset_cfg["target_vars"]) * 181 * 360  # 计算像素吞吐，适合本项目全球网格任务。
            record.update({"step_time_mean": mean_time, "step_time_p50": percentile(step_times, 0.50), "step_time_p90": percentile(step_times, 0.90), "samples_per_second": samples_per_second, "pixels_per_second": pixels_per_second, "gpu_utilization": query_gpu_utilization(device), "stable": True})  # 写入吞吐和稳定性指标。
    except torch.cuda.OutOfMemoryError as exc:  # 如果出现 CUDA OOM。
        record["oom"] = True  # 标记 OOM。
        record["stable"] = False  # 标记 trial 不稳定。
        record["error"] = str(exc).split("\n")[0]  # 保存 OOM 简短信息。
        torch.cuda.empty_cache() if device.type == "cuda" else None  # 清理 CUDA 缓存，为后续 trial 留空间。
    except Exception as exc:  # 捕获其他 trial 异常。
        record["stable"] = False  # 标记 trial 不稳定。
        record["error"] = repr(exc)  # 保存异常字符串。
        raise  # 默认重新抛出，由外层根据 fail_fast 决定是否继续。
    finally:  # trial 结束后执行清理。
        torch.cuda.empty_cache() if device.type == "cuda" else None  # 清理缓存，降低 trial 间显存污染。
    return record  # 返回该候选结果。


def choose_recommendation(records: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:  # 定义从 sweep 结果中选择推荐配置的函数。
    max_mem = float(cfg.get("max_memory_utilization", 0.94))  # 读取最大显存利用率约束。
    min_free = float(cfg.get("min_free_memory_gb", 4.0))  # 读取最小保留空闲显存约束。
    valid = [row for row in records if bool(row.get("stable")) and not bool(row.get("oom")) and not bool(row.get("nan_or_inf")) and float(row.get("memory_utilization") or 0.0) <= max_mem and float(row.get("free_memory_gb") or 999.0) >= min_free]  # 按稳定性、显存比例和空闲显存过滤候选。
    if not valid:  # 如果没有候选满足所有硬约束。
        valid = [row for row in records if bool(row.get("stable")) and not bool(row.get("oom")) and not bool(row.get("nan_or_inf"))]  # 放宽显存约束，至少选择稳定候选。
    if not valid:  # 如果仍没有稳定候选。
        raise RuntimeError("没有找到任何稳定候选，请降低 batch_size/model_size 或检查数据与模型。")  # 抛出清晰错误。
    best_sps = max(float(row.get("samples_per_second") or 0.0) for row in valid)  # 找到最高吞吐。
    near_best = [row for row in valid if float(row.get("samples_per_second") or 0.0) >= 0.98 * best_sps]  # 找到吞吐达到最高值 98% 的候选。
    chosen = sorted(near_best, key=lambda row: (int(row.get("batch_size") or 999999), float(row.get("max_memory_reserved_gb") or 999999)))[0]  # 在近似最高吞吐中选择更小 batch/显存更低的配置，避免盲目占满显存。
    return chosen  # 返回推荐候选。


def write_results(output_dir: str, records: List[Dict[str, Any]], chosen: Dict[str, Any], cfg: Dict[str, Any]) -> None:  # 定义保存 sweep 结果和推荐配置的函数。
    os.makedirs(output_dir, exist_ok=True)  # 创建输出目录。
    csv_path = os.path.join(output_dir, "batch_size_sweep.csv")  # 构造 CSV 输出路径。
    json_path = os.path.join(output_dir, "batch_size_sweep.json")  # 构造 JSON 输出路径。
    rec_path = os.path.join(output_dir, "recommended_config.yaml")  # 构造推荐配置路径。
    summary_path = os.path.join(output_dir, "summary.md")  # 构造 summary 路径。
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:  # 打开 CSV 文件。
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)  # 创建固定字段 CSV writer。
        writer.writeheader()  # 写入表头。
        for row in records:  # 遍历所有 trial 结果。
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})  # 写入单行 trial 结果。
    with open(json_path, "w", encoding="utf-8") as handle:  # 打开 JSON 文件。
        json.dump(records, handle, ensure_ascii=False, indent=2)  # 写入完整 trial 结果。
    recommended = dict(cfg)  # 复制基础配置作为推荐配置。
    recommended["batch_size"] = int(chosen["batch_size"])  # 写入推荐 batch size。
    recommended["effective_batch_size"] = int(chosen["effective_batch_size"])  # 写入推荐 effective batch size。
    recommended["grad_accum_steps"] = 1  # 单卡推荐不使用梯度累积。
    recommended["patch_size"] = int(chosen["patch_size"])  # 写入推荐 patch size。
    recommended["precision"] = str(chosen["precision"])  # 写入推荐精度。
    recommended["num_workers"] = int(chosen["num_workers"])  # 写入推荐 DataLoader worker 数。
    recommended["prefetch_factor"] = int(chosen["prefetch_factor"])  # 写入推荐 prefetch_factor。
    recommended["pin_memory"] = bool(chosen["pin_memory"])  # 写入推荐 pin_memory。
    recommended["persistent_workers"] = bool(chosen["persistent_workers"])  # 写入推荐 persistent_workers。
    recommended["channels_last"] = bool(chosen["channels_last"])  # 写入推荐 channels_last。
    recommended["torch_compile"] = bool(chosen["torch_compile"])  # 写入推荐 torch.compile。
    recommended["training"] = {"batch_size": int(chosen["batch_size"]), "effective_batch_size": int(chosen["effective_batch_size"]), "gradient_accumulation_steps": 1, "max_epochs": recommended.get("epochs", 100), "max_steps": recommended.get("max_steps", 0), "grad_clip_norm": recommended.get("grad_clip_norm", 1.0), "log_every_n_steps": recommended.get("log_interval", 20), "validate_every_n_epochs": recommended.get("validate_every_n_epochs", 1), "save_every_n_epochs": recommended.get("save_every_n_epochs", 1)}  # 同步嵌套 training 配置。
    save_yaml(rec_path, recommended)  # 保存推荐 YAML 配置。
    with open(summary_path, "w", encoding="utf-8") as handle:  # 打开 summary markdown 文件。
        handle.write("# H100 单卡 batch / dataloader / precision sweep summary\n\n")  # 写入标题。
        handle.write(f"- 当前 GPU：{torch.cuda.get_device_name(0) if torch.cuda.is_available() else '未检测到 CUDA，可能为 dry-run'}\n")  # 写入 GPU 信息。
        handle.write(f"- 原始默认 batch_size：{cfg.get('batch_size', 1)}\n")  # 写入原始 batch。
        handle.write(f"- 搜索 trial 数量：{len(records)}\n")  # 写入 trial 数量。
        handle.write(f"- 推荐 batch_size：{chosen.get('batch_size')}\n")  # 写入推荐 batch。
        handle.write(f"- 推荐 patch_size：{chosen.get('patch_size')}\n")  # 写入推荐 patch。
        handle.write(f"- 推荐 precision：{chosen.get('precision')}\n")  # 写入推荐精度。
        handle.write(f"- 推荐 num_workers：{chosen.get('num_workers')}\n")  # 写入推荐 worker。
        handle.write(f"- 推荐 prefetch_factor：{chosen.get('prefetch_factor')}\n")  # 写入推荐 prefetch。
        handle.write(f"- 推荐 channels_last：{chosen.get('channels_last')}\n")  # 写入推荐 channels_last。
        handle.write(f"- 推荐 torch_compile：{chosen.get('torch_compile')}\n")  # 写入推荐 compile。
        handle.write(f"- 推荐 samples/sec：{chosen.get('samples_per_second')}\n")  # 写入推荐吞吐。
        handle.write(f"- 推荐 reserved 显存 GiB：{chosen.get('max_memory_reserved_gb')}\n")  # 写入推荐显存。
        handle.write(f"- 推荐 memory_utilization：{chosen.get('memory_utilization')}\n")  # 写入推荐显存比例。
        handle.write("\n选择原则：先过滤 OOM、NaN/Inf、超过 max_memory_utilization 或不满足 min_free_memory_gb 的候选，再在吞吐达到最高值 98% 的候选中选择更小 batch 和更低显存占用，避免为了占满显存牺牲稳定性或吞吐。\n")  # 写入选择原则。


def main() -> None:  # 定义脚本主函数。
    args = build_parser().parse_args()  # 解析命令行参数。
    cfg = load_config_from_paths(args.config, args.dataset_config_path, args.loss_config_path, args.mask_config_path)  # 加载并规范化配置。
    cfg["device"] = args.device  # 写入用户指定单卡设备。
    cfg["single_gpu"] = True  # 强制单卡模式。
    cfg["distributed"] = False  # 强制禁用 DDP。
    cfg["debug"] = bool(cfg.get("debug", False))  # 保持配置中的 debug 值。
    validate_weight_policy(cfg, rank=0, allow_inference_checkpoint=False)  # 校验不加载任何外部权重。
    setup_cuda_performance(cfg)  # 设置 TF32、cuDNN benchmark 和 matmul precision。
    seed_everything(int(cfg.get("seed", 1024)), rank=0)  # 设置可复现随机种子。
    warmup_steps = int(args.warmup_steps if args.warmup_steps is not None else cfg.get("warmup_steps_for_benchmark", 10))  # 读取 benchmark warmup steps。
    benchmark_steps = int(args.benchmark_steps if args.benchmark_steps is not None else cfg.get("benchmark_steps", 30))  # 读取 benchmark steps。
    trials = make_trial_configs(cfg, args)  # 构造候选 trial 列表。
    output_dir = args.output_dir  # 读取输出目录。
    os.makedirs(output_dir, exist_ok=True)  # 创建输出目录。
    records: List[Dict[str, Any]] = []  # 初始化结果列表。
    if args.dry_run:  # 如果是 dry-run。
        for trial_id, trial_cfg in enumerate(trials):  # 遍历候选。
            record = run_mock_trial(trial_id, trial_cfg)  # 生成 mock trial 结果。
            records.append(record)  # 保存 mock 结果。
            append_jsonl(os.path.join(output_dir, "batch_size_sweep_live.jsonl"), record)  # 实时写入 jsonl。
    else:  # 如果执行真实 CUDA benchmark。
        if not torch.cuda.is_available():  # 如果没有 CUDA。
            raise RuntimeError("当前环境没有 CUDA；请在 H100 节点运行，或添加 --dry_run true 只检查输出格式。")  # 给出明确错误。
        device = torch.device(args.device)  # 构造 CUDA 设备。
        torch.cuda.set_device(device)  # 绑定单张 H100。
        for trial_id, trial_cfg in enumerate(trials):  # 遍历候选 trial。
            print(f"[trial {trial_id + 1}/{len(trials)}] batch={trial_cfg['batch_size']} patch={trial_cfg['patch_size']} precision={trial_cfg['precision']} workers={trial_cfg['num_workers']} prefetch={trial_cfg['prefetch_factor']} channels_last={trial_cfg['channels_last']} compile={trial_cfg['torch_compile']}", flush=True)  # 打印当前 trial 配置。
            try:  # 捕获单个 trial 异常。
                record = benchmark_trial(trial_id, trial_cfg, device, warmup_steps, benchmark_steps)  # 执行真实 benchmark。
            except Exception as exc:  # 如果 trial 发生非 OOM 异常。
                if args.fail_fast:  # 如果要求快速失败。
                    raise  # 重新抛出异常。
                record = {field: "" for field in CSV_FIELDS}  # 初始化异常记录。
                record.update({"trial_id": trial_id, "batch_size": trial_cfg.get("batch_size"), "effective_batch_size": trial_cfg.get("batch_size"), "patch_size": trial_cfg.get("patch_size"), "precision": trial_cfg.get("precision"), "num_workers": trial_cfg.get("num_workers"), "prefetch_factor": trial_cfg.get("prefetch_factor"), "pin_memory": trial_cfg.get("pin_memory", True), "persistent_workers": trial_cfg.get("persistent_workers", True), "channels_last": trial_cfg.get("channels_last", False), "torch_compile": trial_cfg.get("torch_compile", False), "oom": False, "nan_or_inf": False, "stable": False, "error": repr(exc)})  # 写入异常候选参数和错误。
            records.append(record)  # 保存 trial 结果。
            append_jsonl(os.path.join(output_dir, "batch_size_sweep_live.jsonl"), record)  # 实时写入 jsonl，防止长 sweep 中断丢失结果。
    chosen = choose_recommendation(records, cfg)  # 根据 Tuning Playbook 思路选择推荐配置。
    write_results(output_dir, records, chosen, cfg)  # 保存 CSV、JSON、recommended_config.yaml 和 summary.md。
    print(f"推荐配置已保存：{os.path.join(output_dir, 'recommended_config.yaml')}", flush=True)  # 打印推荐配置路径。


if __name__ == "__main__":  # 判断是否作为脚本直接运行。
    main()  # 执行主函数。
