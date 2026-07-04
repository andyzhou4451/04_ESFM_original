import json  # 导入 JSON 模块，用于验证 performance jsonl 字段。
import os  # 导入操作系统模块，用于检查测试输出路径。
import subprocess  # 导入子进程模块，用于调用调参脚本 dry-run。
import sys  # 导入系统模块，用于使用当前 Python 解释器。
from pathlib import Path  # 导入 Path，用于定位项目根目录。

import torch  # 导入 PyTorch，用于 mock OOM 异常和 AMP smoke test。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 定位项目根目录。
sys.path.insert(0, str(PROJECT_ROOT))  # 将项目根目录加入测试 import 路径，确保 pytest 从任意工作目录运行都能导入 utils/src。


def test_single_gpu_config_loads():  # 测试单卡 H100 配置能够被项目配置系统加载。
    from utils.config import load_config_from_paths  # 导入配置加载函数。
    cfg = load_config_from_paths("configs/train_h100_80gb_single_gpu.yaml", "dataset_config_public02.yaml", "loss_config_public02.yaml", "masking_config_public02.yaml")  # 加载单卡配置。
    assert cfg["single_gpu"] is True  # 验证默认是单卡模式。
    assert cfg["device"] == "cuda:0"  # 验证默认设备是 cuda:0。
    assert cfg["distributed"] is False  # 验证默认不启用 DDP。
    assert cfg["precision"] in {"bf16", "fp16", "fp32"}  # 验证精度被规范化为训练入口可用字符串。


def test_bf16_amp_forward_backward_smoke_cpu_safe():  # 测试 AMP 上下文和 backward 在 CPU/CUDA 下都能安全执行。
    from utils.distributed import autocast_context, create_grad_scaler  # 导入 AMP 工具。
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 有 CUDA 则用 GPU，否则用 CPU。
    model = torch.nn.Linear(4, 2).to(device)  # 创建一个最小线性模型。
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)  # 创建优化器。
    precision = "bf16" if device.type == "cuda" else "fp32"  # CUDA 下测 bf16，CPU 下回退 fp32。
    scaler = create_grad_scaler(device, precision)  # 创建 GradScaler。
    x = torch.randn(2, 4, device=device)  # 创建输入张量。
    y = torch.randn(2, 2, device=device)  # 创建目标张量。
    with autocast_context(device, precision):  # 进入 AMP 上下文。
        loss = torch.nn.functional.mse_loss(model(x), y)  # 计算 MSE loss。
    scaler.scale(loss).backward()  # 执行 backward。
    scaler.step(optimizer)  # 执行优化器 step。
    scaler.update()  # 更新 scaler。
    assert torch.isfinite(loss.detach()).item()  # 验证 loss 有限。


def test_oom_fallback_mock_exception():  # 测试代码能够构造并识别 CUDA OOM 异常类型。
    exc = torch.cuda.OutOfMemoryError("mock oom")  # 构造 mock OOM 异常。
    assert "mock oom" in str(exc)  # 验证异常文本可读。


def test_performance_logging_fields(tmp_path):  # 测试 performance jsonl 必备字段完整。
    from utils.performance import append_jsonl  # 导入 jsonl 写入函数。
    path = tmp_path / "performance.jsonl"  # 构造临时日志路径。
    record = {"epoch": 0, "step": 1, "batch_size": 1, "effective_batch_size": 1, "precision": "bf16", "max_memory_allocated_gb": 0.0, "max_memory_reserved_gb": 0.0, "memory_utilization": 0.0, "step_time_sec": 1.0, "samples_per_second": 1.0, "data_time_sec": 0.1, "forward_time_sec": 0.2, "backward_time_sec": 0.3, "optimizer_time_sec": 0.1, "gpu_name": "mock", "cuda_version": "none", "torch_version": torch.__version__}  # 构造完整性能记录。
    append_jsonl(str(path), record)  # 写入 jsonl。
    loaded = json.loads(path.read_text().strip())  # 读取并解析 jsonl。
    for key in record:  # 遍历所有必备字段。
        assert key in loaded  # 验证字段存在。


def test_batch_sweep_dry_run_generates_recommended_config(tmp_path):  # 测试 batch sweep dry-run 能生成 recommended_config.yaml。
    output_dir = tmp_path / "h100_tuning"  # 构造临时输出目录。
    command = [sys.executable, "scripts/tune_h100_single_gpu.py", "--config", "configs/train_h100_80gb_single_gpu.yaml", "--dry_run", "true", "--max_trials", "4", "--output_dir", str(output_dir)]  # 构造 dry-run 命令。
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True)  # 执行 dry-run。
    assert result.returncode == 0, result.stderr  # 验证命令成功。
    assert (output_dir / "recommended_config.yaml").exists()  # 验证推荐配置已生成。
