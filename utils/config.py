import argparse  # 导入命令行解析模块，用于读取训练、推理、评估和 H100 调参入口参数。
import os  # 导入操作系统模块，用于创建输出目录和校验本地路径。
from typing import Any, Dict, Iterable, Optional  # 导入类型注解，便于描述配置字典、可迭代键列表和可选参数。

import yaml  # 导入 YAML 解析库，用于读取项目配置文件。


FORBIDDEN_REMOTE_PREFIXES = ("http://", "https://", "hf://", "s3://")  # 定义禁止的远程权重路径前缀，防止自动下载预训练权重。
FORBIDDEN_ACCELERATORS = {"npu", "ascend"}  # 定义禁止的 NPU/昇腾设备名称，防止旧配置误带入 H100 项目。
FORBIDDEN_BACKENDS = {"hccl"}  # 定义禁止的 NPU/HCCL 分布式后端，H100 训练必须使用 NCCL/Gloo。


def load_yaml(path: str) -> Dict[str, Any]:  # 定义 YAML 文件读取函数。
    with open(path, "r", encoding="utf-8") as handle:  # 用 UTF-8 打开配置文件，避免中文注释乱码。
        data = yaml.safe_load(handle)  # 解析 YAML 内容为 Python 对象。
    return data if isinstance(data, dict) else {}  # 空文件或非字典配置统一返回空字典。


def save_yaml(path: str, data: Dict[str, Any]) -> None:  # 定义 YAML 文件保存函数，供调参脚本写推荐配置。
    directory = os.path.dirname(path)  # 获取目标 YAML 文件所在目录。
    if directory:  # 如果目标路径包含目录。
        os.makedirs(directory, exist_ok=True)  # 创建目录，已存在时不报错。
    with open(path, "w", encoding="utf-8") as handle:  # 以 UTF-8 写模式打开配置文件。
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)  # 按原始键顺序写入 YAML，保留中文字符串。


def deep_update(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:  # 定义递归合并配置字典的函数。
    for key, value in extra.items():  # 遍历待合并字典中的每个键值对。
        if isinstance(value, dict) and isinstance(base.get(key), dict):  # 如果两侧同一键都是字典。
            base[key] = deep_update(base[key], value)  # 递归合并子字典，保留未覆盖字段。
        else:  # 如果不是两个字典。
            base[key] = value  # 用新值覆盖旧值。
    return base  # 返回合并后的配置。


def parse_bool(value: Any) -> bool:  # 定义命令行布尔值解析函数。
    if isinstance(value, bool):  # 如果输入已经是布尔类型。
        return value  # 直接返回原值。
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}  # 支持常见真值写法。


def optional_override(config: Dict[str, Any], key: str, value: Any) -> None:  # 定义可选命令行覆盖写入函数。
    if value is not None:  # 只有用户显式传入参数时才覆盖配置。
        config[key] = value  # 写入顶层配置键。


def build_arg_parser() -> argparse.ArgumentParser:  # 定义统一命令行参数解析器。
    parser = argparse.ArgumentParser(allow_abbrev=False)  # 禁止参数缩写，避免超算脚本中误解析。
    parser.add_argument("--config", type=str, required=True, help="主配置 YAML 路径。")  # 添加主配置文件路径参数。
    parser.add_argument("--dataset_config_path", type=str, default="dataset_config_public02.yaml", help="数据配置 YAML 路径。")  # 添加数据配置路径参数。
    parser.add_argument("--loss_config_path", type=str, default="loss_config_public02.yaml", help="损失配置 YAML 路径。")  # 添加 loss 配置路径参数。
    parser.add_argument("--mask_config_path", type=str, default="masking_config_public02.yaml", help="masking 配置 YAML 路径。")  # 添加 masking 配置路径参数。
    parser.add_argument("--debug", type=parse_bool, default=None, help="是否启用 debug 冒烟测试模式。")  # 添加 debug 模式开关。
    parser.add_argument("--device", type=str, default=None, help="单卡训练设备，例如 cuda:0。")  # 添加单卡设备覆盖参数。
    parser.add_argument("--distributed", type=parse_bool, default=None, help="是否显式启用 DDP 分布式训练。")  # 添加 DDP 开关，默认单卡配置关闭。
    parser.add_argument("--model_size", type=str, default=None, help="覆盖模型规模，可选 tiny/base/esfm_like。")  # 添加模型规模覆盖参数。
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练 epoch 数。")  # 添加 epoch 数覆盖参数。
    parser.add_argument("--max_steps", type=int, default=None, help="覆盖最大优化器 step 数，0 表示不限制。")  # 添加 max_steps 覆盖参数，用于短跑 sweep。
    parser.add_argument("--batch_size", type=int, default=None, help="覆盖单 GPU batch size。")  # 添加单卡 batch size 覆盖参数。
    parser.add_argument("--effective_batch_size", type=int, default=None, help="覆盖记录用 effective batch size。")  # 添加 effective batch 覆盖参数。
    parser.add_argument("--num_workers", type=int, default=None, help="覆盖 DataLoader worker 数。")  # 添加 worker 数覆盖参数。
    parser.add_argument("--prefetch_factor", type=int, default=None, help="覆盖每个 worker 的预取 batch 数。")  # 添加预取因子覆盖参数。
    parser.add_argument("--pin_memory", type=parse_bool, default=None, help="覆盖 DataLoader pin_memory。")  # 添加 pin_memory 覆盖参数。
    parser.add_argument("--persistent_workers", type=parse_bool, default=None, help="覆盖 DataLoader persistent_workers。")  # 添加 persistent worker 覆盖参数。
    parser.add_argument("--precision", type=str, default=None, choices=["fp32", "bf16", "fp16"], help="覆盖训练精度。")  # 添加 AMP 精度覆盖参数。
    parser.add_argument("--channels_last", type=parse_bool, default=None, help="是否启用 channels_last 内存格式。")  # 添加 channels_last 覆盖参数。
    parser.add_argument("--torch_compile", type=parse_bool, default=None, help="是否启用 torch.compile。")  # 添加 torch.compile 开关。
    parser.add_argument("--torch_compile_mode", type=str, default=None, help="覆盖 torch.compile 模式，例如 max-autotune。")  # 添加 compile 模式覆盖参数。
    parser.add_argument("--grad_accum_steps", type=int, default=None, help="覆盖梯度累积步数。")  # 添加梯度累积覆盖参数。
    parser.add_argument("--learning_rate", type=float, default=None, help="覆盖 AdamW 学习率。")  # 添加学习率覆盖参数，用于 LR sweep。
    parser.add_argument("--weight_decay", type=float, default=None, help="覆盖 AdamW weight_decay。")  # 添加权重衰减覆盖参数。
    parser.add_argument("--warmup_steps", type=int, default=None, help="覆盖 scheduler warmup step 数。")  # 添加 warmup 覆盖参数。
    parser.add_argument("--grad_clip_norm", type=float, default=None, help="覆盖梯度裁剪阈值，0 表示关闭。")  # 添加梯度裁剪覆盖参数。
    parser.add_argument("--patch_size", type=int, default=None, help="覆盖模型 patch size，用于 tile/patch sweep。")  # 添加 patch size 覆盖参数。
    parser.add_argument("--allow_resume", type=parse_bool, default=None, help="是否允许从本项目 checkpoint 恢复训练。")  # 添加恢复训练许可开关。
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="本项目训练产生的 checkpoint 路径。")  # 添加恢复训练路径参数。
    parser.add_argument("--checkpoint", type=str, default=None, help="推理时显式指定本项目训练 checkpoint。")  # 添加推理 checkpoint 路径参数。
    parser.add_argument("--NUM_ROLLOUT_STEPS", type=int, default=None, help="rollout 推理步数。")  # 添加 rollout 步数参数。
    parser.add_argument("--limit_train_batches", type=int, default=None, help="限制每个 epoch 的训练 batch 数。")  # 添加训练 batch 限制参数。
    parser.add_argument("--limit_val_batches", type=int, default=None, help="限制每个 epoch 的验证 batch 数。")  # 添加验证 batch 限制参数。
    parser.add_argument("--accelerator", type=str, default=None, help="运行设备类别，H100 环境应为 gpu，旧 npu 配置会被拒绝。")  # 添加设备类别覆盖参数。
    parser.add_argument("--device_type", type=str, default=None, help="PyTorch 设备类型，H100 环境应为 cuda，旧 npu 配置会被拒绝。")  # 添加 PyTorch 设备类型覆盖参数。
    return parser  # 返回构建好的解析器。


def _normalize_precision_policy(config: Dict[str, Any]) -> None:  # 定义 H100 精度配置归一化函数。
    precision_node = config.get("precision", "bf16")  # 读取 precision 配置，可能是字符串或字典。
    if isinstance(precision_node, dict):  # 如果用户使用了新的嵌套 precision 配置。
        config["precision_settings"] = dict(precision_node)  # 保留原始嵌套配置，便于写入日志和 summary。
        amp_enabled = bool(precision_node.get("amp", True))  # 读取是否启用 AMP。
        amp_dtype = str(precision_node.get("amp_dtype", "bf16")).lower()  # 读取 AMP dtype，H100 默认 bf16。
        config["precision"] = amp_dtype if amp_enabled else "fp32"  # 将训练入口使用的精度扁平化为字符串。
        config["allow_tf32"] = bool(precision_node.get("allow_tf32", config.get("allow_tf32", True)))  # 同步 TF32 开关。
        config["float32_matmul_precision"] = str(precision_node.get("matmul_precision", config.get("float32_matmul_precision", "high")))  # 同步 matmul 精度策略。
        config["channels_last"] = bool(precision_node.get("channels_last", config.get("channels_last", True)))  # 同步 channels_last 开关。
        config["torch_compile"] = bool(precision_node.get("compile", config.get("torch_compile", False)))  # 同步 torch.compile 开关。
        config["torch_compile_mode"] = str(precision_node.get("compile_mode", config.get("torch_compile_mode", "max-autotune")))  # 同步 compile mode。
    else:  # 如果 precision 是旧版字符串配置。
        config["precision"] = str(precision_node).lower()  # 标准化精度字符串。
        config.setdefault("precision_settings", {"amp": config["precision"] != "fp32", "amp_dtype": config["precision"], "allow_tf32": config.get("allow_tf32", True), "matmul_precision": config.get("float32_matmul_precision", "high"), "channels_last": config.get("channels_last", False), "compile": config.get("torch_compile", False), "compile_mode": config.get("torch_compile_mode", "reduce-overhead")})  # 生成兼容嵌套精度配置。


def _normalize_hardware_policy(config: Dict[str, Any]) -> None:  # 定义单卡 H100 硬件配置归一化函数。
    hardware = config.get("hardware", {}) if isinstance(config.get("hardware", {}), dict) else {}  # 读取硬件配置字典。
    config["gpu"] = str(hardware.get("gpu", config.get("gpu", "H100_80GB")))  # 写入 GPU 型号说明。
    config["single_gpu"] = bool(hardware.get("single_gpu", config.get("single_gpu", False)))  # 写入是否单卡训练。
    config["device"] = str(hardware.get("device", config.get("device", "cuda:0")))  # 写入单卡默认设备。
    config["target_memory_utilization"] = float(hardware.get("target_memory_utilization", config.get("target_memory_utilization", 0.88)))  # 写入目标显存利用率。
    config["max_memory_utilization"] = float(hardware.get("max_memory_utilization", config.get("max_memory_utilization", 0.94)))  # 写入最大显存利用率硬约束。
    config["min_free_memory_gb"] = float(hardware.get("min_free_memory_gb", config.get("min_free_memory_gb", 4.0)))  # 写入最小保留空闲显存。
    config["benchmark_steps"] = int(hardware.get("benchmark_steps", config.get("benchmark_steps", 30)))  # 写入 benchmark step 数。
    config["warmup_steps_for_benchmark"] = int(hardware.get("warmup_steps", config.get("warmup_steps_for_benchmark", 10)))  # 写入 benchmark warmup step 数。
    if config["single_gpu"]:  # 如果配置要求单卡训练。
        config["distributed"] = bool(config.get("distributed", False))  # 默认保持分布式关闭，只有显式 distributed=true 才开启。


def _normalize_optimizer_scheduler(config: Dict[str, Any]) -> None:  # 定义 optimizer/scheduler 嵌套配置扁平化函数。
    optimizer = config.get("optimizer", {}) if isinstance(config.get("optimizer", {}), dict) else {}  # 读取 optimizer 配置字典。
    scheduler = config.get("scheduler", {}) if isinstance(config.get("scheduler", {}), dict) else {}  # 读取 scheduler 配置字典。
    training = config.get("training", {}) if isinstance(config.get("training", {}), dict) else {}  # 读取 training 配置字典。
    if optimizer:  # 如果提供 optimizer 嵌套配置。
        config["optimizer_name"] = str(optimizer.get("name", config.get("optimizer_name", "AdamW")))  # 写入优化器名称。
        if optimizer.get("lr") not in [None, "auto_from_lr_sweep"]:  # 如果 lr 不是 auto 占位。
            config["learning_rate"] = float(optimizer.get("lr"))  # 使用配置中的显式学习率。
        config["weight_decay"] = float(optimizer.get("weight_decay", config.get("weight_decay", 0.0001))) if optimizer.get("weight_decay") != "auto_from_sweep" else config.get("weight_decay", 0.0001)  # 写入 weight_decay，auto 时保留已有值。
        config["opt_betas"] = list(optimizer.get("betas", config.get("opt_betas", [0.9, 0.95])))  # 写入 AdamW betas。
        config["opt_eps"] = float(optimizer.get("eps", config.get("opt_eps", 1.0e-8)))  # 写入 AdamW eps。
    if scheduler:  # 如果提供 scheduler 嵌套配置。
        config["scheduler_name"] = str(scheduler.get("name", config.get("scheduler_name", "cosine")))  # 写入 scheduler 名称。
        config["warmup_steps"] = int(scheduler.get("warmup_steps", config.get("warmup_steps", 1000))) if scheduler.get("warmup_steps") != "auto_from_sweep" else config.get("warmup_steps", 1000)  # 写入 warmup steps。
        config["min_lr_ratio"] = float(scheduler.get("min_lr_ratio", config.get("min_lr_ratio", 0.05)))  # 写入最小学习率比例。
    if training:  # 如果提供 training 嵌套配置。
        if training.get("batch_size") not in [None, "auto_from_h100_sweep"]:  # 如果 batch_size 不是 auto 占位。
            config["batch_size"] = int(training.get("batch_size"))  # 写入单 GPU batch size。
        config["effective_batch_size"] = int(training.get("effective_batch_size", config.get("effective_batch_size", config.get("batch_size", 1)))) if training.get("effective_batch_size") not in [None, "batch_size"] else int(config.get("batch_size", 1))  # 写入 effective batch size。
        config["grad_accum_steps"] = int(training.get("gradient_accumulation_steps", config.get("grad_accum_steps", 1)))  # 写入梯度累积步数。
        config["epochs"] = int(training.get("max_epochs", config.get("epochs", 1))) if training.get("max_epochs") not in [None, "keep_existing_or_config"] else int(config.get("epochs", 1))  # 写入最大 epoch。
        config["max_steps"] = int(training.get("max_steps", config.get("max_steps", 0))) if training.get("max_steps") not in [None, "keep_existing_or_config"] else int(config.get("max_steps", 0))  # 写入最大 step。
        if training.get("grad_clip_norm") not in [None, "auto_from_sweep"]:  # 如果梯度裁剪不是 auto 占位。
            config["grad_clip_norm"] = float(training.get("grad_clip_norm"))  # 写入梯度裁剪阈值。
        config["log_interval"] = int(training.get("log_every_n_steps", config.get("log_interval", 20)))  # 写入日志间隔。
        config["validate_every_n_epochs"] = int(training.get("validate_every_n_epochs", config.get("validate_every_n_epochs", 1)))  # 写入验证频率。
        config["save_every_n_epochs"] = int(training.get("save_every_n_epochs", config.get("save_every_n_epochs", 1)))  # 写入保存频率。


def normalize_device_policy(config: Dict[str, Any]) -> None:  # 定义运行设备配置归一化函数，用于把旧 NPU 参数改为 GPU/CUDA 语义。
    accelerator = str(config.get("accelerator", "gpu")).strip().lower()  # 读取设备类别，默认使用 gpu。
    device_type = str(config.get("device_type", "cuda")).strip().lower()  # 读取 PyTorch 设备类型，默认使用 cuda。
    backend = str(config.get("distributed_backend", "nccl")).strip().lower()  # 读取分布式后端，H100 CUDA 默认 nccl。
    if accelerator in FORBIDDEN_ACCELERATORS:  # 如果用户或旧配置仍然写了 npu/ascend。
        raise ValueError("检测到 accelerator=npu/ascend；本项目已改为 NVIDIA H100，请改为 accelerator=gpu。")  # 给出明确修改建议。
    if device_type in FORBIDDEN_ACCELERATORS:  # 如果 PyTorch device_type 仍然写了 npu。
        raise ValueError("检测到 device_type=npu/ascend；本项目已改为 CUDA，请改为 device_type=cuda。")  # 给出明确修改建议。
    if backend in FORBIDDEN_BACKENDS:  # 如果分布式后端仍然写了 HCCL。
        raise ValueError("检测到 distributed_backend=hccl；NVIDIA GPU 分布式训练请使用 distributed_backend=nccl。")  # 拒绝 NPU HCCL 后端。
    if accelerator not in {"gpu", "cuda", "cpu"}:  # 如果设备类别不是安全值。
        raise ValueError(f"未知 accelerator={accelerator}；本项目支持 gpu/cuda/cpu，不支持 npu。")  # 抛出清晰错误。
    if device_type not in {"cuda", "gpu", "cpu"}:  # 如果设备类型不是安全值。
        raise ValueError(f"未知 device_type={device_type}；本项目支持 cuda/gpu/cpu，不支持 npu。")  # 抛出清晰错误。
    if backend not in {"nccl", "gloo", "mpi"}:  # 如果后端不是 PyTorch 常见安全后端。
        raise ValueError(f"未知 distributed_backend={backend}；单节点 H100 推荐 nccl。")  # 抛出清晰错误。
    config["accelerator"] = "gpu" if accelerator == "cuda" else accelerator  # 统一设备类别为 gpu/cpu，cuda 归一化为 gpu。
    config["device_type"] = "cuda" if device_type == "gpu" else device_type  # 统一 PyTorch 设备类型为 cuda/cpu，gpu 归一化为 cuda。
    config["distributed_backend"] = backend  # 写回小写分布式后端，避免后续大小写不一致。


def normalize_training_config(config: Dict[str, Any]) -> Dict[str, Any]:  # 定义完整训练配置规范化函数。
    _normalize_precision_policy(config)  # 将嵌套 precision 规范化为训练入口可直接使用的字段。
    _normalize_hardware_policy(config)  # 将嵌套 hardware 规范化为单卡 H100 字段。
    _normalize_optimizer_scheduler(config)  # 将 optimizer/scheduler/training 嵌套配置扁平化。
    normalize_device_policy(config)  # 校验并归一化 gpu/cuda/nccl 设备参数，显式拒绝 npu/hccl。
    return config  # 返回规范化后的配置。


def load_config_from_paths(config_path: str, dataset_config_path: str = "dataset_config_public02.yaml", loss_config_path: str = "loss_config_public02.yaml", mask_config_path: str = "masking_config_public02.yaml") -> Dict[str, Any]:  # 定义脚本复用的配置加载函数。
    config = load_yaml(config_path)  # 读取主配置文件。
    dataset_config = load_yaml(dataset_config_path)  # 读取数据配置文件。
    loss_config = load_yaml(loss_config_path)  # 读取 loss 配置文件。
    mask_config = load_yaml(mask_config_path)  # 读取 masking 配置文件。
    config = deep_update(config, {"dataset": dataset_config})  # 将数据配置挂载到 config.dataset。
    config = deep_update(config, {"loss": loss_config.get("loss", loss_config)})  # 将 loss 配置挂载到 config.loss。
    config = deep_update(config, {"masking": mask_config.get("masking", mask_config)})  # 将 masking 配置挂载到 config.masking。
    return normalize_training_config(config)  # 返回规范化后的合并配置。


def load_all_configs(args: argparse.Namespace) -> Dict[str, Any]:  # 定义加载和合并所有配置的函数。
    config = load_config_from_paths(args.config, args.dataset_config_path, args.loss_config_path, args.mask_config_path)  # 先按路径加载并规范化配置。
    optional_override(config, "debug", args.debug)  # 根据命令行覆盖 debug。
    optional_override(config, "device", args.device)  # 根据命令行覆盖单卡设备。
    optional_override(config, "distributed", args.distributed)  # 根据命令行覆盖是否启用 DDP。
    optional_override(config, "model_size", args.model_size)  # 根据命令行覆盖模型规模。
    optional_override(config, "epochs", args.epochs)  # 根据命令行覆盖 epoch 数。
    optional_override(config, "max_steps", args.max_steps)  # 根据命令行覆盖最大优化器 step 数。
    optional_override(config, "batch_size", args.batch_size)  # 根据命令行覆盖单卡 batch size。
    optional_override(config, "effective_batch_size", args.effective_batch_size)  # 根据命令行覆盖 effective batch size。
    optional_override(config, "num_workers", args.num_workers)  # 根据命令行覆盖 DataLoader worker 数。
    optional_override(config, "prefetch_factor", args.prefetch_factor)  # 根据命令行覆盖 prefetch_factor。
    optional_override(config, "pin_memory", args.pin_memory)  # 根据命令行覆盖 pin_memory。
    optional_override(config, "persistent_workers", args.persistent_workers)  # 根据命令行覆盖 persistent_workers。
    optional_override(config, "precision", args.precision)  # 根据命令行覆盖混合精度。
    optional_override(config, "channels_last", args.channels_last)  # 根据命令行覆盖 channels_last。
    optional_override(config, "torch_compile", args.torch_compile)  # 根据命令行覆盖 torch.compile 开关。
    optional_override(config, "torch_compile_mode", args.torch_compile_mode)  # 根据命令行覆盖 torch.compile 模式。
    optional_override(config, "grad_accum_steps", args.grad_accum_steps)  # 根据命令行覆盖梯度累积步数。
    optional_override(config, "learning_rate", args.learning_rate)  # 根据命令行覆盖学习率。
    optional_override(config, "weight_decay", args.weight_decay)  # 根据命令行覆盖 weight_decay。
    optional_override(config, "warmup_steps", args.warmup_steps)  # 根据命令行覆盖 warmup_steps。
    optional_override(config, "grad_clip_norm", args.grad_clip_norm)  # 根据命令行覆盖梯度裁剪阈值。
    optional_override(config, "patch_size", args.patch_size)  # 根据命令行覆盖 patch size。
    optional_override(config, "allow_resume", args.allow_resume)  # 根据命令行覆盖恢复训练许可。
    optional_override(config, "resume_from_checkpoint", args.resume_from_checkpoint)  # 根据命令行覆盖恢复训练路径。
    optional_override(config, "limit_train_batches", args.limit_train_batches)  # 根据命令行覆盖训练 batch 限制。
    optional_override(config, "limit_val_batches", args.limit_val_batches)  # 根据命令行覆盖验证 batch 限制。
    optional_override(config, "accelerator", args.accelerator)  # 根据命令行覆盖设备类别，并在下方统一校验不允许 npu。
    optional_override(config, "device_type", args.device_type)  # 根据命令行覆盖 PyTorch 设备类型，并在下方统一校验不允许 npu。
    if args.NUM_ROLLOUT_STEPS is not None:  # 如果命令行提供 rollout 步数。
        config.setdefault("inference", {})["num_rollout_steps"] = args.NUM_ROLLOUT_STEPS  # 写入推理配置。
    if args.checkpoint is not None:  # 如果命令行提供推理 checkpoint。
        config.setdefault("inference", {})["checkpoint"] = args.checkpoint  # 写入推理 checkpoint。
    return normalize_training_config(config)  # 再次规范化，确保命令行覆盖后的嵌套/扁平字段一致。


def assert_not_remote(path: str, field_name: str) -> None:  # 定义本地路径安全校验函数。
    if any(str(path).startswith(prefix) for prefix in FORBIDDEN_REMOTE_PREFIXES):  # 检查路径是否是远程地址。
        raise ValueError(f"禁止 {field_name} 使用远程路径或模型仓库地址：{path}")  # 拒绝远程下载或外部模型。


def validate_weight_policy(config: Dict[str, Any], rank: int = 0, allow_inference_checkpoint: bool = False) -> None:  # 定义权重加载安全策略校验函数。
    defaults = {"pretrained": False, "checkpoint": None, "load_backbone": False, "load_encoder": False, "load_model": False, "hf_model": None, "weights": None, "ckpt_path": None}  # 定义必须保持禁用的预训练相关键。
    for key, default_value in defaults.items():  # 遍历每个敏感键。
        value = config.get(key, default_value)  # 读取配置值，缺省使用安全默认。
        if value not in [default_value, None, False, "", "null", "None"]:  # 判断是否出现非安全值。
            raise ValueError(f"禁止使用外部权重：配置项 {key}={value} 不符合从零训练要求。")  # 抛出中文错误。
        config[key] = default_value  # 强制写回安全值，防止下游误用。
    resume_path = config.get("resume_from_checkpoint")  # 读取恢复训练路径。
    allow_resume = bool(config.get("allow_resume", False))  # 读取是否允许恢复本项目训练。
    if resume_path in [None, "", "null", "None"]:  # 如果没有恢复路径。
        config["resume_from_checkpoint"] = None  # 标准化为空。
    elif not allow_resume:  # 如果给了路径但没有显式允许恢复。
        raise ValueError("检测到 resume_from_checkpoint，但 allow_resume=false；为防止误加载外部权重已拒绝运行。")  # 防止误加载。
    else:  # 如果允许恢复训练。
        assert_not_remote(str(resume_path), "resume_from_checkpoint")  # 校验恢复路径不是远程地址。
        if not os.path.exists(str(resume_path)):  # 检查本地 checkpoint 是否存在。
            raise FileNotFoundError(f"恢复训练 checkpoint 不存在：{resume_path}")  # 给出明确错误。
    inference_ckpt = config.get("inference", {}).get("checkpoint")  # 读取推理 checkpoint 路径。
    if inference_ckpt not in [None, "", "null", "None"]:  # 如果配置了推理 checkpoint。
        if not allow_inference_checkpoint:  # 如果当前入口不允许推理 checkpoint。
            raise ValueError("训练入口不允许 inference.checkpoint；请仅在 inference.py 或 evaluate.py 中使用。")  # 防止训练误加载。
        assert_not_remote(str(inference_ckpt), "inference.checkpoint")  # 校验推理路径不是远程地址。
    if rank == 0:  # 仅 rank 0 输出验收所需日志。
        print("pretrained = false", flush=True)  # 打印禁用预训练状态。
        print("checkpoint = null", flush=True)  # 打印禁用外部 checkpoint 状态。
        print("resume_from_checkpoint = null" if config.get("resume_from_checkpoint") is None else f"resume_from_checkpoint = {config.get('resume_from_checkpoint')}", flush=True)  # 打印恢复训练状态。
        print("从随机初始化开始训练" if config.get("resume_from_checkpoint") is None else "从本项目 checkpoint 恢复训练", flush=True)  # 打印初始化策略。
        print("未加载任何外部权重", flush=True)  # 打印外部权重禁用确认。
        print(f"accelerator = {config.get('accelerator', 'gpu')}", flush=True)  # 打印 GPU 设备类别，确认没有使用 NPU 参数。
        print(f"device_type = {config.get('device_type', 'cuda')}", flush=True)  # 打印 CUDA 设备类型，确认没有使用 NPU 参数。
        print(f"single_gpu = {config.get('single_gpu', False)}", flush=True)  # 打印是否单卡模式。
        print(f"device = {config.get('device', 'cuda:0')}", flush=True)  # 打印当前默认设备字符串。


def ensure_dirs(config: Dict[str, Any], keys: Iterable[str] = ("log_dir", "checkpoint_dir", "tensorboard_dir", "prediction_dir", "performance_log_dir")) -> None:  # 定义创建输出目录的函数。
    for key in keys:  # 遍历需要创建的目录配置键。
        path = config.get(key)  # 读取目录路径。
        if path:  # 如果路径非空。
            os.makedirs(str(path), exist_ok=True)  # 创建目录，已存在时不报错。
