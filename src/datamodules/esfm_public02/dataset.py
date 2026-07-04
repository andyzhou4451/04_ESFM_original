import calendar  # 导入 calendar 模块，用于把 UTC datetime 稳定转换为 Unix 时间戳。
import os  # 导入操作系统模块，用于检查归一化统计文件是否存在。
from datetime import timedelta  # 导入 timedelta，用于计算预报目标时刻。
from typing import Dict, List, Optional, Sequence, Tuple  # 导入类型注解，用于描述数据集配置和张量字段。

import numpy as np  # 导入 NumPy，用于数组归一化、缺测判断和融合观测。
import torch  # 导入 PyTorch，用于构造训练样本张量。
from torch.utils.data import Dataset  # 导入 Dataset 基类，用于实现 PyTorch 数据集。

from .era5_nested_reader import ERA5NestedReader, TARGET_TQ13  # 导入 ERA5 嵌套读取器和默认 t/q 13 层变量。
from .obs_alias import normalize_sensor_list  # 导入观测源 alias 标准化函数。
from .observation_reader import ObservationReader, read_gridded_arrays_at_time  # 导入观测读取器和网格观测读取辅助函数。


class ScaleNormalizer:  # 定义 ERA5 逐变量归一化工具。
    def __init__(self, scale_dir: Optional[str], variable_names: Sequence[str], enabled: bool = True, require_scale: bool = False) -> None:  # 初始化归一化工具。
        self.variable_names = list(variable_names)  # 保存变量名顺序，确保 mean/std 与通道顺序一致。
        self.enabled = bool(enabled)  # 保存是否启用归一化。
        self.require_scale = bool(require_scale)  # 保存缺少统计量时是否直接报错。
        self.mean = np.zeros((len(self.variable_names), 1, 1), dtype=np.float32)  # 默认 mean 为 0，保证无统计量时可回退。
        self.std = np.ones((len(self.variable_names), 1, 1), dtype=np.float32)  # 默认 std 为 1，保证无统计量时可回退。
        if self.enabled:  # 如果启用归一化。
            self._load(scale_dir)  # 尝试从 scale_dir 读取 mean/std。

    def _load_npz_values(self, path: str, default: float) -> np.ndarray:  # 定义读取单个 npz 统计文件的函数。
        values = np.full((len(self.variable_names),), float(default), dtype=np.float32)  # 初始化默认统计量数组。
        with np.load(path) as payload:  # 打开 npz 文件。
            for index, name in enumerate(self.variable_names):  # 遍历变量名和通道索引。
                if name in payload.files:  # 如果 npz 中存在该变量统计量。
                    values[index] = float(np.asarray(payload[name]).reshape(-1)[0])  # 读取标量统计量。
        return values.reshape(len(self.variable_names), 1, 1)  # 返回可广播到 [C,H,W] 的统计量。

    def _load(self, scale_dir: Optional[str]) -> None:  # 定义从目录加载 mean/std 的函数。
        if not scale_dir:  # 如果没有提供 scale_dir。
            if self.require_scale:  # 如果要求必须有统计量。
                raise FileNotFoundError("normalize_era5=true 且 require_scale=true，但未配置 scale_dir。")  # 抛出清晰错误。
            print("未配置 scale_dir，ERA5 归一化回退为 mean=0/std=1。", flush=True)  # 打印回退说明。
            return  # 结束加载。
        mean_path = os.path.join(str(scale_dir), "normalize_mean.npz")  # 构造 mean 统计文件路径。
        std_path = os.path.join(str(scale_dir), "normalize_std.npz")  # 构造 std 统计文件路径。
        if not os.path.exists(mean_path) or not os.path.exists(std_path):  # 如果 mean 或 std 文件缺失。
            message = f"归一化统计文件缺失：{mean_path} 或 {std_path}；请先运行 tools/generate_era5_mean_std.py。"  # 构造中文提示。
            if self.require_scale:  # 如果配置要求必须存在统计量。
                raise FileNotFoundError(message)  # 直接报错阻止正式训练使用未归一化数据。
            print(message + " 当前回退为 mean=0/std=1。", flush=True)  # 打印回退说明。
            return  # 结束加载。
        self.mean = self._load_npz_values(mean_path, 0.0)  # 读取 mean 统计量。
        self.std = np.maximum(self._load_npz_values(std_path, 1.0), 1e-6)  # 读取 std 统计量并设置下限防止除零。

    def normalize(self, array: np.ndarray) -> np.ndarray:  # 定义归一化数组的方法。
        if not self.enabled:  # 如果未启用归一化。
            return array.astype(np.float32)  # 仅转换为 float32 返回。
        return ((array.astype(np.float32) - self.mean) / self.std).astype(np.float32)  # 对 [C,H,W] 执行逐通道 z-score 归一化。

    def denormalize_tensor(self, tensor: torch.Tensor) -> torch.Tensor:  # 定义反归一化 PyTorch 张量的方法。
        if not self.enabled:  # 如果未启用归一化。
            return tensor  # 直接返回原张量。
        mean = torch.as_tensor(self.mean, dtype=tensor.dtype, device=tensor.device).view(1, -1, 1, 1)  # 将 mean 转成可广播张量。
        std = torch.as_tensor(self.std, dtype=tensor.dtype, device=tensor.device).view(1, -1, 1, 1)  # 将 std 转成可广播张量。
        return tensor * std + mean  # 返回物理量尺度张量。


class Public02ESFMDataset(Dataset):  # 定义 public02 数据集，支持 ERA5 预报和可选观测融合。
    def __init__(self, cfg: Dict[str, object], split: str = "train") -> None:  # 初始化数据集。
        self.cfg = cfg  # 保存完整配置，便于后续读取参数。
        self.split = split  # 保存数据划分名称。
        paths = cfg.get("paths", {})  # 读取路径配置字典。
        self.era5_dir = str(paths.get("era5_dir"))  # 读取 ERA5 嵌套目录根路径。
        self.obs_dir = str(paths.get("obs_dir"))  # 读取观测数据根目录。
        self.scale_dir = paths.get("scale_dir")  # 读取归一化统计目录。
        self.strict = bool(cfg.get("strict_era5", True))  # 读取 ERA5 缺失文件 strict 行为。
        self.target_vars: List[str] = list(cfg.get("target_vars", TARGET_TQ13))  # 读取目标变量列表。
        self.input_vars: List[str] = list(cfg.get("input_vars", self.target_vars))  # 读取输入变量列表。
        self.lead_hours = int(cfg.get("lead_time_hours", 6))  # 读取预报时效小时数。
        self.debug = bool(cfg.get("debug", False))  # 读取 debug 模式开关。
        if self.debug:  # 如果处于 debug 冒烟模式。
            self.max_samples = int(cfg.get("debug_max_samples", 8))  # 仅 debug 时使用 debug_max_samples 截断样本，避免正式训练误只用 8 个样本。
        else:  # 如果处于正式训练、验证或测试模式。
            configured_max_samples = int(cfg.get("max_samples", 0))  # 读取正式模式可选样本上限，0 表示不限制。
            self.max_samples = configured_max_samples if configured_max_samples > 0 else 10**12  # 正式模式默认不限制样本数量，修复旧配置 debug_max_samples 误生效问题。
        self.sensors = normalize_sensor_list(cfg.get("obs_list", ["atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]), require_all=True)  # 标准化并校验观测源列表。
        self.fuse_same_shape_observations = bool(cfg.get("fuse_same_shape_observations", False))  # 读取是否融合与 ERA5 同形状的网格观测。
        self.scan_observations = bool(cfg.get("scan_observations_for_training", False))  # 读取训练阶段是否扫描观测目录。
        self.era5 = ERA5NestedReader(self.era5_dir, index_path=cfg.get("era5_index_path"), strict=self.strict, mmap_mode=cfg.get("npy_mmap_mode"))  # 创建 ERA5 嵌套读取器。
        self.era5.ensure_index()  # 确保 ERA5 索引可用。
        self.obs_reader = ObservationReader(self.obs_dir, self.sensors)  # 创建观测读取器。
        if self.scan_observations:  # 如果显式要求训练时扫描观测。
            self.obs_reader.scan(max_files_per_sensor=1000 if self.debug else None)  # 建立观测时间索引，debug 时限制扫描文件数。
        self.input_normalizer = ScaleNormalizer(self.scale_dir, self.input_vars, enabled=bool(cfg.get("normalize_era5", True)), require_scale=bool(cfg.get("require_scale", False)))  # 创建输入变量归一化器。
        self.target_normalizer = ScaleNormalizer(self.scale_dir, self.target_vars, enabled=bool(cfg.get("normalize_era5", True)), require_scale=bool(cfg.get("require_scale", False)))  # 创建目标变量归一化器。
        self.times = self._build_times()  # 构造当前 split 可用样本时刻列表。
        if len(self.times) == 0:  # 如果没有任何可用样本。
            raise RuntimeError(f"split={split} 没有可用样本，请检查 ERA5 完整性、年份划分和 lead_time_hours。")  # 抛出清晰错误。

    def _build_times(self) -> List[object]:  # 定义构建样本时间列表的方法。
        all_times = self.era5.available_times()  # 获取 ERA5 索引中的全部时刻。
        split_years = self.cfg.get("splits", {}).get(self.split, None)  # 读取当前 split 的年份范围。
        if split_years is not None:  # 如果配置了年份范围。
            start_year, end_year = int(split_years[0]), int(split_years[1])  # 读取左闭右开年份边界。
            all_times = [time for time in all_times if start_year <= time.year < end_year]  # 按年份过滤时次。
        selected = []  # 初始化可用样本时刻列表。
        for target_time in all_times:  # 遍历每个候选输入时刻。
            forecast_time = target_time + timedelta(hours=self.lead_hours)  # 计算对应目标时刻。
            input_ok, _ = self.era5.check_complete(target_time, self.input_vars)  # 检查输入变量是否完整。
            target_ok, _ = self.era5.check_complete(forecast_time, self.target_vars)  # 检查目标变量是否完整。
            if input_ok and target_ok:  # 如果输入和目标都完整。
                selected.append(target_time)  # 将该时刻加入样本列表。
            if len(selected) >= self.max_samples:  # 如果达到样本上限。
                break  # 提前停止扫描。
        return selected  # 返回当前 split 可用样本时刻。

    def __len__(self) -> int:  # 定义数据集长度函数。
        return len(self.times)  # 返回可用样本数量。

    def _fuse_observations(self, x_np: np.ndarray, target_time) -> np.ndarray:  # 定义同网格观测融合函数。
        if not self.fuse_same_shape_observations or not self.scan_observations:  # 如果未启用融合或未建立观测索引。
            return x_np  # 直接返回 ERA5 输入。
        for sensor in self.sensors:  # 遍历每个具体观测源。
            arrays = read_gridded_arrays_at_time(self.obs_reader, sensor, target_time, tuple(x_np.shape[-2:]))  # 读取该时次可直接网格化的观测数组。
            for obs_array in arrays:  # 遍历该传感器可用观测数组。
                if obs_array.shape[0] == x_np.shape[0]:  # 仅融合通道数与 ERA5 输入完全一致的数组，避免臆造字段映射。
                    obs_mask = np.isfinite(obs_array)  # 根据观测有限值构造 mask。
                    x_np = np.where(obs_mask, obs_array, x_np)  # 用真实观测覆盖 ERA5 背景场对应位置。
        return x_np  # 返回融合后的输入数组。

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:  # 定义读取单个训练样本的方法。
        target_time = self.times[index]  # 获取当前样本输入时刻 t0。
        forecast_time = target_time + timedelta(hours=self.lead_hours)  # 计算目标时刻 t0+lead。
        x_np = self.era5.read_time(target_time, self.input_vars, strict=self.strict)  # 读取输入 ERA5 场 [C,H,W]。
        y_np = self.era5.read_time(forecast_time, self.target_vars, strict=self.strict)  # 读取目标 ERA5 场 [C,H,W]。
        if x_np is None or y_np is None:  # 如果 strict=false 且运行时遇到缺失。
            raise RuntimeError("数据集初始化阶段应已跳过缺失样本，运行时不应返回 None。")  # 抛出错误避免静默训练。
        x_np = self._fuse_observations(x_np, target_time)  # 可选融合真实同网格观测。
        x_mask_np = np.isfinite(x_np).astype(np.float32)  # 根据输入有限值构造观测可用性 mask。
        y_mask_np = np.isfinite(y_np).astype(np.float32)  # 根据目标有限值构造监督 mask。
        x_np = self.input_normalizer.normalize(x_np)  # 对输入 ERA5/观测融合场执行逐变量归一化。
        y_np = self.target_normalizer.normalize(y_np)  # 对目标 ERA5 场执行逐变量归一化。
        x_np = np.nan_to_num(x_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)  # 将网络输入中的非有限值置 0，真实缺测由 mask 表示。
        y_np = np.nan_to_num(y_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)  # 将目标非有限值置 0，loss 会使用 y_mask 忽略。
        unix_time = calendar.timegm(target_time.timetuple())  # 将 naive UTC datetime 稳定转换为 Unix 秒数。
        sample = {"x": torch.from_numpy(x_np), "x_mask": torch.from_numpy(x_mask_np), "y": torch.from_numpy(y_np), "y_mask": torch.from_numpy(y_mask_np), "target_time_unix": torch.tensor(float(unix_time), dtype=torch.float64), "lead_hours": torch.tensor(float(self.lead_hours), dtype=torch.float32), "sample_index": torch.tensor(int(index), dtype=torch.long)}  # 组装 PyTorch 样本字典。
        return sample  # 返回样本。
