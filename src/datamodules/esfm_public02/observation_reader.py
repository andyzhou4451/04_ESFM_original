import os  # 导入操作系统模块，用于路径拼接和目录判断。
import re  # 导入正则模块，用于从文件名或路径中解析时间戳。
from collections import Counter, defaultdict  # 导入计数器和默认字典，用于统计字段和建立时间索引。
from datetime import datetime  # 导入 datetime，用于表示观测文件时间。
from typing import Dict, Iterable, List, Optional, Tuple  # 导入类型注解，提升观测读取代码可读性。

import numpy as np  # 导入 NumPy，用于读取 npy/npz 文件并检查 shape、dtype 和缺测率。

from .obs_alias import normalize_sensor_list, normalize_sensor_name  # 导入观测源 alias 标准化函数。

SENSOR_DIR_CANDIDATES: Dict[str, List[str]] = {  # 定义每个标准观测源可能对应的目录名。
    "atms": ["1batms_merged_npy_1.0deg", "ATMS", "atms"],  # 定义 ATMS 候选目录。
    "amsua": ["1bamsua_merged_npy_1.0deg", "AMSU-A", "AMSUA", "amsua"],  # 定义 AMSU-A 候选目录。
    "mhs": ["1bmhs_merged_npy_1.0deg", "MHS", "mhs"],  # 定义 MHS 候选目录。
    "hrs4": ["1bhrs4_merged_npy_1.0deg", "HIRS4", "HRS4", "hirs4", "hrs4"],  # 定义 HIRS4/HRS4 候选目录。
    "gdas_prebufr": ["GDAS_prebufr_corrected_npy_1.0deg", "GDAS_prepbufr_merged_npy_1.0deg", "GDAS_prebufr_merged_npy_1.0deg", "gdas_prebufr"],  # 定义 GDAS PREBUFR 候选目录。
}  # 候选目录字典结束。

ATMS_PROTECTED_FIELDS = ["satellite_height", "satellite_zenith_angle"]  # 定义必须在检查中保留和报告的 ATMS 辅助字段。

TIME_PATTERNS = [  # 定义多种常见时间字符串解析模式。
    re.compile(r"(?P<date>\d{4}-\d{2}-\d{2})[T_\-/ ](?P<hour>\d{2})[:_\-]?(?P<minute>\d{2})[:_\-]?(?P<second>\d{2})"),  # 匹配 2021-01-01_220000 或 2021-01-01T22:00:00。
    re.compile(r"(?P<date>\d{8})[T_\-]?(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})"),  # 匹配 20210101220000。
    re.compile(r"(?P<date>\d{8})[T_\-]?(?P<hour>\d{2})"),  # 匹配 2021010122。
]  # 时间解析模式列表结束。


def iter_numpy_files(root_dir: str, max_files: Optional[int] = None) -> List[str]:  # 定义受上限控制的递归文件扫描函数，避免 glob 一次性枚举巨大目录。
    paths: List[str] = []  # 初始化文件路径列表。
    for current_root, dirnames, filenames in os.walk(root_dir):  # 使用 os.walk 逐层遍历目录，便于达到上限后提前停止。
        dirnames.sort()  # 对子目录排序，保证不同运行的样例扫描顺序稳定。
        for filename in sorted(filenames):  # 对当前目录文件排序，保证调试输出可复现。
            if not (filename.endswith(".npy") or filename.endswith(".npz")):  # 如果不是 NumPy 数据文件。
                continue  # 跳过非 npy/npz 文件。
            paths.append(os.path.join(current_root, filename))  # 将 NumPy 文件路径加入扫描结果。
            if max_files is not None and len(paths) >= int(max_files):  # 如果达到用户指定的扫描上限。
                return paths  # 立即返回，避免在 NFS 上继续枚举大量文件。
    return paths  # 返回扫描到的全部或截断后的文件列表。


def parse_time_from_path(path: str) -> Optional[datetime]:  # 定义从文件路径中解析观测时间的函数。
    text = path.replace(os.sep, "_")  # 将路径分隔符转为下划线，便于统一正则匹配。
    for pattern in TIME_PATTERNS:  # 遍历所有时间解析模式。
        match = pattern.search(text)  # 尝试在路径文本中匹配时间。
        if match is None:  # 如果当前模式没有匹配。
            continue  # 尝试下一个模式。
        date_text = match.group("date")  # 提取日期字符串。
        hour = match.group("hour")  # 提取小时字符串。
        minute = match.groupdict().get("minute", "00") or "00"  # 提取分钟，缺省为 00。
        second = match.groupdict().get("second", "00") or "00"  # 提取秒，缺省为 00。
        if "-" in date_text:  # 如果日期格式是 YYYY-MM-DD。
            iso_text = f"{date_text}T{hour}:{minute}:{second}"  # 拼接 ISO 格式时间。
        else:  # 如果日期格式是 YYYYMMDD。
            iso_text = f"{date_text[:4]}-{date_text[4:6]}-{date_text[6:8]}T{hour}:{minute}:{second}"  # 转换为 ISO 格式时间。
        try:  # 捕获异常避免坏文件名中断扫描。
            return datetime.fromisoformat(iso_text)  # 返回解析出的 datetime。
        except ValueError:  # 如果拼接出的时间非法。
            return None  # 返回 None 表示无法解析。
    return None  # 所有模式都失败时返回 None。


def load_any_numpy(path: str) -> Dict[str, np.ndarray]:  # 定义读取 npy/npz 为字段字典的函数。
    if path.endswith(".npz"):  # 如果文件是 npz 压缩包。
        with np.load(path, allow_pickle=True) as data:  # 以允许 pickle 的方式打开，兼容 XiChen 保存的对象字段。
            return {key: data[key] for key in data.files}  # 将 npz 中每个字段转为字典项。
    array = np.load(path, allow_pickle=True)  # 读取 npy 文件，允许对象字典。
    if isinstance(array, np.ndarray) and array.shape == () and isinstance(array.item(), dict):  # 如果 npy 保存的是 Python 字典。
        return {str(key): np.asarray(value) for key, value in array.item().items()}  # 展开字典字段并转为 ndarray。
    if isinstance(array, np.ndarray) and array.dtype.names is not None:  # 如果 npy 是结构化数组。
        return {str(name): np.asarray(array[name]) for name in array.dtype.names}  # 将结构化字段展开。
    return {"array": np.asarray(array)}  # 普通 ndarray 使用 array 作为默认字段名。


def numeric_summary(name: str, value: np.ndarray) -> Dict[str, object]:  # 定义单个字段的数值摘要函数。
    arr = np.asarray(value)  # 将字段值转换为 ndarray。
    summary: Dict[str, object] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}  # 初始化字段 shape 和 dtype 摘要。
    if np.issubdtype(arr.dtype, np.number):  # 仅对数值字段统计缺测和范围。
        finite = np.isfinite(arr)  # 计算有限值 mask。
        summary["finite_ratio"] = float(finite.mean()) if arr.size else 0.0  # 记录有限值比例。
        if finite.any():  # 如果至少存在一个有限值。
            summary["min"] = float(np.nanmin(arr))  # 记录最小值。
            summary["max"] = float(np.nanmax(arr))  # 记录最大值。
        if any(token in name.lower() for token in ["lat", "latitude"]):  # 如果字段名像纬度。
            summary["lat_range"] = [summary.get("min"), summary.get("max")]  # 额外记录纬度范围。
        if any(token in name.lower() for token in ["lon", "longitude"]):  # 如果字段名像经度。
            summary["lon_range"] = [summary.get("min"), summary.get("max")]  # 额外记录经度范围。
        if any(token in name.lower() for token in ["pressure", "height"]):  # 如果字段名像 pressure 或 height。
            summary["vertical_range"] = [summary.get("min"), summary.get("max")]  # 额外记录垂直坐标范围。
    return summary  # 返回字段摘要。


def summarize_numpy_fields(path: str) -> Dict[str, object]:  # 定义读取并摘要单个观测文件的函数。
    try:  # 捕获读取异常，防止单个坏文件中断检查脚本。
        fields = load_any_numpy(path)  # 读取文件字段。
    except Exception as exc:  # 如果读取失败。
        return {"__error__": str(exc), "__path__": path}  # 返回错误摘要。
    return {name: numeric_summary(name, value) for name, value in fields.items()}  # 对每个字段生成摘要。


class ObservationReader:  # 定义多源观测读取器。
    def __init__(self, obs_dir: str, sensors: Iterable[str]) -> None:  # 初始化观测读取器。
        self.obs_dir = str(obs_dir)  # 保存观测根目录。
        self.sensors = normalize_sensor_list(sensors, require_all=False)  # 标准化观测源列表，但允许工具脚本检查子集。
        self.files: Dict[str, List[str]] = {sensor: [] for sensor in self.sensors}  # 初始化每个传感器的文件列表。
        self.time_index: Dict[str, Dict[datetime, List[str]]] = {sensor: defaultdict(list) for sensor in self.sensors}  # 初始化时间到文件列表的索引。
        self.scanned = False  # 标记是否已经扫描过观测目录。

    def resolve_sensor_dir(self, sensor: str) -> Optional[str]:  # 定义根据标准观测源寻找真实目录的方法。
        standard = normalize_sensor_name(sensor)  # 标准化输入传感器名。
        for dirname in SENSOR_DIR_CANDIDATES[standard]:  # 遍历该传感器的候选目录名。
            candidate = os.path.join(self.obs_dir, dirname)  # 拼接候选目录绝对路径。
            if os.path.isdir(candidate):  # 如果候选目录存在。
                return candidate  # 返回找到的目录。
        return None  # 所有候选目录都不存在时返回 None。

    def scan(self, max_files_per_sensor: Optional[int] = None) -> Dict[str, List[str]]:  # 定义扫描观测目录并建立时间索引的方法。
        self.scanned = True  # 标记已经执行扫描。
        for sensor in self.sensors:  # 遍历每个观测源。
            sensor_dir = self.resolve_sensor_dir(sensor)  # 查找该观测源的实际目录。
            if sensor_dir is None:  # 如果没有找到目录。
                print(f"观测源 {sensor} 未找到目录，候选目录为 {SENSOR_DIR_CANDIDATES[sensor]}", flush=True)  # 打印候选目录方便排查。
                continue  # 继续扫描下一个观测源。
            paths = iter_numpy_files(sensor_dir, max_files=max_files_per_sensor)  # 递归收集 npy/npz 文件，并在达到上限时提前停止。
            self.files[sensor] = paths  # 保存该观测源文件列表。
            for path in paths:  # 遍历该观测源的所有文件。
                timestamp = parse_time_from_path(path)  # 尝试从路径解析时间戳。
                if timestamp is not None:  # 如果成功解析时间。
                    self.time_index[sensor][timestamp].append(path)  # 将文件加入对应时次索引。
        return self.files  # 返回扫描得到的文件列表。

    def find_files_at_time(self, sensor: str, target_time: datetime) -> List[str]:  # 定义按传感器和目标时次查找文件的方法。
        standard = normalize_sensor_name(sensor)  # 标准化传感器名。
        if not self.scanned:  # 如果尚未扫描观测目录。
            return []  # 训练默认不隐式扫描，避免 DataLoader worker 首批样本卡死。
        return list(self.time_index[standard].get(target_time, []))  # 返回目标时次文件列表。

    def summarize_sensor(self, sensor: str, sample_files: int = 3) -> Dict[str, object]:  # 定义单个传感器的数据摘要函数。
        standard = normalize_sensor_name(sensor)  # 标准化传感器名。
        if not self.scanned:  # 如果尚未扫描。
            self.scan(max_files_per_sensor=200)  # 执行有限扫描用于快速摘要。
        paths = self.files.get(standard, [])  # 读取该传感器文件列表。
        times = sorted(self.time_index[standard].keys())  # 读取可解析时次列表。
        field_summaries = [summarize_numpy_fields(path) for path in paths[:sample_files]]  # 摘要前几个样例文件。
        joined_keys = set()  # 初始化字段名集合。
        for item in field_summaries:  # 遍历每个样例摘要。
            joined_keys.update(str(key) for key in item.keys())  # 合并字段名。
        atms_checks = {}  # 初始化 ATMS 保护字段检查结果。
        if standard == "atms":  # 如果当前是 ATMS。
            atms_checks = {field: any(field in key for key in joined_keys) for field in ATMS_PROTECTED_FIELDS}  # 检查保护字段是否出现。
        gdas_keywords = Counter()  # 初始化 GDAS 字段类型关键词统计。
        if standard == "gdas_prebufr":  # 如果当前是 GDAS PREBUFR。
            for key in joined_keys:  # 遍历字段名。
                for token in ["temperature", "humidity", "wind", "pressure", "height", "quality", "report", "station", "lat", "lon"]:  # 遍历需要关注的常规观测关键词。
                    if token in key.lower():  # 如果字段名包含该关键词。
                        gdas_keywords[token] += 1  # 累加关键词出现次数。
        return {"sensor": standard, "file_count": len(paths), "time_min": times[0].isoformat() if times else None, "time_max": times[-1].isoformat() if times else None, "sample_files": paths[:sample_files], "field_summaries": field_summaries, "atms_protected_fields": atms_checks, "gdas_keyword_counts": dict(gdas_keywords)}  # 返回完整传感器摘要。

    def summary(self) -> Dict[str, object]:  # 定义全部观测源摘要函数。
        if not self.scanned:  # 如果尚未扫描观测目录。
            self.scan(max_files_per_sensor=500)  # 执行有限扫描，避免数据检查过慢。
        return {sensor: self.summarize_sensor(sensor) for sensor in self.sensors}  # 返回每个观测源摘要。


def read_gridded_arrays_at_time(reader: ObservationReader, sensor: str, target_time: datetime, spatial_shape: Tuple[int, int]) -> List[np.ndarray]:  # 定义读取某时次可直接网格化观测数组的辅助函数。
    arrays: List[np.ndarray] = []  # 初始化可用网格数组列表。
    for path in reader.find_files_at_time(sensor, target_time):  # 遍历该传感器在目标时次的文件。
        try:  # 捕获单文件读取错误。
            fields = load_any_numpy(path)  # 读取观测文件字段。
        except Exception as exc:  # 如果读取失败。
            print(f"读取观测文件失败，已跳过：{path}，错误：{exc}", flush=True)  # 打印中文错误并跳过该文件。
            continue  # 继续处理其他文件。
        for _, value in fields.items():  # 遍历文件中的每个字段。
            arr = np.asarray(value)  # 转换为 ndarray。
            if arr.ndim == 2 and tuple(arr.shape[-2:]) == spatial_shape:  # 如果字段是 [H,W] 网格。
                arrays.append(arr[None].astype(np.float32))  # 添加为 [1,H,W] 数组。
            if arr.ndim == 3 and tuple(arr.shape[-2:]) == spatial_shape:  # 如果字段是 [C,H,W] 网格。
                arrays.append(arr.astype(np.float32))  # 添加为 [C,H,W] 数组。
    return arrays  # 返回所有可直接融合的网格观测数组。
