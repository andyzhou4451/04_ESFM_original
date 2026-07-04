import json  # 导入 JSON 模块，用于保存和加载 ERA5 索引缓存。
import os  # 导入操作系统模块，用于扫描嵌套目录和拼接文件路径。
import re  # 导入正则表达式模块，用于解析 HH:MM:SS-variable-level.npy 文件名。
from collections import Counter, defaultdict  # 导入计数器和默认字典，用于统计变量、层次和时次。
from dataclasses import dataclass  # 导入数据类装饰器，用于定义 ERA5 文件记录。
from datetime import datetime  # 导入 datetime，用于保存解析出的真实时间戳。
from typing import Dict, Iterable, List, Optional, Tuple  # 导入类型注解，提升读取器接口可读性。

import numpy as np  # 导入 NumPy，用于读取 npy 文件并堆叠多变量数组。

FILENAME_PATTERN = re.compile(r"^(?P<hms>\d{2}:\d{2}:\d{2})-(?P<var>[A-Za-z0-9_]+)(?:-(?P<level>\d+))?\.npy$")  # 定义 ERA5 文件名解析正则。

PRESSURE_LEVELS_13 = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]  # 定义 t/q 精简模式使用的 13 个标准气压层。

TARGET_TQ13 = [f"t-{level}" for level in PRESSURE_LEVELS_13] + [f"q-{level}" for level in PRESSURE_LEVELS_13]  # 定义 t/q 13 层共 26 个目标变量键。


@dataclass  # 使用数据类简化 ERA5 文件记录定义。
class ERA5FileRecord:  # 定义单个 ERA5 文件的解析结果。
    timestamp: datetime  # 保存由日期目录和文件名前缀共同解析出的时刻。
    variable: str  # 保存变量名，例如 t、q、u、v、z。
    level: Optional[int]  # 保存气压层，地面变量或无层次变量为 None。
    key: str  # 保存统一变量键，例如 t-850 或 msl。
    path: str  # 保存该 npy 文件的绝对路径。


def parse_era5_filename(year_dir: str, date_dir: str, filename: str) -> Optional[ERA5FileRecord]:  # 定义解析单个 ERA5 文件名的函数。
    match = FILENAME_PATTERN.match(filename)  # 使用正则匹配文件名。
    if match is None:  # 如果文件名不符合要求。
        return None  # 返回 None 表示该文件不参与索引。
    timestamp = datetime.fromisoformat(f"{date_dir}T{match.group('hms')}")  # 将日期目录和 HH:MM:SS 合并为真实时间戳。
    variable = match.group("var")  # 提取变量名。
    level_text = match.group("level")  # 提取可选层次字符串。
    level = int(level_text) if level_text is not None else None  # 将层次转整数，无层次变量使用 None。
    key = f"{variable}-{level}" if level is not None else variable  # 构造统一变量键。
    path = os.path.join(year_dir, date_dir, filename)  # 构造文件绝对路径。
    return ERA5FileRecord(timestamp=timestamp, variable=variable, level=level, key=key, path=path)  # 返回解析记录。


class ERA5NestedReader:  # 定义适配 /public02/data/era5_np181x360_level13 嵌套结构的读取器。
    def __init__(self, root_dir: str, index_path: Optional[str] = None, strict: bool = True, mmap_mode: Optional[str] = None) -> None:  # 初始化读取器对象。
        self.root_dir = str(root_dir)  # 保存 ERA5 根目录路径。
        self.index_path = str(index_path) if index_path else None  # 保存可选索引缓存路径。
        self.strict = bool(strict)  # 保存默认 strict 行为。
        self.mmap_mode = mmap_mode  # 保存 np.load 的 mmap_mode，默认 None 读取为普通数组。
        self.index: Dict[str, Dict[str, str]] = {}  # 创建时间戳字符串到变量文件路径的索引。
        self.variables: Counter = Counter()  # 创建变量名计数器。
        self.levels: Counter = Counter()  # 创建 pressure level 计数器。
        self.year_date_counts: Dict[str, int] = {}  # 创建每年日期目录数量统计。
        self.year_file_counts: Dict[str, int] = {}  # 创建每年 npy 文件数量统计。
        self.sample_parsed_record: Optional[Dict[str, object]] = None  # 保存一个解析样例，供数据检查脚本打印。

    def build_index(self, years: Optional[Iterable[int]] = None) -> Dict[str, Dict[str, str]]:  # 定义扫描磁盘并构建索引的方法。
        if not os.path.isdir(self.root_dir):  # 检查 ERA5 根目录是否存在。
            raise FileNotFoundError(f"ERA5 根目录不存在：{self.root_dir}")  # 根目录不存在时给出清晰中文错误。
        self.index = {}  # 清空旧索引，避免重复 build 时累加旧数据。
        self.variables = Counter()  # 重置变量计数器。
        self.levels = Counter()  # 重置层次计数器。
        self.year_date_counts = {}  # 重置年份日期统计。
        self.year_file_counts = {}  # 重置年份文件统计。
        wanted_years = set(str(year) for year in years) if years is not None else None  # 将可选年份列表转换为字符串集合。
        grouped: Dict[str, Dict[str, str]] = defaultdict(dict)  # 创建按时间戳分组的索引容器。
        with os.scandir(self.root_dir) as year_entries:  # 使用 scandir 遍历根目录以减少 stat 开销。
            sorted_year_entries = sorted([entry for entry in year_entries if entry.is_dir() and entry.name.isdigit()], key=lambda item: item.name)  # 收集并排序年份目录。
        for year_entry in sorted_year_entries:  # 遍历每个年份目录。
            if wanted_years is not None and year_entry.name not in wanted_years:  # 如果设置年份过滤且当前年份不需要。
                continue  # 跳过该年份目录。
            with os.scandir(year_entry.path) as date_entries:  # 遍历当前年份下的日期目录。
                date_dirs = sorted([entry for entry in date_entries if entry.is_dir()], key=lambda item: item.name)  # 收集并排序日期目录。
            self.year_date_counts[year_entry.name] = len(date_dirs)  # 保存当前年份的日期目录数。
            year_file_count = 0  # 初始化当前年份 npy 文件计数。
            for date_entry in date_dirs:  # 遍历每个日期目录。
                with os.scandir(date_entry.path) as file_entries:  # 遍历日期目录中的文件。
                    file_list = sorted([entry for entry in file_entries if entry.is_file() and entry.name.endswith(".npy")], key=lambda item: item.name)  # 收集并排序 npy 文件。
                for file_entry in file_list:  # 遍历每个 npy 文件。
                    record = parse_era5_filename(year_entry.path, date_entry.name, file_entry.name)  # 解析文件名和日期目录。
                    if record is None:  # 如果文件名无法解析。
                        continue  # 跳过该文件。
                    grouped[record.timestamp.isoformat()][record.key] = record.path  # 将该变量文件写入对应时次索引。
                    self.variables[record.variable] += 1  # 累加变量出现次数。
                    if record.level is not None:  # 如果该变量有 pressure level。
                        self.levels[record.level] += 1  # 累加层次出现次数。
                    if self.sample_parsed_record is None:  # 如果尚未保存样例记录。
                        self.sample_parsed_record = {"time": record.timestamp.isoformat(), "variable": record.variable, "level": record.level, "path": record.path}  # 保存样例解析信息。
                    year_file_count += 1  # 当前年份文件计数加一。
            self.year_file_counts[year_entry.name] = year_file_count  # 保存当前年份文件总数。
        self.index = dict(grouped)  # 将 defaultdict 转成普通字典。
        return self.index  # 返回构建好的索引。

    def save_index(self, output_path: str) -> None:  # 定义保存索引到 JSON 的方法。
        directory = os.path.dirname(output_path)  # 读取输出文件所在目录。
        if directory:  # 如果目录非空。
            os.makedirs(directory, exist_ok=True)  # 创建索引输出目录。
        payload = {"root_dir": self.root_dir, "index": self.index, "variables": dict(self.variables), "levels": {str(k): v for k, v in self.levels.items()}, "year_date_counts": self.year_date_counts, "year_file_counts": self.year_file_counts, "sample_parsed_record": self.sample_parsed_record}  # 组装 JSON 可序列化载荷。
        with open(output_path, "w", encoding="utf-8") as handle:  # 打开输出 JSON 文件。
            json.dump(payload, handle, ensure_ascii=False, indent=2)  # 保存索引并保留中文可读性。

    def load_index(self, index_path: str) -> None:  # 定义从 JSON 文件加载索引的方法。
        with open(index_path, "r", encoding="utf-8") as handle:  # 打开索引文件。
            payload = json.load(handle)  # 读取 JSON 载荷。
        self.root_dir = payload.get("root_dir", self.root_dir)  # 使用索引记录中的根目录。
        self.index = payload.get("index", {})  # 恢复时次到文件路径映射。
        self.variables = Counter(payload.get("variables", {}))  # 恢复变量计数器。
        self.levels = Counter({int(k): v for k, v in payload.get("levels", {}).items()})  # 恢复 pressure level 计数器。
        self.year_date_counts = payload.get("year_date_counts", {})  # 恢复年份日期统计。
        self.year_file_counts = payload.get("year_file_counts", {})  # 恢复年份文件统计。
        self.sample_parsed_record = payload.get("sample_parsed_record")  # 恢复样例解析记录。

    def ensure_index(self) -> None:  # 定义确保索引可用的方法。
        if self.index:  # 如果内存中已有索引。
            return  # 直接返回。
        if self.index_path and os.path.exists(self.index_path):  # 如果指定了索引文件且文件存在。
            self.load_index(self.index_path)  # 从缓存索引加载，避免多 rank 重复扫描磁盘。
        else:  # 如果没有可用索引文件。
            self.build_index()  # 直接扫描磁盘构建索引。

    def available_times(self) -> List[datetime]:  # 定义返回所有可用时次的方法。
        self.ensure_index()  # 确保索引已经可用。
        return [datetime.fromisoformat(key) for key in sorted(self.index.keys())]  # 将 ISO 时间字符串转为 datetime 并排序。

    def check_complete(self, target_time: datetime, target_vars: Iterable[str]) -> Tuple[bool, List[str]]:  # 定义检查某个时次变量是否完整的方法。
        self.ensure_index()  # 确保索引已经可用。
        time_key = target_time.isoformat()  # 将目标时间转换为索引键。
        available = self.index.get(time_key, {})  # 获取该时次已有变量文件映射。
        missing = [key for key in target_vars if key not in available]  # 计算缺失变量列表。
        return len(missing) == 0, missing  # 返回完整性布尔值和缺失列表。

    def read_time(self, target_time: datetime, target_vars: Iterable[str], strict: Optional[bool] = None) -> Optional[np.ndarray]:  # 定义读取某时次多变量数组的方法。
        self.ensure_index()  # 确保索引已经可用。
        strict_value = self.strict if strict is None else bool(strict)  # 决定本次读取的 strict 行为。
        time_key = target_time.isoformat()  # 将目标时间转换为索引键。
        available = self.index.get(time_key, {})  # 读取该时次变量到路径的映射。
        missing = [key for key in target_vars if key not in available]  # 统计缺失变量。
        if missing:  # 如果存在缺失变量。
            message = f"ERA5 target_time={time_key} 缺失变量文件：{missing[:50]}"  # 构造清晰缺失信息。
            print(message, flush=True)  # 打印缺失文件日志，便于定位数据问题。
            if strict_value:  # 如果 strict=true。
                raise FileNotFoundError(message)  # 直接报错，禁止静默替代标签。
            return None  # strict=false 时返回 None，由数据集初始化阶段跳过样本。
        arrays = []  # 初始化变量数组列表。
        for key in target_vars:  # 按配置顺序读取变量。
            array = np.load(available[key], mmap_mode=self.mmap_mode)  # 读取 npy 文件，可选 memory map。
            arrays.append(np.asarray(array, dtype=np.float32))  # 转为 float32 数组并加入列表。
        stacked = np.stack(arrays, axis=0)  # 堆叠为 [C,H,W]。
        return stacked  # 返回多变量场。

    def read_time_var_level(self, target_time: datetime, variables: Iterable[str], levels: Iterable[int], strict: Optional[bool] = None) -> Optional[np.ndarray]:  # 定义读取 [变量,层次,H,W] 形式的方法。
        variable_list = list(variables)  # 将变量迭代器固化为列表，避免后续重复遍历失效。
        level_list = [int(level) for level in levels]  # 将层次迭代器固化为整数列表。
        keys = [f"{variable}-{level}" for variable in variable_list for level in level_list]  # 将变量和层次展开为变量键列表。
        flat = self.read_time(target_time, keys, strict=strict)  # 读取展平后的 [V*L,H,W] 数组。
        if flat is None:  # 如果 strict=false 且时次缺失。
            return None  # 直接返回 None。
        return flat.reshape(len(variable_list), len(level_list), flat.shape[-2], flat.shape[-1])  # 重塑为 [V,L,H,W] 并返回。

    def summary(self, target_vars: Iterable[str] = TARGET_TQ13, max_missing_examples: int = 10) -> Dict[str, object]:  # 定义生成索引统计摘要的方法。
        self.ensure_index()  # 确保索引可用。
        complete_count = 0  # 初始化完整时次数量。
        missing_examples: List[Dict[str, object]] = []  # 初始化缺失样例列表。
        for time_key in sorted(self.index.keys()):  # 遍历所有时次。
            timestamp = datetime.fromisoformat(time_key)  # 将时次键转换为 datetime。
            complete, missing = self.check_complete(timestamp, target_vars)  # 检查目标变量完整性。
            complete_count += int(complete)  # 累加完整时次数。
            if missing and len(missing_examples) < max_missing_examples:  # 如果缺失且样例数量未满。
                missing_examples.append({"time": time_key, "missing": missing})  # 保存缺失样例。
        sample_time = sorted(self.index.keys())[0] if self.index else None  # 选取第一个时次作为样例。
        sample_files = list(self.index[sample_time].items())[:5] if sample_time else []  # 获取样例时次的前几个变量文件。
        expected_years = [str(year) for year in range(2010, 2024)]  # 定义用户关心的 2010 到 2023 年份目录。
        year_exists = {year: os.path.isdir(os.path.join(self.root_dir, year)) for year in expected_years}  # 检查每个年份目录是否存在。
        found_2200_t1000 = any("22:00:00-t-1000.npy" in path for files in self.index.values() for path in files.values())  # 检查典型文件名是否存在。
        return {"root_exists": os.path.isdir(self.root_dir), "year_exists": year_exists, "year_date_counts": self.year_date_counts, "year_file_counts": self.year_file_counts, "variables": sorted(self.variables.keys()), "levels": sorted(self.levels.keys()), "num_times": len(self.index), "tq13_complete_count": complete_count, "tq13_complete_rate": complete_count / max(1, len(self.index)), "missing_examples": missing_examples, "sample_time": sample_time, "sample_files": sample_files, "sample_parsed_record": self.sample_parsed_record, "found_2200_t1000": found_2200_t1000}  # 返回完整摘要字典。
