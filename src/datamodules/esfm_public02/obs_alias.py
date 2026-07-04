from typing import Dict, Iterable, List  # 导入类型注解，用于描述 alias 字典和观测源列表。

SENSOR_ALIAS: Dict[str, str] = {  # 定义合法观测源 alias 映射，严格不包含 satellite。
    "atms": "atms",  # 保留 ATMS 标准观测源名。
    "amsu-a": "amsua",  # 将 AMSU-A 写法统一为 amsua。
    "amsua": "amsua",  # 保留 AMSUA 标准观测源名。
    "mhs": "mhs",  # 保留 MHS 标准观测源名。
    "hirs": "hrs4",  # 将 HIRS 旧写法统一为 hrs4。
    "hirs4": "hrs4",  # 将 HIRS4 统一为 hrs4。
    "hrs4": "hrs4",  # 保留 HRS4 标准观测源名。
    "gdas_prebufr": "gdas_prebufr",  # 保留本任务要求的 GDAS PREBUFR 标准名。
    "gdas_prepbufr": "gdas_prebufr",  # 兼容 PREPBUFR 的 p 拼写并统一到 prebufr。
    "prepbufr": "gdas_prebufr",  # 兼容 XiChen 配置中可能出现的 prepbufr 简写。
    "prebufr": "gdas_prebufr",  # 兼容 prebufr 简写。
    "GDAS_prebufr_corrected_npy_1.0deg": "gdas_prebufr",  # 兼容用户给定的实际目录名。
}  # alias 字典结束，注意这里绝不加入 satellite。

REQUIRED_SENSORS: List[str] = ["atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]  # 定义本任务默认要求启用的五类观测源。


def normalize_sensor_name(name: str) -> str:  # 定义单个观测源名称标准化函数。
    text = str(name).strip()  # 将输入转换为字符串并去除首尾空白。
    if text == "satellite":  # 显式拦截错误的泛化观测源名。
        raise ValueError("obs source alias 不能使用 satellite；请使用 atms/amsua/mhs/hrs4/gdas_prebufr，且不要删除 ATMS 字段 satellite_height 或 satellite_zenith_angle。")  # 抛出中文错误并说明字段名不是观测源名。
    if text not in SENSOR_ALIAS:  # 检查输入是否属于合法 alias。
        raise ValueError(f"未知观测源 alias: {text}；合法值为 {sorted(SENSOR_ALIAS.keys())}，且不允许 satellite。")  # 抛出可读错误并列出合法值。
    return SENSOR_ALIAS[text]  # 返回标准化后的观测源名称。


def normalize_sensor_list(names: Iterable[str], require_all: bool = True) -> List[str]:  # 定义观测源列表标准化函数。
    normalized = [normalize_sensor_name(str(name)) for name in names]  # 对每个输入名称执行标准化。
    deduplicated = list(dict.fromkeys(normalized))  # 保持顺序去重，避免重复扫描同一观测源。
    if "satellite" in deduplicated:  # 再次防御 satellite 混入标准化结果。
        raise ValueError("标准化后的 obs_list 中仍然出现 satellite，这是不允许的。")  # 抛出中文错误。
    if require_all:  # 如果要求五类默认观测源全部存在。
        missing = [name for name in REQUIRED_SENSORS if name not in deduplicated]  # 检查必需观测源是否缺失。
        if missing:  # 如果存在缺失观测源。
            raise ValueError(f"obs_list 缺少必需观测源：{missing}。")  # 抛出中文错误。
    return deduplicated  # 返回标准化且去重后的观测源列表。
