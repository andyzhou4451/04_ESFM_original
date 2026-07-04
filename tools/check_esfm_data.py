import argparse  # 导入命令行解析模块，用于读取数据路径和传感器列表。
import os  # 导入操作系统模块，用于路径处理和导入路径设置。
import sys  # 导入 sys 模块，用于修改 Python 导入搜索路径。

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # 将项目根目录加入 Python 路径，方便直接执行脚本。

from src.datamodules.esfm_public02.era5_nested_reader import ERA5NestedReader, TARGET_TQ13  # 导入 ERA5 读取器和 t/q 13 层变量列表。
from src.datamodules.esfm_public02.obs_alias import normalize_sensor_list  # 导入观测源 alias 校验函数。
from src.datamodules.esfm_public02.observation_reader import ObservationReader  # 导入观测读取器。


def main() -> None:  # 定义数据检查脚本入口。
    parser = argparse.ArgumentParser(allow_abbrev=False)  # 创建命令行解析器。
    parser.add_argument("--obs_dir", required=True, type=str, help="观测数据根目录。")  # 添加观测目录参数。
    parser.add_argument("--era5_dir", required=True, type=str, help="ERA5 嵌套目录根目录。")  # 添加 ERA5 目录参数。
    parser.add_argument("--sensors", nargs="+", required=True, help="观测源列表，只能使用具体传感器 alias。")  # 添加观测源列表参数。
    parser.add_argument("--max_files_per_sensor", default=500, type=int, help="每类观测最多扫描的样例文件数量。")  # 添加扫描文件上限参数。
    args = parser.parse_args()  # 解析命令行参数。
    sensors = normalize_sensor_list(args.sensors, require_all=True)  # 标准化并校验观测源列表，禁止 satellite。
    print(f"标准化 obs_list: {sensors}")  # 打印标准化观测源列表。
    print("确认 obs_list 中不存在 satellite，且 ATMS 字段 satellite_height/satellite_zenith_angle 不会被当作观测源删除。")  # 打印 alias 与字段名区分说明。
    obs_reader = ObservationReader(args.obs_dir, sensors)  # 创建观测读取器。
    obs_reader.scan(max_files_per_sensor=args.max_files_per_sensor)  # 扫描有限数量观测文件以输出摘要。
    obs_summary = obs_reader.summary()  # 汇总观测文件信息。
    for sensor, summary in obs_summary.items():  # 遍历每个观测源摘要。
        print(f"观测源 {sensor} 文件数量: {summary['file_count']}")  # 打印文件数量。
        print(f"观测源 {sensor} 时间范围: {summary['time_min']} 到 {summary['time_max']}")  # 打印时间范围。
        print(f"观测源 {sensor} 样例文件: {summary['sample_files']}")  # 打印样例文件路径。
        print(f"观测源 {sensor} 字段摘要: {summary['field_summaries']}")  # 打印字段 shape、dtype、缺测比例和范围。
        if sensor == "atms":  # 如果当前是 ATMS。
            print(f"ATMS 保护字段检查: {summary['atms_protected_fields']}")  # 打印 satellite_height 和 satellite_zenith_angle 是否存在。
        if sensor == "gdas_prebufr":  # 如果当前是 GDAS PREBUFR。
            print(f"GDAS PREBUFR 关键词字段统计: {summary['gdas_keyword_counts']}")  # 打印 temperature/humidity/wind/pressure 等关键词统计。
    era5_reader = ERA5NestedReader(args.era5_dir, strict=False)  # 创建 ERA5 嵌套读取器。
    era5_reader.build_index()  # 扫描 ERA5 嵌套目录。
    era5_summary = era5_reader.summary(TARGET_TQ13)  # 生成 ERA5 完整性摘要。
    print(f"ERA5 根目录是否存在: {era5_summary['root_exists']}")  # 打印 ERA5 根目录存在性。
    print(f"2010 到 2023 年份目录是否存在: {era5_summary['year_exists']}")  # 打印关键年份目录存在性。
    print(f"每个年份目录下日期文件夹数量: {era5_summary['year_date_counts']}")  # 打印年份日期目录数量。
    print(f"每个年份 npy 文件数量: {era5_summary['year_file_counts']}")  # 打印年份文件数量。
    print(f"ERA5 可用变量名: {era5_summary['variables']}")  # 打印 ERA5 变量名。
    print(f"ERA5 可用 pressure level: {era5_summary['levels']}")  # 打印 pressure levels。
    print(f"ERA5 样例解析记录: {era5_summary['sample_parsed_record']}")  # 打印 time、variable、level 解析样例。
    print(f"ERA5 样例时间戳: {era5_summary['sample_time']}")  # 打印样例时间戳。
    print(f"ERA5 样例变量文件: {era5_summary['sample_files']}")  # 打印样例文件路径。
    print(f"是否找到 22:00:00-t-1000.npy 这类文件: {era5_summary['found_2200_t1000']}")  # 打印典型文件检查结果。
    print(f"t/q 13 层完整率: {era5_summary['tq13_complete_rate']:.6f}")  # 打印 t/q 13 层完整率。
    print(f"每个 target_time 可用变量数量样例: {[len(v) for _, v in list(era5_reader.index.items())[:5]]}")  # 打印前几个时次变量数量。
    print(f"缺失 target_time 列表前若干项: {era5_summary['missing_examples']}")  # 打印缺失样例。
    print("观测和 ERA5 时间匹配成功率需在完整扫描观测索引后计算；当前脚本已打印可解析时间范围和 ERA5 时间范围用于交叉检查。")  # 说明大规模时间匹配的安全计算策略。


if __name__ == "__main__":  # 判断脚本入口。
    main()  # 执行数据检查。
