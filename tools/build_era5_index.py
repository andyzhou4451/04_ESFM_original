import argparse  # 导入命令行解析模块，用于读取 ERA5 根目录和索引输出路径。
import os  # 导入操作系统模块，用于把项目根目录加入 Python 路径。
import sys  # 导入 sys 模块，用于修改 Python 导入搜索路径。

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # 将项目根目录加入 Python 路径，保证脚本可直接运行。

from src.datamodules.esfm_public02.era5_nested_reader import ERA5NestedReader, TARGET_TQ13  # 导入 ERA5 嵌套读取器和 t/q 13 层变量列表。


def main() -> None:  # 定义索引构建脚本入口。
    parser = argparse.ArgumentParser(allow_abbrev=False)  # 创建命令行解析器并禁止参数缩写。
    parser.add_argument("--era5_dir", required=True, type=str, help="ERA5 嵌套目录根路径。")  # 添加 ERA5 根目录参数。
    parser.add_argument("--output", default="logs/era5_public02_index.json", type=str, help="输出索引 JSON 路径。")  # 添加索引输出路径参数。
    args = parser.parse_args()  # 解析命令行参数。
    reader = ERA5NestedReader(args.era5_dir, strict=False)  # 创建非 strict 读取器，索引阶段不因缺变量退出。
    reader.build_index()  # 扫描年份/日期/变量层次嵌套目录。
    reader.save_index(args.output)  # 保存索引 JSON，训练时可复用以减少启动开销。
    summary = reader.summary(TARGET_TQ13)  # 生成 t/q 13 层完整性摘要。
    print(f"ERA5 根目录是否存在: {summary['root_exists']}")  # 打印根目录存在性。
    print(f"2010 到 2023 年份目录是否存在: {summary['year_exists']}")  # 打印关键年份目录存在性。
    print(f"每个年份下日期目录数量: {summary['year_date_counts']}")  # 打印每年日期目录数量。
    print(f"每个年份下 npy 文件数量: {summary['year_file_counts']}")  # 打印每年 npy 文件数量。
    print(f"可用变量名: {summary['variables']}")  # 打印可用变量名。
    print(f"可用 pressure level: {summary['levels']}")  # 打印可用气压层。
    print(f"总时间点数量: {summary['num_times']}")  # 打印总时次数量。
    print(f"t/q 13 层完整数量: {summary['tq13_complete_count']}")  # 打印完整 t/q 样本数量。
    print(f"t/q 13 层完整率: {summary['tq13_complete_rate']:.6f}")  # 打印完整率。
    print(f"样例解析记录: {summary['sample_parsed_record']}")  # 打印从文件名解析出的 time、variable、level 和路径。
    print(f"样例时间戳: {summary['sample_time']}")  # 打印样例时间戳。
    print(f"样例变量文件: {summary['sample_files']}")  # 打印样例变量文件路径。
    print(f"是否找到 22:00:00-t-1000.npy 这类文件: {summary['found_2200_t1000']}")  # 打印典型文件名检查结果。
    print(f"缺失 target_time 列表前若干项: {summary['missing_examples']}")  # 打印缺失样例。
    print(f"索引已保存到: {args.output}")  # 打印索引输出路径。


if __name__ == "__main__":  # 判断是否作为脚本直接执行。
    main()  # 执行主函数。
