import argparse  # 导入命令行解析模块，用于读取 ERA5 路径、输出目录和采样数。
import os  # 导入操作系统模块，用于创建输出目录和设置导入路径。
import sys  # 导入 sys 模块，用于修改 Python 导入路径。

import numpy as np  # 导入 NumPy，用于高精度累加均值和方差。

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # 将项目根目录加入 Python 路径，保证脚本可直接运行。

from src.datamodules.esfm_public02.era5_nested_reader import ERA5NestedReader, TARGET_TQ13  # 导入 ERA5 读取器和默认 t/q 变量列表。


def main() -> None:  # 定义 mean/std 生成脚本入口。
    parser = argparse.ArgumentParser(allow_abbrev=False)  # 创建命令行解析器并禁用参数缩写。
    parser.add_argument("--era5_dir", required=True, type=str, help="ERA5 嵌套目录根路径。")  # 添加 ERA5 根路径参数。
    parser.add_argument("--output_dir", required=True, type=str, help="normalized_mean_std 输出目录。")  # 添加输出目录参数。
    parser.add_argument("--max_samples", default=200, type=int, help="用于估计均值方差的最大完整时次数。")  # 添加最大样本数参数。
    parser.add_argument("--variables", nargs="*", default=None, help="可选变量列表，默认使用 t/q 13 层。")  # 添加可选变量列表参数。
    args = parser.parse_args()  # 解析命令行参数。
    os.makedirs(args.output_dir, exist_ok=True)  # 创建输出目录。
    variables = args.variables if args.variables else TARGET_TQ13  # 决定统计变量列表。
    reader = ERA5NestedReader(args.era5_dir, strict=False)  # 创建 ERA5 读取器。
    reader.build_index()  # 构建 ERA5 索引。
    sums = np.zeros(len(variables), dtype=np.float64)  # 初始化逐变量求和数组。
    sq_sums = np.zeros(len(variables), dtype=np.float64)  # 初始化逐变量平方和数组。
    counts = np.zeros(len(variables), dtype=np.float64)  # 初始化逐变量有效元素计数。
    used = 0  # 初始化已使用时次数。
    for time in reader.available_times():  # 遍历 ERA5 可用时次。
        array = reader.read_time(time, variables, strict=False)  # 读取该时次变量数组。
        if array is None:  # 如果该时次不完整。
            continue  # 跳过缺失样本。
        finite = np.isfinite(array)  # 计算有限值 mask。
        safe = np.where(finite, array, 0.0).astype(np.float64)  # 将非有限值替换为 0 以便累加。
        sums += safe.sum(axis=(1, 2))  # 累加逐变量有限值和。
        sq_sums += (safe ** 2).sum(axis=(1, 2))  # 累加逐变量有限值平方和。
        counts += finite.sum(axis=(1, 2))  # 累加逐变量有效格点数。
        used += 1  # 已用完整时次数加一。
        if used >= int(args.max_samples):  # 如果达到最大样本数。
            break  # 停止统计。
    if used == 0:  # 如果没有找到任何完整时次。
        raise RuntimeError("没有找到可用于统计 mean/std 的完整 ERA5 时次，请先检查变量列表、年份目录和缺失文件。")  # 直接报错，避免写出无意义 mean=0/std=1。
    means = sums / np.maximum(counts, 1.0)  # 计算逐变量均值。
    variances = sq_sums / np.maximum(counts, 1.0) - means ** 2  # 计算逐变量方差。
    stds = np.sqrt(np.maximum(variances, 1e-12))  # 计算逐变量标准差并设置下限。
    np.savez(os.path.join(args.output_dir, "normalize_mean.npz"), **{name: means[i] for i, name in enumerate(variables)})  # 保存 mean npz。
    np.savez(os.path.join(args.output_dir, "normalize_std.npz"), **{name: stds[i] for i, name in enumerate(variables)})  # 保存 std npz。
    print(f"已使用 {used} 个完整时次生成 mean/std，输出目录：{args.output_dir}")  # 打印完成提示。
    print(f"统计变量数量: {len(variables)}")  # 打印变量数量。


if __name__ == "__main__":  # 判断脚本入口。
    main()  # 执行主函数。
