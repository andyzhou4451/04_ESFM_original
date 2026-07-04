import csv  # 导入 CSV 模块，用于将聚合指标保存为 CSV 文件。
import glob  # 导入 glob 模块，用于查找 prediction_dir 下的预测结果文件。
import os  # 导入操作系统模块，用于路径拼接和文件存在性检查。
from typing import Dict  # 导入类型注解，用于描述指标累加字典。

import torch  # 导入 PyTorch，用于读取 .pt 预测文件。

from utils.config import build_arg_parser, ensure_dirs, load_all_configs, validate_weight_policy  # 导入配置解析和权重安全校验工具。


def main() -> None:  # 定义评估入口函数。
    parser = build_arg_parser()  # 构建命令行解析器。
    args = parser.parse_args()  # 解析命令行参数。
    cfg = load_all_configs(args)  # 读取并合并配置。
    validate_weight_policy(cfg, rank=0, allow_inference_checkpoint=True)  # 校验不允许外部权重，评估可读取本项目推理 checkpoint 字段。
    ensure_dirs(cfg)  # 创建输出目录，确保评估 CSV 可写。
    prediction_dir = str(cfg.get("prediction_dir", "logs/predictions"))  # 读取预测结果目录。
    paths = sorted(glob.glob(os.path.join(prediction_dir, "*.pt")))  # 查找所有 .pt 预测或 rollout 文件。
    if not paths:  # 如果没有预测文件。
        raise FileNotFoundError(f"预测目录中没有 .pt 文件：{prediction_dir}，请先运行 inference.py 或 inference_rollout.py。")  # 抛出中文错误。
    metric_sums: Dict[str, float] = {}  # 初始化指标累加字典。
    count = 0  # 初始化文件计数。
    for path in paths:  # 遍历预测文件。
        try:  # 优先使用 PyTorch 2.6+ 的显式完整加载模式。
            payload = torch.load(path, map_location="cpu", weights_only=False)  # 加载包含指标字典的完整预测文件。
        except TypeError:  # 如果旧 PyTorch 不支持 weights_only 参数。
            payload = torch.load(path, map_location="cpu")  # 回退旧接口加载单个预测文件。
        metrics = payload.get("metrics", {})  # 读取其中保存的指标字典。
        if not metrics:  # 如果该文件没有指标。
            continue  # 跳过该文件。
        for key, value in metrics.items():  # 遍历指标键值对。
            metric_sums[key] = metric_sums.get(key, 0.0) + float(value)  # 累加指标值。
        count += 1  # 有效文件计数加一。
    if count == 0:  # 如果所有文件都缺少指标。
        raise RuntimeError(f"预测目录 {prediction_dir} 中的 .pt 文件均未包含 metrics 字段。")  # 抛出清晰错误。
    output_path = os.path.join(str(cfg.get("log_dir", "logs")), "evaluation_metrics.csv")  # 构造评估 CSV 输出路径。
    with open(output_path, "w", newline="", encoding="utf-8") as handle:  # 打开评估 CSV 文件。
        writer = csv.writer(handle)  # 创建 CSV writer。
        writer.writerow(["metric", "value"])  # 写入表头。
        for key in sorted(metric_sums.keys()):  # 按指标名排序输出。
            value = metric_sums[key] / max(1, count)  # 计算平均指标。
            writer.writerow([key, value])  # 写入当前指标。
            print(f"{key}: {value:.6f}", flush=True)  # 同步打印到终端。
    print(f"评估指标已保存：{output_path}", flush=True)  # 打印评估结果路径。


if __name__ == "__main__":  # 判断脚本入口。
    main()  # 执行评估主函数。
