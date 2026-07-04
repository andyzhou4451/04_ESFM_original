import random  # 导入 Python 随机模块，用于在 CPU 侧生成区域 masking 位置，避免 GPU .item() 同步。
from typing import Dict, Tuple  # 导入类型注解，用于描述配置字典和返回张量。

import torch  # 导入 PyTorch，用于生成随机 mask 和执行张量操作。


class ESFMMasking:  # 定义 ESFM 风格 variable/level/region/random missing masking 策略。
    def __init__(self, cfg: Dict[str, object]) -> None:  # 初始化 masking 策略。
        self.cfg = cfg  # 保存原始 masking 配置，便于调试时查看实际 masking 参数。
        self.enable_variable = bool(cfg.get("enable_variable_masking", True))  # 读取是否启用整变量 masking。
        self.enable_level = bool(cfg.get("enable_level_masking", True))  # 读取是否启用 pressure level masking。
        self.enable_region = bool(cfg.get("enable_region_masking", True))  # 读取是否启用连续空间区域 masking。
        self.enable_random_missing = bool(cfg.get("enable_random_missing_masking", True))  # 读取是否启用随机像素缺测 masking。
        self.variable_prob = float(cfg.get("variable_mask_prob", 0.5)) if self.enable_variable else 0.0  # 仅在开关启用时使用变量 masking 概率。
        self.level_prob = float(cfg.get("level_mask_prob", 0.25)) if self.enable_level else 0.0  # 仅在开关启用时使用层次 masking 概率。
        self.region_prob = float(cfg.get("region_mask_prob", 0.25)) if self.enable_region else 0.0  # 仅在开关启用时使用区域 masking 概率。
        self.random_missing_prob = float(cfg.get("random_missing_prob", 0.0)) if self.enable_random_missing else 0.0  # 仅在开关启用时使用随机缺测概率。
        self.region_height_frac = float(cfg.get("region_height_frac", cfg.get("region_fraction", 0.25)))  # 读取区域 masking 的纬向比例，并兼容旧 region_fraction 字段。
        self.region_width_frac = float(cfg.get("region_width_frac", cfg.get("region_fraction", 0.25)))  # 读取区域 masking 的经向比例，并兼容旧 region_fraction 字段。

    def apply(self, values: torch.Tensor, masks: torch.Tensor, variable_names: Tuple[str, ...]) -> Tuple[torch.Tensor, torch.Tensor]:  # 定义执行 masking 的函数。
        values = values.clone()  # 复制输入数值张量，避免原地修改 DataLoader 输出。
        masks = masks.clone()  # 复制输入 mask 张量，避免污染原始 batch。
        if self.variable_prob > 0.0:  # 如果启用变量 masking。
            variable_draw = torch.rand(values.shape[1], device=values.device) < self.variable_prob  # 为每个变量抽样是否整变量 mask。
            if bool(variable_draw.all()):  # 如果极小概率下所有变量都被抽中。
                keep_index = random.randrange(values.shape[1])  # 在 CPU 侧随机保留一个变量，避免完全无输入导致训练早期不稳定。
                variable_draw[keep_index] = False  # 将保留变量从 masking 集合中移除。
            masks[:, variable_draw] = 0.0  # 将被抽中变量的全部空间位置置为缺测。
        if self.level_prob > 0.0:  # 如果启用 pressure level masking。
            levels = [name.split("-")[-1] if "-" in name else "surface" for name in variable_names]  # 从变量名提取层次或 surface 标记。
            unique_levels = sorted(set(levels))  # 构造唯一层次集合，保证每个层次只抽样一次。
            for level in unique_levels:  # 遍历每个层次。
                if torch.rand((), device=values.device) < self.level_prob:  # 对该层次抽样是否 mask。
                    idx = [i for i, item in enumerate(levels) if item == level]  # 找到该层次对应通道索引。
                    masks[:, idx] = 0.0  # 将该层次所有变量 mask 掉。
        if self.region_prob > 0.0 and random.random() < self.region_prob:  # 如果本 batch 抽中区域 masking，区域位置用 CPU 随机数避免 GPU 同步。
            height, width = values.shape[-2], values.shape[-1]  # 读取空间尺寸。
            box_h = max(1, min(height, int(round(height * self.region_height_frac))))  # 根据配置的纬向比例计算区域高度。
            box_w = max(1, min(width, int(round(width * self.region_width_frac))))  # 根据配置的经向比例计算区域宽度。
            top = random.randrange(0, max(1, height - box_h + 1))  # 在 CPU 侧随机选择区域上边界，避免 torch.randint(...).item() 的 GPU 同步。
            left = random.randrange(0, max(1, width - box_w + 1))  # 在 CPU 侧随机选择区域左边界，避免训练 step 被同步阻塞。
            masks[..., top: top + box_h, left: left + box_w] = 0.0  # 将连续空间区域置为缺测。
        if self.random_missing_prob > 0.0:  # 如果启用随机点缺测。
            random_keep = torch.rand_like(masks) > self.random_missing_prob  # 为每个格点抽样是否保留。
            masks = masks * random_keep.float()  # 将随机缺测位置 mask 置 0。
        values = values * masks  # 将 mask 掉的输入值置 0，缺测语义由 mask 和 NaN token 表示。
        return values, masks  # 返回 masking 后的输入值和 mask。
