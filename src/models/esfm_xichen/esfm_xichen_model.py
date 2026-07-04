from typing import Dict, List  # 导入类型注解，用于描述配置字典和变量列表。

import torch  # 导入 PyTorch，用于张量计算和模型前向传播。
import torch.nn as nn  # 导入神经网络模块，用于定义 ESFM 模型。

from .esfm_heads import ESFMForecastHead  # 导入 ESFM 输出头。
from .esfm_sensor_embedding import ESFMSensorEmbeddings  # 导入变量、层次、传感器和时间 embedding。
from .esfm_swin_unet_backbone import ESFMSwinUNetBackbone  # 导入轻量 Swin-UNet backbone。
from .esfm_variable_tokenizer import ESFMVariableTokenizer  # 导入逐变量 tokenizer。

MODEL_SIZES: Dict[str, Dict[str, object]] = {  # 定义三档模型规模配置。
    "tiny": {"embed_dim": 128, "depths": (2, 2, 2), "num_heads": (4, 4, 8), "patch_size": 4, "window_size": 6},  # 定义 tiny 模型规模，适合 debug 和冒烟测试。
    "base": {"embed_dim": 256, "depths": (2, 2, 6, 2), "num_heads": (4, 8, 8, 16), "patch_size": 4, "window_size": 6},  # 定义 base 模型规模，默认用于双 H100 正式训练。
    "esfm_like": {"embed_dim": 512, "depths": (2, 2, 18, 2), "num_heads": (8, 8, 16, 32), "patch_size": 4, "window_size": 6},  # 定义 ESFM-like 模型规模，显存不足时需降低 batch 或启用重计算。
}  # 模型规模字典结束。


class ESFMXichenModel(nn.Module):  # 定义基于 ESFM 思想和 public02 数据适配的模型。
    def __init__(self, cfg: Dict[str, object]) -> None:  # 初始化模型。
        super().__init__()  # 初始化 nn.Module 父类。
        self.cfg = cfg  # 保存配置字典，便于调试和 checkpoint 记录。
        self.input_vars: List[str] = list(cfg.get("input_vars", cfg.get("target_vars", [])))  # 读取输入变量列表。
        self.target_vars: List[str] = list(cfg.get("target_vars", self.input_vars))  # 读取输出目标变量列表。
        model_size_name = str(cfg.get("model_size", "base"))  # 读取模型规模名称。
        if model_size_name not in MODEL_SIZES:  # 检查模型规模是否合法。
            raise ValueError(f"未知 model_size={model_size_name}，可选 {sorted(MODEL_SIZES)}。")  # 抛出中文错误。
        size_cfg = MODEL_SIZES[model_size_name]  # 根据名称读取模型规模参数。
        self.embed_dim = int(cfg.get("embed_dim", size_cfg["embed_dim"]))  # 保存 embedding 维度，并允许 H100 sweep 显式覆盖。
        self.patch_size = int(cfg.get("patch_size", size_cfg["patch_size"]))  # 保存 patch 大小，并允许 tile/patch sweep 覆盖默认值。
        self.sensors = ["era5", "atms", "amsua", "mhs", "hrs4", "gdas_prebufr"]  # 定义支持的传感器 embedding 名称。
        self.embeddings = ESFMSensorEmbeddings(self.embed_dim, self.input_vars, self.sensors)  # 创建变量、层次、传感器和时间 embedding 模块。
        self.tokenizer = ESFMVariableTokenizer(self.embed_dim, self.patch_size, int(size_cfg["num_heads"][0]))  # 创建逐变量 tokenizer 和变量 perceiver。
        window_size = int(cfg.get("window_size", size_cfg["window_size"]))  # 读取窗口大小，并允许 H100 sweep 覆盖默认值。
        self.backbone = ESFMSwinUNetBackbone(self.embed_dim, tuple(size_cfg["depths"]), tuple(size_cfg["num_heads"]), window_size, activation_checkpointing=bool(cfg.get("activation_checkpointing", False)))  # 创建 Swin-UNet 风格 backbone。
        self.head = ESFMForecastHead(self.embed_dim, len(self.target_vars), self.patch_size)  # 创建 forecast/reconstruction 输出头。
        self.reset_parameters()  # 执行顶层归一化层初始化检查。

    def reset_parameters(self) -> None:  # 定义顶层随机初始化函数。
        for module in self.modules():  # 遍历所有子模块。
            if isinstance(module, nn.LayerNorm):  # 如果是 LayerNorm。
                nn.init.ones_(module.weight)  # 将 LayerNorm 权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将 LayerNorm bias 初始化为 0。
            if isinstance(module, nn.GroupNorm):  # 如果是 GroupNorm。
                nn.init.ones_(module.weight)  # 将 GroupNorm 权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将 GroupNorm bias 初始化为 0。

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:  # 定义模型前向传播。
        values = batch["x"]  # 读取输入 ERA5/观测融合场 [B,V,H,W]。
        masks = batch["x_mask"]  # 读取输入观测可用性 mask [B,V,H,W]。
        target_time_unix = batch["target_time_unix"].to(values.device)  # 将输入时刻 Unix 秒数移动到同一设备。
        lead_hours = batch["lead_hours"].to(values.device)  # 将预报时效小时数移动到同一设备。
        variable_ids, level_ids, sensor_ids = self.embeddings.ids_for(self.input_vars, sensor="era5")  # 获取输入变量的变量/层次/传感器 ID。
        variable_ids = variable_ids.to(values.device)  # 将变量 ID 移动到输入设备。
        level_ids = level_ids.to(values.device)  # 将层次 ID 移动到输入设备。
        sensor_ids = sensor_ids.to(values.device)  # 将传感器 ID 移动到输入设备。
        base_additive = self.embeddings.variable_embedding(variable_ids) + self.embeddings.level_embedding(level_ids) + self.embeddings.sensor_embedding(sensor_ids)  # 计算变量、层次和传感器 embedding。
        time_emb = self.embeddings.make_time_features(target_time_unix, lead_hours)  # 计算每个样本独立的时间和 lead embedding [B,D]。
        additive = base_additive.unsqueeze(0) + time_emb.unsqueeze(1)  # 合成为 [B,V,D]，让同一 batch 不同样本有不同时间调制。
        latent = self.tokenizer(values, masks, additive)  # 将输入变量独立 tokenization 并通过变量注意力聚合为 latent map。
        latent = self.backbone(latent)  # 通过 Swin-UNet backbone 提取时空动力特征。
        pred = self.head(latent, output_hw=values.shape[-2:])  # 将 latent detokenize 成目标 ERA5 场。
        return pred  # 返回预报或重建结果 [B,C,H,W]。
