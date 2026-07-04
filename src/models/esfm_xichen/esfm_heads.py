from typing import Tuple  # 导入 Tuple 类型，用于描述输出空间尺寸。

import torch  # 导入 PyTorch，用于张量重排和输出构造。
import torch.nn as nn  # 导入神经网络模块，用于定义卷积输出头。
import torch.nn.functional as F  # 导入函数式接口，用于最终空间尺寸对齐。


class ESFMForecastHead(nn.Module):  # 定义 ESFM forecast/reconstruction/imputation 输出头。
    def __init__(self, embed_dim: int, out_channels: int, patch_size: int) -> None:  # 初始化输出头。
        super().__init__()  # 初始化 nn.Module 父类。
        self.patch_size = int(patch_size)  # 保存 patch 大小，用于 detokenize。
        self.out_channels = int(out_channels)  # 保存输出变量通道数。
        self.proj = nn.Sequential(nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1), nn.SiLU(), nn.Conv2d(embed_dim, self.out_channels * self.patch_size * self.patch_size, kernel_size=1))  # 定义 latent 到 patch 像素的投影网络。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        for module in self.modules():  # 遍历输出头所有子模块。
            if isinstance(module, nn.Conv2d):  # 如果是二维卷积。
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")  # 使用 Kaiming 初始化卷积权重。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将卷积 bias 初始化为 0。

    def forward(self, latent: torch.Tensor, output_hw: Tuple[int, int]) -> torch.Tensor:  # 定义输出头前向传播。
        bsz, _, ph, pw = latent.shape  # 读取 batch 和 patch 网格尺寸。
        patches = self.proj(latent)  # 将 latent 投影为每个 patch 的像素值。
        patches = patches.reshape(bsz, self.out_channels, self.patch_size, self.patch_size, ph, pw)  # 整理为 [B,C,ps,ps,h,w]。
        field = patches.permute(0, 1, 4, 2, 5, 3).reshape(bsz, self.out_channels, ph * self.patch_size, pw * self.patch_size)  # 重排 patch 还原为像素空间。
        field = field[..., : output_hw[0], : output_hw[1]]  # 裁剪到目标空间大小。
        if field.shape[-2:] != output_hw:  # 如果尺寸仍不匹配。
            field = F.interpolate(field, size=output_hw, mode="bilinear", align_corners=False)  # 插值对齐最终输出尺寸。
        return field  # 返回 [B,C,H,W] 预报场。
