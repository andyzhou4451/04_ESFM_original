from typing import Tuple  # 导入 Tuple 类型，用于描述窗口尺寸和空间尺寸。

import torch  # 导入 PyTorch，用于张量操作和注意力计算。
import torch.utils.checkpoint  # 导入 activation checkpointing 工具，用于大模型显存优化。
import torch.nn as nn  # 导入神经网络模块，用于定义卷积、归一化和注意力层。
import torch.nn.functional as F  # 导入函数式接口，用于 padding、pooling 和插值。


def window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:  # 定义将特征图切分为局部窗口序列的函数。
    bsz, channels, height, width = x.shape  # 读取输入特征图 shape。
    pad_h = (window_size - height % window_size) % window_size  # 计算高度方向需要补齐的像素数。
    pad_w = (window_size - width % window_size) % window_size  # 计算宽度方向需要补齐的像素数。
    x = F.pad(x, (0, pad_w, 0, pad_h))  # 对右侧和下侧补零，保证可整除窗口大小。
    new_h, new_w = height + pad_h, width + pad_w  # 计算补齐后的空间尺寸。
    x = x.reshape(bsz, channels, new_h // window_size, window_size, new_w // window_size, window_size)  # 将空间维拆分为窗口网格。
    windows = x.permute(0, 2, 4, 3, 5, 1).reshape(-1, window_size * window_size, channels)  # 整理为 [B*nW,Ws*Ws,C] 序列。
    return windows, (new_h, new_w)  # 返回窗口 token 和补齐后的尺寸。


def window_reverse(windows: torch.Tensor, window_size: int, padded_hw: Tuple[int, int], original_hw: Tuple[int, int], batch_size: int) -> torch.Tensor:  # 定义将窗口序列还原成特征图的函数。
    new_h, new_w = padded_hw  # 读取补齐后的空间尺寸。
    height, width = original_hw  # 读取原始空间尺寸。
    channels = windows.shape[-1]  # 读取通道数。
    x = windows.reshape(batch_size, new_h // window_size, new_w // window_size, window_size, window_size, channels)  # 恢复窗口网格结构。
    x = x.permute(0, 5, 1, 3, 2, 4).reshape(batch_size, channels, new_h, new_w)  # 将窗口网格合并为完整特征图。
    return x[..., :height, :width]  # 裁剪掉 padding 并返回原尺寸特征图。


class WindowAttentionBlock(nn.Module):  # 定义 Swin 风格局部窗口注意力块。
    def __init__(self, embed_dim: int, num_heads: int, window_size: int) -> None:  # 初始化窗口注意力块。
        super().__init__()  # 初始化父类。
        self.window_size = int(window_size)  # 保存窗口大小。
        self.norm1 = nn.LayerNorm(embed_dim)  # 定义注意力前 LayerNorm。
        self.attn = nn.MultiheadAttention(embed_dim, int(num_heads), batch_first=True)  # 定义窗口内自注意力。
        self.norm2 = nn.LayerNorm(embed_dim)  # 定义 MLP 前 LayerNorm。
        self.mlp = nn.Sequential(nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))  # 定义窗口 token MLP。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        for module in self.modules():  # 遍历子模块。
            if isinstance(module, nn.Linear):  # 如果是线性层。
                nn.init.xavier_uniform_(module.weight)  # 使用 Xavier 初始化 Linear 权重。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将 bias 初始化为 0。
            if isinstance(module, nn.LayerNorm):  # 如果是 LayerNorm。
                nn.init.ones_(module.weight)  # 将 LayerNorm 权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将 LayerNorm bias 初始化为 0。

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 定义前向传播，输入 [B,C,H,W]。
        bsz, channels, height, width = x.shape  # 读取输入 shape。
        windows, padded_hw = window_partition(x, self.window_size)  # 将特征图切分为局部窗口序列。
        attn_in = self.norm1(windows)  # 对窗口 token 做 LayerNorm。
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)  # 计算窗口内自注意力且不保存注意力矩阵。
        windows = windows + attn_out  # 添加注意力残差。
        windows = windows + self.mlp(self.norm2(windows))  # 添加 MLP 残差。
        x = window_reverse(windows, self.window_size, padded_hw, (height, width), bsz)  # 将窗口序列还原为特征图。
        return x  # 返回窗口注意力后的特征图。


class ConvNormAct(nn.Module):  # 定义卷积、GroupNorm 和 SiLU 激活块。
    def __init__(self, in_channels: int, out_channels: int) -> None:  # 初始化卷积块。
        super().__init__()  # 初始化父类。
        groups = max(1, min(32, int(out_channels) // 8))  # 根据通道数选择 GroupNorm 组数，避免小 batch 下 BatchNorm 不稳定。
        self.block = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), nn.GroupNorm(groups, out_channels), nn.SiLU())  # 定义 Conv-GN-SiLU 序列。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        for module in self.modules():  # 遍历子模块。
            if isinstance(module, nn.Conv2d):  # 如果是二维卷积。
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")  # 使用 Kaiming 初始化卷积权重。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将卷积 bias 初始化为 0。
            if isinstance(module, nn.GroupNorm):  # 如果是 GroupNorm。
                nn.init.ones_(module.weight)  # 将归一化权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将归一化 bias 初始化为 0。

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 定义前向传播。
        return self.block(x)  # 返回卷积块输出。


class ESFMSwinUNetBackbone(nn.Module):  # 定义轻量 ESFM/Aurora 风格 Swin-UNet backbone。
    def __init__(self, embed_dim: int, depths: Tuple[int, ...], num_heads: Tuple[int, ...], window_size: int, activation_checkpointing: bool = False) -> None:  # 初始化 backbone。
        super().__init__()  # 初始化父类。
        self.activation_checkpointing = bool(activation_checkpointing)  # 保存是否启用 activation checkpointing。
        self.stem = ConvNormAct(embed_dim, embed_dim)  # 定义输入 stem 卷积块。
        self.stage1 = nn.ModuleList([WindowAttentionBlock(embed_dim, num_heads[0], window_size) for _ in range(depths[0])])  # 定义第一层窗口注意力 stage。
        self.down1 = ConvNormAct(embed_dim, embed_dim * 2)  # 定义下采样后的通道扩展卷积。
        self.stage2 = nn.ModuleList([WindowAttentionBlock(embed_dim * 2, num_heads[min(1, len(num_heads) - 1)], window_size) for _ in range(depths[min(1, len(depths) - 1)])])  # 定义第二层窗口注意力 stage。
        self.up = nn.ConvTranspose2d(embed_dim * 2, embed_dim, kernel_size=2, stride=2)  # 定义上采样反卷积。
        self.fuse = ConvNormAct(embed_dim * 2, embed_dim)  # 定义 skip 融合卷积块。
        self.out_norm = nn.GroupNorm(max(1, min(32, embed_dim // 8)), embed_dim)  # 定义输出 GroupNorm，适合每卡小 batch。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        nn.init.kaiming_normal_(self.up.weight, mode="fan_out", nonlinearity="relu")  # 使用 Kaiming 初始化反卷积权重。
        if self.up.bias is not None:  # 如果反卷积存在 bias。
            nn.init.zeros_(self.up.bias)  # 将反卷积 bias 初始化为 0。
        nn.init.ones_(self.out_norm.weight)  # 将输出归一化权重初始化为 1。
        nn.init.zeros_(self.out_norm.bias)  # 将输出归一化 bias 初始化为 0。

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:  # 定义可选 activation checkpointing 的块执行函数。
        if self.activation_checkpointing and self.training:  # 如果训练阶段启用激活检查点。
            return torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)  # 用重计算换显存，适合 esfm_like 大模型。
        return block(x)  # 默认直接执行模块。

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # 定义 backbone 前向传播。
        x0 = self.stem(x)  # 对输入 latent 做局部卷积预处理。
        x1 = x0  # 初始化第一层 stage 输入。
        for block in self.stage1:  # 遍历第一层窗口注意力块。
            x1 = self._run_block(block, x1)  # 执行窗口注意力块。
        x2 = F.avg_pool2d(x1, kernel_size=2, stride=2, ceil_mode=True)  # 对空间做 2 倍下采样。
        x2 = self.down1(x2)  # 扩展通道并提取局部特征。
        for block in self.stage2:  # 遍历第二层窗口注意力块。
            x2 = self._run_block(block, x2)  # 执行窗口注意力块。
        up = self.up(x2)  # 将深层特征上采样回浅层尺度附近。
        up = F.interpolate(up, size=x1.shape[-2:], mode="bilinear", align_corners=False)  # 用双线性插值对齐 skip 特征尺寸。
        fused = self.fuse(torch.cat([x1, up], dim=1))  # 拼接 skip 和上采样特征并融合。
        return self.out_norm(fused)  # 输出归一化后的 latent 特征图。
