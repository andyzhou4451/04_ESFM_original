from typing import Tuple  # 导入 Tuple 类型，用于描述 padding 后的空间尺寸。

import torch  # 导入 PyTorch，用于张量操作和注意力计算。
import torch.nn as nn  # 导入神经网络模块，用于定义卷积、注意力和归一化层。
import torch.nn.functional as F  # 导入函数式接口，用于 padding、池化和缺测 patch 统计。


class AxialVariableAttention(nn.Module):  # 定义沿变量维度建模依赖关系的 axial attention 模块。
    def __init__(self, embed_dim: int, num_heads: int) -> None:  # 初始化变量维注意力模块。
        super().__init__()  # 初始化父类，注册后续子模块和参数。
        self.norm = nn.LayerNorm(embed_dim)  # 定义注意力前 LayerNorm，稳定 BF16/FP16 训练。
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)  # 定义变量维 self-attention。
        self.mlp = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim * 4), nn.GELU(), nn.Linear(embed_dim * 4, embed_dim))  # 定义变量 token 后馈网络。
        self.reset_parameters()  # 执行显式随机初始化，满足禁止预训练权重要求。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        for module in self.modules():  # 遍历当前模块及所有子模块。
            if isinstance(module, nn.Linear):  # 如果是线性层。
                nn.init.xavier_uniform_(module.weight)  # 使用 Xavier 初始化权重，适合 attention/MLP。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将 bias 初始化为 0，避免初始偏置。
            if isinstance(module, nn.LayerNorm):  # 如果是 LayerNorm。
                nn.init.ones_(module.weight)  # 将归一化权重初始化为 1，保持初始恒等缩放。
                nn.init.zeros_(module.bias)  # 将归一化偏置初始化为 0，保持初始无平移。

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:  # 定义前向传播，输入形状为 [B,V,D,H,W]。
        bsz, nvar, dim, height, width = tokens.shape  # 读取 batch、变量数、embedding 维度和 patch 网格大小。
        seq = tokens.permute(0, 3, 4, 1, 2).reshape(bsz * height * width, nvar, dim)  # 将每个空间位置的变量 token 整理为 [BHW,V,D]。
        attn_in = self.norm(seq)  # 对变量序列做 LayerNorm，提升注意力数值稳定性。
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)  # 计算变量维自注意力且不返回注意力矩阵以省显存。
        seq = seq + attn_out  # 添加注意力残差，保留原始变量 token 信息。
        seq = seq + self.mlp(seq)  # 添加 MLP 残差，增强变量间非线性交互。
        out = seq.reshape(bsz, height, width, nvar, dim).permute(0, 3, 4, 1, 2).contiguous()  # 恢复为 [B,V,D,H,W]。
        return out  # 返回变量混合后的 token。


class ESFMVariableTokenizer(nn.Module):  # 定义逐变量 patch tokenization 和变量 perceiver 聚合模块。
    def __init__(self, embed_dim: int, patch_size: int, num_heads: int, nan_threshold: float = 0.5) -> None:  # 初始化 tokenizer。
        super().__init__()  # 初始化 nn.Module 父类。
        self.embed_dim = int(embed_dim)  # 保存 embedding 维度。
        self.patch_size = int(patch_size)  # 保存 patch 大小。
        self.nan_threshold = float(nan_threshold)  # 保存 patch 有效比例阈值，低于该值使用 NaN token。
        self.patch_embed = nn.Conv2d(2, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)  # 定义共享 [value,mask] patch tokenizer。
        self.nan_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim, 1, 1))  # 定义 learnable NaN token 处理缺测 patch。
        self.variable_attention = AxialVariableAttention(self.embed_dim, int(num_heads))  # 定义变量维 axial attention。
        self.variable_pool_query = nn.Parameter(torch.zeros(1, 1, self.embed_dim))  # 定义变量 perceiver 的可学习 query。
        self.variable_pool = nn.MultiheadAttention(self.embed_dim, int(num_heads), batch_first=True)  # 定义从多变量 token 聚合为单 latent token 的 cross attention。
        self.pool_norm = nn.LayerNorm(self.embed_dim)  # 定义聚合前 LayerNorm。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        nn.init.kaiming_normal_(self.patch_embed.weight, mode="fan_out", nonlinearity="relu")  # 使用 Kaiming 初始化卷积权重。
        nn.init.zeros_(self.patch_embed.bias)  # 将卷积 bias 初始化为 0。
        nn.init.normal_(self.nan_token, mean=0.0, std=0.02)  # 使用正态分布初始化 NaN token。
        nn.init.normal_(self.variable_pool_query, mean=0.0, std=0.02)  # 使用正态分布初始化 perceiver query。
        for module in self.modules():  # 遍历子模块。
            if isinstance(module, nn.Linear):  # 如果是 Linear。
                nn.init.xavier_uniform_(module.weight)  # 使用 Xavier 初始化权重。
                if module.bias is not None:  # 如果存在 bias。
                    nn.init.zeros_(module.bias)  # 将 bias 初始化为 0。
            if isinstance(module, nn.LayerNorm):  # 如果是 LayerNorm。
                nn.init.ones_(module.weight)  # 将 LayerNorm 权重初始化为 1。
                nn.init.zeros_(module.bias)  # 将 LayerNorm bias 初始化为 0。

    def _pad_to_patch_multiple(self, values: torch.Tensor, masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 定义把输入补齐到 patch_size 整数倍的函数。
        height, width = values.shape[-2], values.shape[-1]  # 读取原始空间尺寸，例如 181×360。
        pad_h = (self.patch_size - height % self.patch_size) % self.patch_size  # 计算高度方向需要补齐的像素数。
        pad_w = (self.patch_size - width % self.patch_size) % self.patch_size  # 计算宽度方向需要补齐的像素数。
        padded_values = F.pad(values, (0, pad_w, 0, pad_h), value=0.0)  # 对值张量右侧和下侧补 0，避免 Conv2d 丢掉边界行列。
        padded_masks = F.pad(masks, (0, pad_w, 0, pad_h), value=0.0)  # 对观测 mask 同样补 0，padding 区域不参与真实观测统计。
        real_cells = torch.ones_like(values)  # 构造真实网格单元 mask，用于排除 padding 区域对缺测比例的影响。
        padded_real_cells = F.pad(real_cells, (0, pad_w, 0, pad_h), value=0.0)  # 对真实单元 mask 补 0，padding 区域视为非真实网格。
        return padded_values, padded_masks, padded_real_cells  # 返回补齐后的值、观测 mask 和真实单元 mask。

    def forward(self, values: torch.Tensor, masks: torch.Tensor, additive_embeddings: torch.Tensor) -> torch.Tensor:  # 定义前向传播。
        bsz, nvar, _, _ = values.shape  # 读取 batch 和变量数量，空间尺寸会在补齐后重新读取。
        values_padded, masks_padded, real_cells_padded = self._pad_to_patch_multiple(values, masks)  # 将 181×360 等非整除尺寸补齐，防止边界信息丢失。
        _, _, height, width = values_padded.shape  # 读取补齐后的空间尺寸。
        x = torch.stack([values_padded, masks_padded], dim=2).reshape(bsz * nvar, 2, height, width)  # 将每个变量的数值和 mask 拼成 2 通道输入。
        token = self.patch_embed(x)  # 执行共享 patch embedding，得到 [B*V,D,h,w]。
        _, dim, ph, pw = token.shape  # 读取 patch 后 embedding 维度和 patch 网格尺寸。
        token = token.reshape(bsz, nvar, dim, ph, pw)  # 恢复为 [B,V,D,h,w]。
        valid_count = F.avg_pool2d(masks_padded.reshape(bsz * nvar, 1, height, width), kernel_size=self.patch_size, stride=self.patch_size) * float(self.patch_size * self.patch_size)  # 统计每个 patch 的真实有效观测数量。
        real_count = F.avg_pool2d(real_cells_padded.reshape(bsz * nvar, 1, height, width), kernel_size=self.patch_size, stride=self.patch_size) * float(self.patch_size * self.patch_size)  # 统计每个 patch 的真实网格数量，排除 padding 区域。
        valid_ratio = valid_count / real_count.clamp_min(1.0)  # 计算相对于真实网格单元的有效观测比例，避免边界 patch 被 padding 误判缺测。
        mask_patch = valid_ratio.reshape(bsz, nvar, 1, ph, pw)  # 恢复 mask patch shape 为 [B,V,1,h,w]。
        missing_patch = mask_patch < self.nan_threshold  # 判断哪些 patch 缺测比例过高。
        token = torch.where(missing_patch, self.nan_token.expand(bsz, nvar, dim, ph, pw), token)  # 用 learnable NaN token 替换缺测 patch。
        if additive_embeddings.dim() == 2:  # 如果传入的是 [V,D] 老格式 embedding。
            additive = additive_embeddings.view(1, nvar, dim, 1, 1)  # 扩展为 batch 可广播形状。
        else:  # 如果传入的是 [B,V,D] 新格式 embedding。
            additive = additive_embeddings.view(bsz, nvar, dim, 1, 1)  # 扩展为每个样本独立时间 embedding 形状。
        token = token + additive  # 加入变量、层次、传感器和时间 embedding。
        token = self.variable_attention(token)  # 使用变量维 axial attention 建模变量间关系。
        seq = token.permute(0, 3, 4, 1, 2).reshape(bsz * ph * pw, nvar, dim)  # 将每个空间位置的变量 token 整理为序列。
        normalized_seq = self.pool_norm(seq)  # 对变量序列做 LayerNorm，稳定 perceiver 聚合。
        query = self.variable_pool_query.expand(bsz * ph * pw, 1, dim)  # 将 perceiver query 扩展到每个空间位置。
        pooled, _ = self.variable_pool(query, normalized_seq, normalized_seq, need_weights=False)  # 用 cross attention 聚合变量维度。
        latent = pooled.reshape(bsz, ph, pw, dim).permute(0, 3, 1, 2).contiguous()  # 整理为 [B,D,h,w] 供 backbone 使用。
        return latent  # 返回聚合后的 latent token map。
