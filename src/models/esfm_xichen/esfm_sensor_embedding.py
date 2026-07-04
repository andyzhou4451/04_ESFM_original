from typing import Dict, Iterable, List, Tuple  # 导入类型注解，用于描述变量、传感器和 ID 张量。

import torch  # 导入 PyTorch，用于张量计算和时间特征构造。
import torch.nn as nn  # 导入神经网络模块，用于定义 Embedding 和 MLP。


class ESFMSensorEmbeddings(nn.Module):  # 定义 ESFM 风格的变量、层次、传感器和时间 embedding 模块。
    def __init__(self, embed_dim: int, variables: Iterable[str], sensors: Iterable[str], max_levels: int = 1100) -> None:  # 初始化 embedding 模块。
        super().__init__()  # 初始化 nn.Module 父类。
        self.embed_dim = int(embed_dim)  # 保存 embedding 维度。
        self.variables: List[str] = list(variables)  # 保存变量键列表，例如 t-850。
        self.sensors: List[str] = list(sensors)  # 保存传感器列表，例如 era5、atms、gdas_prebufr。
        self.variable_to_id: Dict[str, int] = {name: idx for idx, name in enumerate(self.variables)}  # 建立变量名到整数 ID 的映射。
        self.sensor_to_id: Dict[str, int] = {name: idx for idx, name in enumerate(self.sensors)}  # 建立传感器名到整数 ID 的映射。
        self.variable_embedding = nn.Embedding(max(1, len(self.variables)), self.embed_dim)  # 定义变量类型 embedding 表。
        self.sensor_embedding = nn.Embedding(max(1, len(self.sensors)), self.embed_dim)  # 定义传感器来源 embedding 表。
        self.level_embedding = nn.Embedding(int(max_levels) + 1, self.embed_dim)  # 定义 pressure level embedding 表。
        self.lead_time_mlp = nn.Sequential(nn.Linear(1, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, self.embed_dim))  # 定义 lead time 连续 embedding MLP。
        self.time_mlp = nn.Sequential(nn.Linear(4, self.embed_dim), nn.SiLU(), nn.Linear(self.embed_dim, self.embed_dim))  # 定义日周期和年周期时间 embedding MLP。
        self.reset_parameters()  # 执行显式随机初始化。

    def reset_parameters(self) -> None:  # 定义随机初始化函数。
        nn.init.normal_(self.variable_embedding.weight, mean=0.0, std=0.02)  # 使用正态分布初始化变量 embedding。
        nn.init.normal_(self.sensor_embedding.weight, mean=0.0, std=0.02)  # 使用正态分布初始化传感器 embedding。
        nn.init.normal_(self.level_embedding.weight, mean=0.0, std=0.02)  # 使用正态分布初始化层次 embedding。
        for module in self.modules():  # 遍历当前模块及所有子模块。
            if isinstance(module, nn.Linear):  # 如果子模块是 Linear。
                nn.init.xavier_uniform_(module.weight)  # 使用 Xavier 均匀分布初始化 Linear 权重。
                if module.bias is not None:  # 如果 Linear 存在 bias。
                    nn.init.zeros_(module.bias)  # 将 bias 初始化为 0。

    @staticmethod  # 声明静态方法，不依赖实例状态。
    def parse_level(variable_key: str) -> int:  # 定义从变量键解析 pressure level 的函数。
        parts = str(variable_key).split("-")  # 按连字符拆分变量键。
        if len(parts) >= 2 and parts[-1].isdigit():  # 如果最后一段是数字层次。
            return int(parts[-1])  # 返回 pressure level 整数值。
        return 0  # 无层次变量使用 0 表示。

    def ids_for(self, variables: Iterable[str], sensor: str = "era5") -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # 定义获取变量、层次和传感器 ID 的函数。
        variable_list = list(variables)  # 将变量迭代器固化为列表，保证顺序稳定。
        variable_ids = torch.tensor([self.variable_to_id.get(name, 0) for name in variable_list], dtype=torch.long)  # 将变量名映射为 ID 张量。
        level_ids = torch.tensor([min(self.parse_level(name), self.level_embedding.num_embeddings - 1) for name in variable_list], dtype=torch.long)  # 将层次映射为 embedding ID。
        sensor_ids = torch.full_like(variable_ids, fill_value=self.sensor_to_id.get(sensor, 0))  # 为每个变量生成相同传感器 ID。
        return variable_ids, level_ids, sensor_ids  # 返回三个 ID 张量。

    def make_time_features(self, target_time_unix: torch.Tensor, lead_hours: torch.Tensor) -> torch.Tensor:  # 定义构造连续时间 embedding 的函数。
        seconds_per_day = 86400.0  # 定义一天的秒数。
        seconds_per_year = 365.2425 * seconds_per_day  # 定义近似回归年的秒数。
        unix = target_time_unix.to(dtype=torch.float64).view(-1, 1)  # 将 Unix 秒数整理为 [B,1] 且保持 float64 减少取模误差。
        day_phase = 2.0 * torch.pi * torch.remainder(unix, seconds_per_day) / seconds_per_day  # 计算日周期相位。
        year_phase = 2.0 * torch.pi * torch.remainder(unix, seconds_per_year) / seconds_per_year  # 计算年周期相位。
        features = torch.cat([torch.sin(day_phase), torch.cos(day_phase), torch.sin(year_phase), torch.cos(year_phase)], dim=1).to(dtype=torch.float32)  # 拼接四维周期特征并转回 float32。
        time_emb = self.time_mlp(features)  # 将周期特征映射到 embedding 空间。
        lead_emb = self.lead_time_mlp(lead_hours.float().view(-1, 1) / 240.0)  # 将 lead time 归一化后映射到 embedding 空间。
        return time_emb + lead_emb  # 返回时间与预报时效联合 embedding。
