"""
论文发表前的截断版本


dpl4xaj_genf19.py - 自适应蓄满-超渗融合产流 + 动态参数

核心设计：
- 蓄满产流 R_sat 和超渗产流 R_inf 独立计算
- blending_net 自适应学习融合权重 alpha
- 超渗产流只加到地表径流 rs（物理约束）
- 蓄满产流正常做源划分 → rs_sat, ri, rg
- 土壤含水量只用 R_sat 更新

产流流程:
  1. R_sat = calculate_prcp_runoff(PE, ...)     ← 蓄满产流 (完整 PE)
  2. fc = infiltration_net(xc_nn, sat_ratio, PE, B) ← 下渗容量
  3. R_inf = max(0, PE - fc)                    ← 超渗产流
  4. alpha = blending_net(xc_nn, sat_ratio, prcp_intensity) ← 自适应权重
  5. xaj_sources(R_sat) → rs_sat, ri, rg        ← 蓄满做源划分
  6. rs_total = rs_sat + (1-alpha) * R_inf       ← 超渗按权重加到地表
  7. ri, rg 保持不变                              ← 壤中流/地下水只来自蓄满
  8. 土壤含水量用 R_sat 更新                       ← R_inf 不进土壤

  alpha → 1: 蓄满产流主导，退化为纯 XAJ
  alpha → 0: 超渗产流主导，更多地表径流

架构 (来自 genf15/17)：
- static_mlp → 12个静态参数 (K, B, IM, UM, LM, DM, C, EX, A, THETA, CI, CG)
- dynamic_lstm → 3个动态参数 (SM, KI, KG)
- infiltration_net → fc 下渗容量
- blending_net → alpha 自适应融合权重

Author: Based on dpl4xaj_genf18.py
"""

from typing import Optional
import torch
from torch import nn
from torch import Tensor
from torch.nn import functional as F

from torchhydro.configs.model_config import MODEL_PARAM_DICT
from torchhydro.models.ann import SimpleAnn
from torchhydro.models.kernel_conv import KernelConv
from torchhydro.models.simple_lstm import SimpleLSTM

# 从 dpl4xaj.py 导入物理计算函数
from torchhydro.models.dpl4xaj import (
    PRECISION,
    calculate_evap,
    calculate_prcp_runoff,
    calculate_w_storage,
    xaj_sources,
    xaj_sources5mm,
    linear_reservoir,
)

# ============================================================================
# 参数归一化工具函数
# ============================================================================

def safe_normalize_params(gen, param_func="sigmoid", z=None):
    gen = torch.where(torch.isnan(gen), torch.zeros_like(gen), gen)
    if param_func == "sigmoid":
        params_ = torch.sigmoid(gen)
    elif param_func == "clamp":
        params_ = torch.clamp(gen, min=0.0, max=1.0)
    else:
        raise NotImplementedError("Unsupported param function: choose 'sigmoid' or 'clamp'")
    return params_


# ============================================================================
# 神经网络子模块
# ============================================================================

class InfiltrationNet(nn.Module):
    """
    下渗容量神经网络

    根据流域属性、土壤饱和度、有效降水和 B 参数计算下渗容量 fc。
    Softplus 保证 fc > 0。
    """


    def forward(self, xc_nn, sat_ratio, pe, b):
        x = torch.cat([xc_nn, sat_ratio, pe, b], dim=-1)
        return self.net(x)


class BlendingNet(nn.Module):
    """
    融合权重神经网络

    alpha ∈ [0, 1]: alpha→1 蓄满产流主导，alpha→0 超渗产流主导。
    通过神经网络自适应学习决定两种机制的权重。
    """


    def forward(self, xc_nn, sat_ratio, prcp_intensity):
        x = torch.cat([xc_nn, sat_ratio, prcp_intensity], dim=-1)
        return self.net(x)


# ============================================================================
# 蓄满-超渗分离产流计算
# ============================================================================

# ============================================================================
# 主模型: 静态MLP + 动态LSTM + 入渗网络 + XAJ (分离产流版)
# ============================================================================

class DplLstmXajSeparated(nn.Module):
    """
    自适应蓄满-超渗融合 + 动态参数 dPL-XAJ 模型 (genf19)

    架构：
    - static_mlp → 12个静态参数 (从流域属性 xc_nn)
    - dynamic_lstm → 3个动态参数 SM, KI, KG (每个时间步)
    - infiltration_net → fc 下渗容量 (神经网络)
    - blending_net → alpha 自适应融合权重 (神经网络)

    产流方式：
    - 蓄满产流 R_sat: 正常做源划分 → rs_sat, ri, rg
    - 超渗产流 R_inf: 按 (1-alpha) 权重加到地表径流
    - blending_net 自适应学习 alpha: 蓄满主导 vs 超渗主导
    """

    def __init__(
        self,
        n_input_features: int,
        n_hidden_states: int = 256,
        kernel_size: int = 15,
        warmup_length: int = 365,
        n_catchment_features: int = 17,
        n_output: int = 1,
        param_limit_func: str = "sigmoid",
        source_book: str = "HF",
        source_type: str = "sources",
        # MLP 配置
        static_hidden_size: tuple = (64, 32),
        static_dropout: float = 0.1,
        # 入渗/融合网络配置
        inf_hidden_size: int = 32,
        blend_hidden_size: int = 32,
        inf_dropout: float = 0.1,
        blend_dropout: float = 0.1,
    ):
        super().__init__()
        self.n_output = n_output
        self.n_catchment_features = n_catchment_features

        # 1. 静态参数 MLP: xc_nn → 12 个时不变参数
        self.static_mlp = SimpleAnn(
            nx=n_catchment_features,
            ny=12,
            hidden_size=static_hidden_size,
            dr=static_dropout,
        )

        # 2. 动态参数 LSTM: z → 3 个时变参数 (SM, KI, KG)
        self.dynamic_lstm = SimpleLSTM(n_input_features, 3, n_hidden_states)

        # 3. 入渗/融合网络
        self.infiltration_net = InfiltrationNet(
            n_catchment_features=n_catchment_features,
            hidden_size=inf_hidden_size,
            dropout=inf_dropout,
        )
        self.blending_net = BlendingNet(
            n_catchment_features=n_catchment_features,
            hidden_size=blend_hidden_size,
            dropout=blend_dropout,
        )

        # 4. 物理模型
        self.pb_model = Xaj4Dpl19(
            infiltration_net=self.infiltration_net,
            blending_net=self.blending_net,
            kernel_size=kernel_size,
            warmup_length=warmup_length,
            n_catchment_features=n_catchment_features,
            source_book=source_book,
            source_type=source_type,
        )

        self.param_func = param_limit_func
        self.feature_size = 2

    def forward(self, x, z, xc_nn=None):
        """
        Args:
            x: 未归一化输入 [seq, batch, features]
            z: 归一化输入 [seq, batch, features]
            xc_nn: 流域属性 [batch, n_catchment_features]
        """
        batch_size = z.shape[1]
        device = z.device

        # 从 z 中提取静态属性（z 的最后 n_catchment_features 列，时不变）
        xc_nn = z[0, :, -self.n_catchment_features:]


        # 1. 静态 MLP → 12 个时不变参数
        static_raw = self.static_mlp(xc_nn)
        static_params = torch.sigmoid(static_raw)

        # 2. 动态 LSTM → 3 个时变参数 (SM, KI, KG)
        dynamic_raw = self.dynamic_lstm(z)
        dynamic_params = safe_normalize_params(
            gen=dynamic_raw, param_func=self.param_func, z=z
        )

        # 3. 物理模型 (蓄满-超渗分离)
        q, e = self.pb_model(
            x[:, :, :self.feature_size],
            xc_nn,
            static_params,
            dynamic_params,
        )

        if self.n_output == 1:
            return q
        else:
            return torch.cat([q, e], dim=-1)
