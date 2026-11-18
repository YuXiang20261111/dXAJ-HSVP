"""
论文发表前的截断版本

dxaj-hsvp 15 个参数全时不变: 单个 ANN 直接生成 15 个参数 (xaj_mz 顺序)。
物理模型 Xaj4Dpl19Static15 定义在本文件, static15-lstm 版共用同一个类。
"""

import torch
from torch import nn

from torchhydro.models.ann import SimpleAnn
from torchhydro.models.dpl4xaj import xaj_sources, xaj_sources5mm, linear_reservoir
from torchhydro.models.dpl4xaj_genf_rc19 import (
    InfiltrationNet,
    BlendingNet,
    Xaj4Dpl19,
    xaj_generation_adaptive,
)
from torchhydro.models.kernel_conv import KernelConv


class DplXajSeparatedStatic15Ann(nn.Module):
    """单个 ANN 从流域属性生成 15 个静态参数 + Xaj4Dpl19Static15。"""

    def __init__(
        self,
        n_catchment_features: int = 17,
        kernel_size: int = 15,
        warmup_length: int = 365,
        n_output: int = 1,
        source_book: str = "HF",
        source_type: str = "sources",
        static_hidden_size: tuple = (64, 32),
        static_dropout: float = 0.1,
        inf_hidden_size: int = 32,
        blend_hidden_size: int = 32,
        inf_dropout: float = 0.1,
        blend_dropout: float = 0.1,
    ):
        super(DplXajSeparatedStatic15Ann, self).__init__()
        self.n_output = n_output
        self.n_catchment_features = n_catchment_features
        self.feature_size = 2

        self.param_mlp = SimpleAnn(
            nx=n_catchment_features,
            ny=15,
            hidden_size=static_hidden_size,
            dr=static_dropout,
        )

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

        self.pb_model = Xaj4Dpl19Static15(
            infiltration_net=self.infiltration_net,
            blending_net=self.blending_net,
            kernel_size=kernel_size,
            warmup_length=warmup_length,
            n_catchment_features=n_catchment_features,
            source_book=source_book,
            source_type=source_type,
        )

    def forward(self, x, z, xc_nn=None):
        xc_nn = z[0, :, -self.n_catchment_features:]
        params15 = torch.sigmoid(self.param_mlp(xc_nn))

        q, e = self.pb_model(x[:, :, :self.feature_size], xc_nn, params15)

        if self.n_output == 1:
            return q
        else:
            return torch.cat([q, e], dim=-1)
