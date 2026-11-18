"""
dxaj-hsvp 15 个参数全时不变: 单个 LSTM 逐时间步生成 15 个参数, 取末时刻整期恒定。
物理模型复用 dpl4xaj_genf_rc19_static15_ann.py 的 Xaj4Dpl19Static15。
"""

from typing import Union
import torch
from torch import nn

from torchhydro.models.dpl4xaj_genf_rc19 import (
    InfiltrationNet,
    BlendingNet,
    safe_normalize_params,
)
from torchhydro.models.dpl4xaj_genf_rc19_static15_ann import Xaj4Dpl19Static15
from torchhydro.models.simple_lstm import SimpleLSTM


class DplXajSeparatedStatic15Lstm(nn.Module):
    """单个 LSTM 生成 15 个静态参数 (末时刻) + Xaj4Dpl19Static15。"""

    def __init__(
        self,
        n_input_features: int,
        n_hidden_states: Union[int, tuple, list] = 256,
        kernel_size: int = 15,
        warmup_length: int = 365,
        n_catchment_features: int = 17,
        n_output: int = 1,
        param_limit_func: str = "sigmoid",
        source_book: str = "HF",
        source_type: str = "sources",
        inf_hidden_size: int = 32,
        blend_hidden_size: int = 32,
        inf_dropout: float = 0.1,
        blend_dropout: float = 0.1,
    ):
        super(DplXajSeparatedStatic15Lstm, self).__init__()
        self.n_output = n_output
        self.n_catchment_features = n_catchment_features
        self.feature_size = 2

        self.param_lstm = SimpleLSTM(n_input_features, 15, n_hidden_states)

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

        self.param_func = param_limit_func

    def forward(self, x, z, xc_nn=None):
        xc_nn = z[0, :, -self.n_catchment_features:]

        params_seq = safe_normalize_params(
            gen=self.param_lstm(z), param_func=self.param_func, z=z
        )
        params15 = params_seq[-1, :, :]

        q, e = self.pb_model(x[:, :, :self.feature_size], xc_nn, params15)

        if self.n_output == 1:
            return q
        else:
            return torch.cat([q, e], dim=-1)
