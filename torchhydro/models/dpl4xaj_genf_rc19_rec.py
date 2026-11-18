"""
dpl4xaj_genf_rc19_rec.py - dxaj-hsvp 带记录器版本 (基于 dpl4xaj_genf_rc19.py)

不改动基类 dpl4xaj_genf_rc19.py, 通过继承添加三个记录器:
  - param_recorder: 正式期实际使用的 SM/KI/KG [T, B, 3]
  - alpha_recorder: 正式期融合权重 alpha [T, B]
  - static_param_recorder: 12 个静态参数 [B, 12]

记录文件由 trainer 按 epoch 聚合保存到训练输出目录, 字段说明见各记录器的
*_record_meta.json

Author: Based on dpl4xaj_genf_rc19.py and dpl4xaj_genf_rc19_mask.py
"""

import torch

from torchhydro.models.dpl4xaj_genf_rc19 import (
    DplLstmXajSeparated,
    Xaj4Dpl19,
    safe_normalize_params,
)
from torchhydro.models.alpha_recorder import alpha_recorder
from torchhydro.models.param_recorder import param_recorder
from torchhydro.models.static_param_recorder import (
    static_param_recorder,
    HSV_STATIC_PARAM_NAMES,
)


# ============================================================================
# 带参数记录的物理模型
# ============================================================================

class Xaj4Dpl19Rec(Xaj4Dpl19):
    """Xaj4Dpl19 记录子类: 把三个记录器的数据统一从这里推送。

    - param_recorder: 正式期实际使用的 SM/KI/KG (父类 forward 的正式期
      循环排除预热期, 因此这里在调用父类前先对整条序列做同样的运算
      并切片 [warmup_length:])
    - static_param_recorder: 12 个静态参数 (沿时间恒定)
    - alpha_recorder: 正式期融合权重 (由父类 forward 计算后留在
      self.last_alphas, 这里在调用父类后读取推送)
    """

    def __init__(self, *args, **kwargs):
        super(Xaj4Dpl19Rec, self).__init__(*args, **kwargs)
        # 是否把正式期逐时间步的 (SM, KI, KG) 推送给 param_recorder
        self.record_params = True
        # 是否把静态参数 (12 个) 推送给 static_param_recorder
        self.record_static = True
        # 是否把正式期融合权重 alpha 推送给 alpha_recorder
        self.record_alpha = True

    def forward(
        self,
        p_and_e,
        xc_nn,
        static_params,
        dynamic_params,
        return_state=False,
    ):
        # ===== 反标准化 + ki/kg 约束 (逐元素, 整条序列) =====
        sm_seq = self.sm_scale[0] + dynamic_params[:, :, 0] * (
            self.sm_scale[1] - self.sm_scale[0]
        )
        ki_seq = self.ki_scale[0] + dynamic_params[:, :, 1] * (
            self.ki_scale[1] - self.ki_scale[0]
        )
        kg_seq = self.kg_scale[0] + dynamic_params[:, :, 2] * (
            self.kg_scale[1] - self.kg_scale[0]
        )
        ki_eff, kg_eff = self.adjust_ki_kg(ki_seq, kg_seq)

        if self.record_params:
            # 正式期 (warmup 后) 实际使用值 [T, B, 3]
            used = torch.stack([sm_seq, ki_eff, kg_eff], dim=-1)
            param_recorder.record(used[self.warmup_length:])

        if self.record_static:
            # 静态参数实际使用值 [B, 12]
            static_param_recorder.record(
                self.denormalize_static(static_params),
                param_names=HSV_STATIC_PARAM_NAMES,
            )

        out = super(Xaj4Dpl19Rec, self).forward(
            p_and_e, xc_nn, static_params, dynamic_params, return_state=return_state
        )

        if self.record_alpha:
            # 父类 forward 已把正式期 alpha 矩阵留在 self.last_alphas
            alpha_recorder.record(self.last_alphas)

        return out


# ============================================================================
# 带记录器的主模型
# ============================================================================

class DplLstmXajSeparatedRec(DplLstmXajSeparated):
    """dxaj-hsvp 带记录器版本 (genf19 + recorders)。

    与 DplLstmXajSeparated 的差异:
      - 物理模型换成 Xaj4Dpl19Rec, 记录正式期实际使用的参数值
      - 记录三类数据:
        * alpha: 正式期融合权重 [T, B]
        * 动态参数: SM/KI/KG [T, B, 3]
        * 静态参数: 12 个参数 [B, 12]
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
        super(DplLstmXajSeparatedRec, self).__init__(
            n_input_features=n_input_features,
            n_hidden_states=n_hidden_states,
            kernel_size=kernel_size,
            warmup_length=warmup_length,
            n_catchment_features=n_catchment_features,
            n_output=n_output,
            param_limit_func=param_limit_func,
            source_book=source_book,
            source_type=source_type,
            static_hidden_size=static_hidden_size,
            static_dropout=static_dropout,
            inf_hidden_size=inf_hidden_size,
            blend_hidden_size=blend_hidden_size,
            inf_dropout=inf_dropout,
            blend_dropout=blend_dropout,
        )

        # 物理模型换成带参数记录的子类 (网络结构与父类完全一致)
        self.pb_model = Xaj4Dpl19Rec(
            infiltration_net=self.infiltration_net,
            blending_net=self.blending_net,
            kernel_size=self.pb_model.kernel_size,
            warmup_length=self.pb_model.warmup_length,
            n_catchment_features=n_catchment_features,
            source_book=self.pb_model.source_book,
            source_type=self.pb_model.source_type,
        )
