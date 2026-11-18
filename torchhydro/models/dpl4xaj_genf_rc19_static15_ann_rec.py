"""
dxaj-hsvp-static15-ann 带记录器版本 (继承 dpl4xaj_genf_rc19_static15_ann.py)。
"""

import torch

from torchhydro.models.dpl4xaj_genf_rc19_static15_ann import (
    Xaj4Dpl19Static15,
    DplXajSeparatedStatic15Ann,
)
from torchhydro.models.alpha_recorder import alpha_recorder
from torchhydro.models.param_recorder import param_recorder
from torchhydro.models.static_param_recorder import (
    static_param_recorder,
    DXAJ_PARAM_NAMES,
)


class Xaj4Dpl19Static15Rec(Xaj4Dpl19Static15):
    """记录 15 个静态参数 + 正式期 SM/KI/KG + 正式期 alpha。"""

    def __init__(self, *args, **kwargs):
        super(Xaj4Dpl19Static15Rec, self).__init__(*args, **kwargs)
        self.record_static = True
        self.record_params = True
        self.record_alpha = True

    def forward(self, p_and_e, xc_nn, params15, return_state=False):
        used15 = self.denormalize_params15(params15)

        if self.record_static:
            static_param_recorder.record(used15, param_names=DXAJ_PARAM_NAMES)

        if self.record_params:
            ki, kg = self.adjust_ki_kg(used15[:, self.KI_IDX], used15[:, self.KG_IDX])
            used3 = torch.stack([used15[:, self.SM_IDX], ki, kg], dim=-1)
            t_formal = p_and_e.shape[0] - self.warmup_length
            param_recorder.record(used3.unsqueeze(0).expand(t_formal, -1, -1))

        out = super(Xaj4Dpl19Static15Rec, self).forward(
            p_and_e, xc_nn, params15, return_state=return_state
        )

        if self.record_alpha:
            alpha_recorder.record(self.last_alphas)

        return out


class DplXajSeparatedStatic15AnnRec(DplXajSeparatedStatic15Ann):
    """物理模型换成 Xaj4Dpl19Static15Rec 的 static15-ann。"""

    def __init__(self, **kwargs):
        super(DplXajSeparatedStatic15AnnRec, self).__init__(**kwargs)
        self.pb_model = Xaj4Dpl19Static15Rec(
            infiltration_net=self.infiltration_net,
            blending_net=self.blending_net,
            kernel_size=self.pb_model.kernel_size,
            warmup_length=self.pb_model.warmup_length,
            n_catchment_features=self.n_catchment_features,
            source_book=self.pb_model.source_book,
            source_type=self.pb_model.source_type,
        )
