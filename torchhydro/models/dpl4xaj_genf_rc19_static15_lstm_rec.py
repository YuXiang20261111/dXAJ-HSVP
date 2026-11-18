"""
dxaj-hsvp-static15-lstm 带记录器版本 (继承 dpl4xaj_genf_rc19_static15_lstm.py)。
"""

from torchhydro.models.dpl4xaj_genf_rc19_static15_ann_rec import Xaj4Dpl19Static15Rec
from torchhydro.models.dpl4xaj_genf_rc19_static15_lstm import (
    DplXajSeparatedStatic15Lstm,
)


class DplXajSeparatedStatic15LstmRec(DplXajSeparatedStatic15Lstm):
    """物理模型换成 Xaj4Dpl19Static15Rec 的 static15-lstm。"""

    def __init__(self, **kwargs):
        super(DplXajSeparatedStatic15LstmRec, self).__init__(**kwargs)
        self.pb_model = Xaj4Dpl19Static15Rec(
            infiltration_net=self.infiltration_net,
            blending_net=self.blending_net,
            kernel_size=self.pb_model.kernel_size,
            warmup_length=self.pb_model.warmup_length,
            n_catchment_features=self.n_catchment_features,
            source_book=self.pb_model.source_book,
            source_type=self.pb_model.source_type,
        )
