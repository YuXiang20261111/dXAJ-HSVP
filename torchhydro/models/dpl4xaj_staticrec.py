"""
dpl4xaj_staticrec.py - dxaj (DplLstmXaj) 静态参数记录子类

不改动 dpl4xaj.py 的计算逻辑: DplLstmXajStaticRec 通过 lstm_pbm 的
param_hook 拿到最终参数 (params_[-1], 15 个, 整期沿时间恒定的
"静态参数")，反标准化后推送给 static_param_recorder，由 trainer 按
epoch 聚合保存三个时期 (train/valid/test) 的记录，与 dxaj-hsvp 的
12 个静态参数记录共用同一套记录器与保存格式 (见
static_param_recorder.py)。

参数顺序与 Xaj4Dpl 反标准化顺序一致:
K, B, IM, UM, LM, DM, C, SM, EX, KI, KG, A, THETA, CI, CG
(即 MODEL_PARAM_DICT["xaj_mz"]["param_name"])。
"""

import torch

from torchhydro.models.dpl4xaj import DplLstmXaj, lstm_pbm
from torchhydro.models.static_param_recorder import (
    static_param_recorder,
    DXAJ_PARAM_NAMES,
)


class DplLstmXajStaticRec(DplLstmXaj):
    """DplLstmXaj 子类: 把 15 个时不变参数 (末时刻 LSTM 输出) 推送给
    static_param_recorder。

    与父类唯一差异: forward 时用 param_hook 记录参数, 计算路径完全相同。
    """

    def forward(self, x, z):
        """与父类相同的计算, 额外记录最终参数 (见 dpl4xaj.py lstm_pbm)"""
        q, e = lstm_pbm(
            self.dl_model,
            self.pb_model,
            self.param_func,
            x,
            z,
            param_hook=self._record_static,
        )
        return q

    def _record_static(self, params):
        """反标准化 15 个参数并推送给 static_param_recorder。

        Parameters
        ----------
        params : torch.Tensor [B, 15]
            末时刻归一化参数 (params_[-1])。
        """
        pb = self.pb_model
        scales = [
            pb.k_scale, pb.b_scale, pb.im_sacle, pb.um_scale, pb.lm_scale,
            pb.dm_scale, pb.c_scale, pb.sm_scale, pb.ex_scale, pb.ki_scale,
            pb.kg_scale, pb.a_scale, pb.theta_scale, pb.ci_scale, pb.cg_scale,
        ]
        used = torch.stack(
            [s[0] + params[:, i] * (s[1] - s[0]) for i, s in enumerate(scales)],
            dim=-1,
        )
        static_param_recorder.record(used, param_names=DXAJ_PARAM_NAMES)
