"""
Author: Wenyu Ouyang
Date: 2021-12-31 11:08:29
LastEditTime: 2024-10-29 11:43:09
LastEditors: Wenyu Ouyang
Description: Dicts including models (which are seq-first), losses, and optims
FilePath: \torchhydro\torchhydro\models\model_dict_function.py
Copyright (c) 2021-2022 Wenyu Ouyang. All rights reserved.
"""

from torchhydro.models.dpl4hbv import DplLstmHbv, DplAnnHbv
from torchhydro.models.cudnnlstm import (
    CudnnLstmModel,
    LinearCudnnLstmModel,
    CNN1dLCmodel,
    CudnnLstmModelLstmKernel,
    CudnnLstmModelMultiOutput,
    CpuLstmModel,
)

from torchhydro.models.simple_lstm import SimpleLSTMForecast
from torchhydro.models.seq2seq import (
    GeneralSeq2Seq,
    DataEnhancedModel,
    DataFusionModel,
    Transformer,
)
from torch.optim import Adam, SGD, Adadelta
from torchhydro.models.crits import (
    RMSELoss,
    RmseLoss,
    MultiOutLoss,
    UncertaintyWeights,
    DynamicTaskPrior,
    MultiOutWaterBalanceLoss,
    NSELoss,
    MAPELoss,
    MASELoss,
    MAELoss,
    QuantileLoss,
)
from torchhydro.models.dpl4xaj import DplLstmXaj, DplAnnXaj
from torchhydro.models.dpl4xaj_staticrec import DplLstmXajStaticRec
from torchhydro.models.dpl4xaj_nn4et import DplLstmNnModuleXaj
from torchhydro.models.spplstm import SPP_LSTM_Model, SPP_LSTM_Model_2
from torchhydro.models.dpl4hbv import DplLstmHbv, DplAnnHbv
from torchhydro.models.dpl4gr4j import DplLstmGr4j, DplAnnGr4j


from torchhydro.models.dpl4xaj_genf_rc19 import DplLstmXajSeparated as dplXajS
from torchhydro.models.dpl4xaj_genf_rc19_rec import DplLstmXajSeparatedRec as dplXajSRec

from torchhydro.models.dpl4xaj_genf_rc19_static15_ann import (
    DplXajSeparatedStatic15Ann as dplXajSStatic15Ann,
)
from torchhydro.models.dpl4xaj_genf_rc19_static15_ann_rec import (
    DplXajSeparatedStatic15AnnRec as dplXajSStatic15AnnRec,
)
from torchhydro.models.dpl4xaj_genf_rc19_static15_lstm import (
    DplXajSeparatedStatic15Lstm as dplXajSStatic15Lstm,
)
from torchhydro.models.dpl4xaj_genf_rc19_static15_lstm_rec import (
    DplXajSeparatedStatic15LstmRec as dplXajSStatic15LstmRec,
)

"""
Utility dictionaries to map a string to a class.
"""
pytorch_model_dict = {
    "KuaiLSTM": CudnnLstmModel,
    "CpuLSTM": CpuLstmModel,
    "KaiLSTM": LinearCudnnLstmModel,
    "DapengCNNLSTM": CNN1dLCmodel,
    "LSTMKernel": CudnnLstmModelLstmKernel,
    "KuaiLSTMMultiOut": CudnnLstmModelMultiOutput,
    "DplLstmXaj": DplLstmXaj,   ## dXAJ
    "DplLstmXajStaticRec": DplLstmXajStaticRec,   ## dXAJ + 静态参数记录
    "DplAttrXaj": DplAnnXaj,
    "SPPLSTM": SPP_LSTM_Model,
    "SimpleLSTMForecast": SimpleLSTMForecast,
    "SPPLSTM2": SPP_LSTM_Model_2,
    "Seq2Seq": GeneralSeq2Seq,
    "DataEnhanced": DataEnhancedModel,
    "DataFusion": DataFusionModel,
    "Transformer": Transformer,
    "DplNnModuleXaj": DplLstmNnModuleXaj,   ## dXAJnn
    "DplLstmHbv": DplLstmHbv,
    "DplAnnHbv": DplAnnHbv,
    "DplLstmGr4j": DplLstmGr4j,
    "DplAnnGr4j": DplAnnGr4j,

    "dxaj-hsvp":dplXajS,
    # 带记录器版: 记录 alpha + 动态参数 (SM,KI,KG) + 静态参数 (12个)
    "dxaj-hsvp-rec":dplXajSRec,

    # 全时不变参数 (15 个): 单个网络直接生成 (ann: ANN; lstm: LSTM 取末时刻)
    "dxaj-hsvp-static15-ann":dplXajSStatic15Ann,
    "dxaj-hsvp-static15-ann-rec":dplXajSStatic15AnnRec,
    "dxaj-hsvp-static15-lstm":dplXajSStatic15Lstm,
    "dxaj-hsvp-static15-lstm-rec":dplXajSStatic15LstmRec,
}

pytorch_criterion_dict = {
    "RMSE": RMSELoss,
    # xxxSum means that calculate the criterion for each "feature"(the final dim of output), then sum them up
    "RMSESum": RmseLoss,
    "MultiOutLoss": MultiOutLoss,
    "UncertaintyWeights": UncertaintyWeights,
    "DynamicTaskPrior": DynamicTaskPrior,
    "MultiOutWaterBalanceLoss": MultiOutWaterBalanceLoss,
    "NSELoss": NSELoss,
    "MAPELoss": MAPELoss,
    "MASELoss": MASELoss,
    "MAELoss": MAELoss,
    "QuantileLoss": QuantileLoss,
}

pytorch_opt_dict = {"Adam": Adam, "SGD": SGD, "Adadelta": Adadelta}
