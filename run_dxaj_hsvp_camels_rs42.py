#!/usr/bin/env python3
"""
dxaj-hsvp (DplLstmXajSeparated) 在 CAMELS-US 流域的日尺度模拟一键化脚本。

模型说明:
    - static_mlp      : 流域属性 -> 12 个静态 XAJ 参数
    - dynamic_lstm    : 每个时间步 -> 3 个动态参数 SM, KI, KG
    - infiltration_net: 下渗容量神经网络
    - blending_net    : 自适应融合权重 alpha ∈ [0,1] (alpha→1 蓄满产流主导,
                        alpha→0 超渗产流主导)

输出目录: results/camels_rs<RANDOM_SEED>/camels_dxaj_hsvp_1985-2010_<RUN_TAG>-<TRAIN_EPOCH>epoch-dtorch271
"""

import copy
import json
import os
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from torchhydro import SETTING
from torchhydro.configs.config import cmd, default_config_file, update_cfg
from torchhydro.trainers.trainer import train_and_evaluate

# =============================================================================
# 超参数配置 (直接修改这里)
# =============================================================================
# 模型结构
N_HIDDEN_STATES = 256      # dynamic_lstm 隐层维度
KERNEL_SIZE = 15           # 单位线时长
INF_HIDDEN_SIZE = 32       # infiltration_net 隐层维度
BLEND_HIDDEN_SIZE = 32     # blending_net 隐层维度

# 训练配置
WARMUP_LENGTH = 365        # 预热期 (天)
FORECAST_LENGTH = 365      # 预报/模拟长度 (天)
BATCH_SIZE = 240           # 批次大小
TRAIN_EPOCH = 30            # 训练轮数 (1=smoke test, 完整训练设 30+)

# 运行配置
DEVICES = [4]              # GPU 编号列表, 例如 [0] 或 [0, 1]
RANDOM_SEED = 42           # 随机种子
RUN_TAG = "base"           # 输出目录后缀标签

# =============================================================================
# 固定配置: 时间范围 / 流域 / 变量
# =============================================================================
TRAIN_PERIOD = ["1985-10-01", "1995-10-01"]
VALID_PERIOD = ["1995-10-01", "2000-10-01"]
TEST_PERIOD = ["2000-10-01", "2010-10-01"]

GAGE_ID = [
    "02070000",
    "02177000",
    "03346000",
    "03500000",
    "11532500",
    "12025000",
    "12145500",
    "14306500",
]

VAR_C_CHOSEN_FROM_CAMELS_US = [
    "elev_mean",
    "slope_mean",
    "area_gages2",
    "frac_forest",
    "lai_max",
    "lai_diff",
    "dom_land_cover_frac",
    "dom_land_cover",
    "root_depth_50",
    "soil_depth_statsgo",
    "soil_porosity",
    "soil_conductivity",
    "max_water_content",
    "geol_1st_class",
    "geol_2nd_class",
    "geol_porostiy",
    "geol_permeability",
]

VAR_T = [
    "prcp",
    "PET",
    "dayl",
    "srad",
    "swe",
    "tmax",
    "tmin",
    "vp",
]

MODEL_NAME = "dxaj-hsvp-rec"  # DplLstmXajSeparated: 蓄满-超渗融合 + 动态参数 dXAJ
DATASET_NAME = "DplDataset"
LOSS_FUNC = "RMSESum"
OPTIMIZER = "Adadelta"

# CAMELS 数据路径: hydro_setting.yml 中为相对路径 data/camels, 转成绝对路径,
# 保证脚本从任意目录启动都能找到数据
source_path = os.path.join(
    SETTING["local_data_path"]["datasets-origin"], "camels_us"
)
if not os.path.isabs(source_path):
    source_path = os.path.normpath(os.path.join(PROJECT_ROOT, source_path))

# 输出目录 (按随机种子分组到 results/camels_rs<seed>/, 多种子实验互不覆盖)
OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    f"camels_rs{RANDOM_SEED}",
    f"camels_dxaj_hsvp_1985-2010_{RUN_TAG}-{TRAIN_EPOCH}epoch-rs{RANDOM_SEED}-dtorch271",
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

n_catchment = len(VAR_C_CHOSEN_FROM_CAMELS_US)  # 17 个流域属性
n_input = n_catchment + len(VAR_T)  # 17 属性 + 8 强迫 = 25

# =============================================================================
# 构建 config
# =============================================================================
config = default_config_file()
args = cmd(
    sub=os.path.join("camels", "dxaj_hsvp"),
    source_cfgs={
        "source_name": "camels_us",
        "source_path": source_path,
    },
    ctx=DEVICES,
    rs=RANDOM_SEED,
    model_name=MODEL_NAME,
    model_hyperparam={
        "n_input_features": n_input,
        "n_hidden_states": N_HIDDEN_STATES,
        "kernel_size": KERNEL_SIZE,
        "warmup_length": WARMUP_LENGTH,
        "n_catchment_features": n_catchment,
        "n_output": 1,
        "param_limit_func": "clamp",
        "source_type": "sources",
        "inf_hidden_size": INF_HIDDEN_SIZE,
        "blend_hidden_size": BLEND_HIDDEN_SIZE,
    },
    loss_func=LOSS_FUNC,
    dataset=DATASET_NAME,
    scaler="DapengScaler",
    scaler_params={
        "prcp_norm_cols": ["streamflow"],
        "gamma_norm_cols": [
            "prcp",
            "pr",
            "total_precipitation",
            "potential_evaporation",
            "ET",
            "PET",
            "ET_sum",
            "ssm",
        ],
        "pbm_norm": True,
    },
    gage_id=GAGE_ID,
    train_period=TRAIN_PERIOD,
    valid_period=VALID_PERIOD,
    test_period=TEST_PERIOD,
    batch_size=BATCH_SIZE,
    forecast_history=0,
    forecast_length=FORECAST_LENGTH,
    var_c=VAR_C_CHOSEN_FROM_CAMELS_US,
    var_t=VAR_T,
    var_out=["streamflow"],
    n_output=1,
    fill_nan=["no"],
    target_as_input=0,
    constant_only=0,
    train_epoch=TRAIN_EPOCH,
    save_epoch=1,  # 每个 epoch 都保存模型, 供逐 epoch 评估
    model_loader={"load_way": "specified", "test_epoch": TRAIN_EPOCH},
    calc_metrics=False,  # 指标由 results/calc_epoch_metrics.py 统一计算
    warmup_length=WARMUP_LENGTH,
    min_time_unit="D",  # 日尺度模拟 (config.py 校验只接受 "h" / "D")
    min_time_interval=1,
    opt=OPTIMIZER,
    lr_scheduler={
        epoch: 0.5
        if 1 <= epoch <= 9
        else 0.2
        if 10 <= epoch <= 29
        else 0.1
        if 30 <= epoch <= 69
        else 0.05
        if 70 <= epoch <= 89
        else 0.02
        for epoch in range(1, 101)
    },
    which_first_tensor="sequence",
)
update_cfg(config, args)

config["data_cfgs"]["test_path"] = OUTPUT_DIR
config["evaluation_cfgs"]["record_mode"] = "continuous"
config["data_cfgs"]["validation_path"] = OUTPUT_DIR

# 保存本次运行的参数配置
params_log = {
    "model": MODEL_NAME,
    "dataset": DATASET_NAME,
    "gages": GAGE_ID,
    "device": DEVICES,
    "random_seed": RANDOM_SEED,
    "epochs": TRAIN_EPOCH,
    "n_input_features": n_input,
    "n_catchment_features": n_catchment,
    "n_hidden_states": N_HIDDEN_STATES,
    "kernel_size": KERNEL_SIZE,
    "inf_hidden_size": INF_HIDDEN_SIZE,
    "blend_hidden_size": BLEND_HIDDEN_SIZE,
    "warmup_length": WARMUP_LENGTH,
    "forecast_length": FORECAST_LENGTH,
    "batch_size": BATCH_SIZE,
    "min_time_unit": "D",
    "min_time_interval": 1,
    "train_period": TRAIN_PERIOD,
    "valid_period": VALID_PERIOD,
    "test_period": TEST_PERIOD,
}
params_path = os.path.join(OUTPUT_DIR, "fixed_params.json")
with open(params_path, "w", encoding="utf-8") as f:
    json.dump(params_log, f, indent=4, ensure_ascii=False)

# =============================================================================
# 运行
# =============================================================================

print("=" * 70)
print(f"  dxaj-hsvp (DplLstmXajSeparated) CAMELS-US 日尺度模拟 (run tag: {RUN_TAG})")
print(f"  Gages: {len(GAGE_ID)}  |  GPU: {DEVICES}  |  Epochs: {TRAIN_EPOCH}  |  Seed: {RANDOM_SEED}")
print(f"  n_input={n_input}  n_catchment={n_catchment}  "
      f"n_hidden={N_HIDDEN_STATES}  kernel={KERNEL_SIZE}")
print(f"  inf_hidden={INF_HIDDEN_SIZE}  blend_hidden={BLEND_HIDDEN_SIZE}")
print(f"  warmup={WARMUP_LENGTH}d  forecast={FORECAST_LENGTH}d  "
      f"batch={BATCH_SIZE}")
print(f"  Output: {OUTPUT_DIR}")
print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# 1. 训练 (训练结束后会用 train_epoch 的模型评估一次)
train_and_evaluate(config)

# 验证期评估输出到 valid/ 子目录, 与测试期目录分离避免文件覆盖
VALID_OUT = os.path.join(OUTPUT_DIR, "valid")
os.makedirs(VALID_OUT, exist_ok=True)

# 2. 遍历每个 epoch 评估: 测试期 (run_dir 根) + 验证期 (run_dir/valid/)
for ep in range(1, TRAIN_EPOCH + 1):
    print(f"\n--- Evaluating Epoch {ep}/{TRAIN_EPOCH} (test + valid) ---")
    eval_config = copy.deepcopy(config)
    eval_config["training_cfgs"]["train_mode"] = False
    eval_config["evaluation_cfgs"]["model_loader"] = {
        "load_way": "specified",
        "test_epoch": ep,
    }
    stat_file = os.path.join(OUTPUT_DIR, "dapengscaler_stat.json")
    if os.path.exists(stat_file):
        eval_config["data_cfgs"]["stat_dict_file"] = stat_file
    train_and_evaluate(eval_config)
    # 验证期评估: 数据集换验证期, 输出全落 valid/ 子目录
    valid_eval_config = copy.deepcopy(config)
    valid_eval_config["training_cfgs"]["train_mode"] = False
    valid_eval_config["data_cfgs"]["t_range_test"] = \
        valid_eval_config["data_cfgs"]["t_range_valid"]
    valid_eval_config["data_cfgs"]["test_path"] = VALID_OUT
    valid_eval_config["data_cfgs"]["validation_path"] = VALID_OUT
    valid_eval_config["evaluation_cfgs"]["model_loader"] = {
        "load_way": "pth",
        "pth_path": os.path.join(OUTPUT_DIR, f"model_Ep{ep}.pth"),
    }
    valid_eval_config["evaluation_cfgs"]["record_tag"] = "valid"
    if os.path.exists(stat_file):
        valid_eval_config["data_cfgs"]["stat_dict_file"] = stat_file
    train_and_evaluate(valid_eval_config)

print(f"\n[OK] Done: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  结果保存在: {OUTPUT_DIR}")
print(f"  计算指标: python results/calc_epoch_metrics.py {OUTPUT_DIR}")
print(f"  验证期记录: {VALID_OUT} (epoch*flow_*.nc / metrics_all_epochs.csv)")
