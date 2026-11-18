"""
param_recorder.py - dxaj-hsvp 动态参数 SM/KI/KG 的训练过程记录器

用途：
  dxaj-hsvp (dpl4xaj_genf_rc19) 每个时间步使用动态参数 SM, KI, KG（由
  dynamic_lstm 生成）或非时变参数（由 static_param_3 生成，经 mask_dynamic
  选择）。模型在 forward 时把每个 batch 的正式期参数矩阵 [T, B, 3]
  （第 3 维依次为 SM, KI, KG 实际使用值）推送给全局 recorder，trainer
  在每个 epoch 结束时聚合统计量并保存文件，用于消融实验分析：
  “哪些参数需要随时间变化，哪些可以固定？”

  固定参数在单个流域内沿时间为平直线 (temporal_std=0)，时变参数
  随降雨等强迫波动，剖面与 temporal_std_med 可直观区分两者。

保存的文件（位于训练输出目录，即 config["data_cfgs"]["test_path"]）：
  1. param_by_epoch.csv
     每个 epoch 一行 (train/valid/test)，每个参数 (SM/KI/KG) 各一行，列为：
     epoch, mode, param, n_values, mean, std, min, p05, p25, p50, p75,
     p95, max, cv, temporal_std_med
     temporal_std_med = 各流域时间方向 std 的中位数：时变参数 > 0，
     固定参数 = 0（消融实验的核心判别指标）
  2. param_profile_by_epoch.nc
     每个 epoch 每个参数的训练期逐时间步分位数剖面 (netCDF)：
       dims (epoch, t, param, quantile)，
       param_profile [n_epoch, T, 3, 5] + counts [n_epoch, T]，
       quantile 坐标 p05, p25, p50, p75, p95；counts=0 处剖面为 NaN。
     仅训练期（窗口制池化统计），t=0 是训练窗口起点；验证/测试期
     逐流域序列见 param_valid/test_epochN.nc。
  3. param_{tag}_epochN.nc（N 为评估的 epoch 号，tag 为 record_tag：
     默认 test，验证期评估置 valid 并输出到 <test_path>/valid/ 子目录）
     评估集逐流域完整 SM/KI/KG 参数序列 (netCDF)：连续期为 dims
     (time, basin, param)（B=1 也保留流域维，param = [SM, KI, KG]）；
     逐事件（变长）按最长事件 NaN 补齐为 dims (event, time, basin,
     param)，每事件只填其所属流域的列（其余 NaN），event 坐标为
     event_ids；attr epoch。
  4. param_record_meta.json
     上述文件的字段说明，供后续可视化调用分析参考。
"""

import json
import os
import threading

import numpy as np

PARAM_NAMES = ["SM", "KI", "KG"]
PROFILE_QS = (0.05, 0.25, 0.5, 0.75, 0.95)


class ParamRecorder:
    """收集 forward 过程中的 SM/KI/KG 矩阵，供 trainer 按 epoch 聚合。

    进程级单例 `param_recorder`。模型每过一个 batch 调用 record([T, B, 3])；
    trainer 在 epoch 边界调用 reset() / epoch_stats() / profile_quantiles()。
    """

    def __init__(self):
        self.enabled = True
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """清空当前收集的 batch，开始新的一段记录（如新 epoch）"""
        with self._lock:
            self._batches = []

    def record(self, params):
        """记录一个 batch 的参数矩阵。

        Parameters
        ----------
        params : torch.Tensor 或 numpy.ndarray, shape [T, B, 3]
            每个时间步、每个样本的 (SM, KI, KG) 实际使用值。
            会被 detach 到 CPU 保存。
        """
        if not self.enabled:
            return
        if hasattr(params, "detach"):
            params = params.detach().cpu().numpy()
        arr = np.asarray(params, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(
                f"param_recorder 需要 [T, B, 3] 输入, 得到 {arr.shape}"
            )
        with self._lock:
            self._batches.append(arr)

    def has_data(self):
        with self._lock:
            return len(self._batches) > 0

    def get_batches(self):
        """返回当前收集的所有 batch（按记录顺序）"""
        with self._lock:
            return list(self._batches)

    def epoch_stats(self):
        """聚合当前收集的所有参数值（跨时间步和样本）的分分布统计量。

        Returns
        -------
        list of dict or None
            [{param, n_values, mean, std, min, p05, p25, p50, p75, p95,
              max, cv, temporal_std_med}, ...] 按 SM, KI, KG 顺序；
            无数据时返回 None
        """
        batches = self.get_batches()
        if not batches:
            return None
        out = []
        for ch, name in enumerate(PARAM_NAMES):
            vals = np.concatenate([b[:, :, ch].ravel() for b in batches])
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            # 各流域 (batch) 沿时间方向的 std: 时变参数 > 0, 固定参数 = 0
            t_std = [
                b[:, j, ch].std()
                for b in batches
                for j in range(b.shape[1])
            ]
            t_std = np.array(t_std)
            t_std = t_std[np.isfinite(t_std)]
            q = np.quantile(vals, PROFILE_QS)
            out.append(
                {
                    "param": name,
                    "n_values": int(vals.size),
                    "mean": float(vals.mean()),
                    "std": float(vals.std()),
                    "min": float(vals.min()),
                    "p05": float(q[0]),
                    "p25": float(q[1]),
                    "p50": float(q[2]),
                    "p75": float(q[3]),
                    "p95": float(q[4]),
                    "max": float(vals.max()),
                    "cv": float(vals.std() / (abs(vals.mean()) + 1e-8)),
                    "temporal_std_med": float(np.median(t_std)) if t_std.size else float("nan"),
                }
            )
        return out or None

    def profile_quantiles(self, qs=PROFILE_QS):
        """逐时间步分位数剖面：每个 t 在所有覆盖该步的样本上取分位数。

        第 3 维依次为 SM, KI, KG；事件长度不一致时（valid/test），
        t 超过短事件长度的位置 counts=0、剖面为 NaN。

        Returns
        -------
        tuple or None
            (t_axis [T], counts [T], profile [T, 3, len(qs)])；无数据时返回 None
        """
        batches = self.get_batches()
        if not batches:
            return None
        max_t = max(b.shape[0] for b in batches)
        counts = np.zeros(max_t, dtype=np.int64)
        profile = np.full((max_t, 3, len(qs)), np.nan, dtype=np.float32)
        for t in range(max_t):
            cols = [b[t] for b in batches if b.shape[0] > t]  # [B, 3]
            if cols:
                v = np.concatenate(cols, axis=0)
                v = v[np.isfinite(v).all(axis=-1)]
                if v.size:
                    counts[t] = v.shape[0]
                    # np.quantile(v, qs, axis=0) 为 [len(qs), 3], 转置为 [3, len(qs)]
                    profile[t] = np.quantile(v, qs, axis=0).T.astype(np.float32)
        return np.arange(max_t), counts, profile


def write_meta_json(out_dir):
    """写出参数记录文件的字段说明（每次保存剖面时刷新）"""
    meta = {
        "description": (
            "dxaj-hsvp (dpl4xaj_genf_rc19) 动态参数 SM/KI/KG 的训练过程记录"
            " (mask_dynamic 消融实验)。记录正式期 (warmup 后) 每个时间步的"
            " 实际使用值；固定参数 (mask=0) 在单个流域内沿时间为平直线,"
            " temporal_std_med=0。"
        ),
        "files": {
            "param_by_epoch.csv": {
                "columns": [
                    "epoch", "mode", "param", "n_values", "mean", "std",
                    "min", "p05", "p25", "p50", "p75", "p95", "max", "cv",
                    "temporal_std_med",
                ],
                "note": (
                    "param: SM/KI/KG；cv = std/|mean|；"
                    "temporal_std_med = 各流域时间方向 std 的中位数, "
                    "时变参数 > 0, 固定参数 = 0；"
                    "test/valid 行由逐 epoch 评估 (model_evaluate, "
                    "record_tag 区分) 追加，valid 行写于 <test_path>/valid/"
                ),
            },
            "param_profile_by_epoch.nc": {
                "note": (
                    "训练期逐 epoch 逐时间步池化分位数剖面 (netCDF)："
                    "dims (epoch, t, param, quantile)，param_profile "
                    "[n_epoch, T, 3, 5]（param = SM, KI, KG；quantile = "
                    "p05,p25,p50,p75,p95）+ counts [n_epoch, T]；"
                    "t=0 为训练窗口起点（窗口在事件内滑动）。"
                    "验证/测试期逐流域序列见 param_valid/test_epochN.nc"
                ),
            },
            "param_{tag}_epochN.nc": {
                "note": (
                    "评估集逐流域完整参数序列 (netCDF)，tag 由 "
                    "evaluation_cfgs[record_tag] 决定（默认 test，验证期评估置 "
                    "valid 并输出到 <输出目录>/valid/ 子目录），attr epoch 为"
                    "所用模型 epoch。连续期（每 batch 为流域维分片 "
                    "[T, B_i, 3]，流域数 > batch_size 时沿 basin 维拼接，"
                    "B=1 也保留流域维）：dims (time, basin, param)，time 为日期坐标、"
                    "basin 为流域 id、param = [SM, KI, KG]；逐事件（变长）按"
                    "最长事件 NaN 补齐为 dims (event, time[, basin], param)，"
                    "event 坐标为 event_ids；basin 为测试期流域 id, 每事件"
                    "只填其所属流域的列（其余 NaN）, 数据集须提供 "
                    "event_basin_ids。"
                ),
            },
        },
    }
    meta_path = os.path.join(out_dir, "param_record_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)


# 进程级单例：模型记录、trainer 聚合
param_recorder = ParamRecorder()
