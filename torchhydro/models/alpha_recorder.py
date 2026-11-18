"""
alpha_recorder.py - dxaj-hsvp 融合权重 alpha 的训练过程记录器

用途：
  dxaj-hsvp (dpl4xaj_genf_rc19) 的 blending_net 在每个时间步输出融合权重
  alpha ∈ [0, 1]（alpha→1 蓄满产流主导，alpha→0 超渗产流主导）。模型在
  forward 时把每个 batch 的 alpha 矩阵 [T, B] 推送给全局 recorder，trainer
  在每个 epoch 结束时聚合统计量并保存文件，用于探究 alpha 随训练的演化。

保存的文件（位于训练输出目录，即 config["data_cfgs"]["test_path"]）：
  1. alpha_by_epoch.csv
     每个 epoch 一行 (train/valid/test 各一行)，列为 alpha 的分布统计量：
     epoch, mode, n_values, mean, std, min, p05, p25, p50, p75, p95,
     max, frac_gt_05 (alpha > 0.5 的时间占比)
  2. alpha_profile_by_epoch.nc
     每个 epoch 的 alpha 训练期逐时间步分位数剖面 (netCDF)：
       dims (epoch, t, quantile)，alpha_profile [n_epoch, T, 5]
       + counts [n_epoch, T]，quantile 坐标 p05, p25, p50, p75, p95。
     仅训练期（窗口制池化统计），t=0 是训练窗口起点（窗口在事件内
     滑动采样）；验证/测试期逐流域序列见 alpha_valid/test_epochN.nc。
  3. alpha_{tag}_epochN.nc（N 为评估的 epoch 号，tag 为 record_tag：
     默认 test，验证期评估置 valid 并输出到 <test_path>/valid/ 子目录）
     评估集逐流域完整 alpha 序列 (netCDF)：连续期为 dims (time, basin)
     （B=1 也保留流域维，time 为日期坐标）；逐事件（变长）按最长事件 NaN
     补齐为 dims (event, time[, basin])，event 坐标为 event_ids；attr epoch。
  4. alpha_record_meta.json
     上述文件的字段说明，供后续可视化调用分析参考。
"""

import json
import os
import threading

import numpy as np


class AlphaRecorder:
    """收集 forward 过程中的 alpha 矩阵，供 trainer 按 epoch 聚合。

    进程级单例 `alpha_recorder`。模型每过一个 batch 调用 record([T, B])；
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

    def record(self, alpha):
        """记录一个 batch 的 alpha 矩阵。

        Parameters
        ----------
        alpha : torch.Tensor 或 numpy.ndarray, shape [T, B]
            每个时间步、每个样本的融合权重。会被 detach 到 CPU 保存。
        """
        if not self.enabled:
            return
        if hasattr(alpha, "detach"):
            alpha = alpha.detach().cpu().numpy()
        arr = np.asarray(alpha, dtype=np.float32)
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
        """聚合当前收集的所有 alpha 值（跨时间步和样本）的分布统计量。

        Returns
        -------
        dict or None
            n_values, mean, std, min, p05, p25, p50, p75, p95, max,
            frac_gt_05；无数据时返回 None
        """
        batches = self.get_batches()
        if not batches:
            return None
        vals = np.concatenate([b.ravel() for b in batches])
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        q = np.quantile(vals, [0.05, 0.25, 0.5, 0.75, 0.95])
        return {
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
            "frac_gt_05": float((vals > 0.5).mean()),
        }

    def profile_quantiles(self, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
        """逐时间步分位数剖面：每个 t 在所有覆盖该步的样本上取分位数。

        事件长度不一致时（valid/test），t 超过短事件长度的位置其
        counts=0、剖面为 NaN。

        Returns
        -------
        tuple or None
            (t_axis [T], counts [T], profile [T, len(qs)])；无数据时返回 None
        """
        batches = self.get_batches()
        if not batches:
            return None
        max_t = max(b.shape[0] for b in batches)
        counts = np.zeros(max_t, dtype=np.int64)
        profile = np.full((max_t, len(qs)), np.nan, dtype=np.float32)
        for t in range(max_t):
            cols = [b[t].ravel() for b in batches if b.shape[0] > t]
            if cols:
                v = np.concatenate(cols)
                v = v[np.isfinite(v)]
                if v.size:
                    counts[t] = v.size
                    profile[t] = np.quantile(v, qs).astype(np.float32)
        return np.arange(max_t), counts, profile


def write_meta_json(out_dir):
    """写出 alpha 记录文件的字段说明（每次保存剖面时刷新）"""
    meta = {
        "description": (
            "dxaj-hsvp (dpl4xaj_genf_rc19) 融合权重 alpha 的训练过程记录；"
            "alpha = blending_net 输出，∈[0,1]，alpha→1 蓄满产流主导，"
            "alpha→0 超渗产流主导。仅记录正式期（forward 主循环），"
            "warmup 期由独立 init_model 计算且不记录。"
        ),
        "files": {
            "alpha_by_epoch.csv": {
                "columns": [
                    "epoch", "mode", "n_values", "mean", "std", "min",
                    "p05", "p25", "p50", "p75", "p95", "max", "frac_gt_05",
                ],
                "note": (
                    "mode: train/valid/test；frac_gt_05 = alpha>0.5 的时间占比；"
                    "test 行由逐 epoch 评估 (model_evaluate) 追加"
                ),
            },
            "alpha_profile_by_epoch.nc": {
                "note": (
                    "训练期逐 epoch 逐时间步池化分位数剖面 (netCDF)："
                    "dims (epoch, t, quantile)，alpha_profile [n_epoch, T, 5]"
                    "（quantile = p05,p25,p50,p75,p95）+ counts [n_epoch, T]；"
                    "t=0 为训练窗口起点（窗口在事件内滑动）。"
                    "验证/测试期逐流域序列见 alpha_valid/test_epochN.nc"
                ),
            },
            "alpha_{tag}_epochN.nc": {
                "note": (
                    "评估集逐流域完整 alpha 序列 (netCDF)，tag 由 "
                    "evaluation_cfgs[record_tag] 决定（默认 test，验证期评估置 "
                    "valid 并输出到 <输出目录>/valid/ 子目录），attr epoch 为"
                    "所用模型 epoch。连续期（单 batch [T, B]，B=1 也保留流域"
                    "维）：dims (time, basin)，time 为日期坐标、basin 为流域"
                    " id；逐事件（变长）按最长事件 NaN 补齐为 dims "
                    "(event, time[, basin])，event 坐标为 event_ids。"
                ),
            },
        },
    }
    meta_path = os.path.join(out_dir, "alpha_record_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)


# 进程级单例：模型记录、trainer 聚合
alpha_recorder = AlphaRecorder()
