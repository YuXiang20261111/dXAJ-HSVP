"""
static_param_recorder.py - 静态参数 (时不变参数) 的三时期 (train/valid/test) 记录器

用途：
  dxaj (DplLstmXajStaticRec, 15 参数) 与 dxaj-hsvp (Xaj4Dpl19Masked, 12 个
  static_mlp 参数) 的静态参数在单个流域内沿时间恒定，但随训练迭代
  (逐 epoch) 演化。模型在 forward 时把每个 batch 的静态参数矩阵
  [B, N]（反标准化后的实际使用值）推送给全局 recorder，trainer 在
  每个 epoch 结束时聚合统计量并保存。

  训练期 batch 列是 (流域, 窗口) 样本的任意混合，逐流域归属不可靠，
  因此训练期只保存跨流域池化的均值与分位数 (csv + 剖面 nc)；
  验证/测试期评估时 batch 列即流域，逐流域值见
  static_param_valid/test_epochN.nc。

保存的文件（位于训练输出目录，即 config["data_cfgs"]["test_path"]）：
  1. static_param_by_epoch.csv
     每个 epoch 每个模式 (train/valid/test) 每个参数一行，列为：
     epoch, mode, param, n_values, mean, std, min, p05, p25, p50, p75,
     p95, max, cv
     统计量为跨流域、跨 batch 的池化分布（静态参数沿时间恒定，
     无 temporal_std 指标）
  2. static_param_profile_by_epoch.nc
     训练期逐 epoch 跨流域池化统计 (netCDF)：
       static_param_mean: dims (epoch, param)
       static_param_q: dims (epoch, param, quantile)，quantile =
         p05,p25,p50,p75,p95
  3. static_param_{tag}_epochN.nc（N 为评估的 epoch 号，tag 为
     record_tag：默认 test，验证期评估置 valid 并输出到
     <test_path>/valid/ 子目录）
     评估集逐流域静态参数值 (netCDF)：连续期为 dims (basin, param)；
     逐事件为 dims (event, basin, param)，每事件只填其所属流域的列
     （其余 NaN），event 坐标为 event_ids；attr epoch。
  4. static_param_record_meta.json
     上述文件的字段说明，供后续可视化调用分析参考。
"""

import json
import os
import threading

import numpy as np

# dxaj-hsvp 的 12 个静态参数 (static_mlp 输出, 与 Xaj4Dpl19 反标准化顺序一致)
HSV_STATIC_PARAM_NAMES = [
    "K", "B", "IM", "UM", "LM", "DM", "C", "EX", "A", "THETA", "CI", "CG",
]
# dxaj 的 15 个参数 (DplLstmXaj 取末时刻参数整期使用, 均为时不变;
# 与 Xaj4Dpl 反标准化顺序 / MODEL_PARAM_DICT["xaj_mz"]["param_name"] 一致)
DXAJ_PARAM_NAMES = [
    "K", "B", "IM", "UM", "LM", "DM", "C", "SM", "EX", "KI", "KG",
    "A", "THETA", "CI", "CG",
]

PROFILE_QS = (0.05, 0.25, 0.5, 0.75, 0.95)


class StaticParamRecorder:
    """收集 forward 过程中的静态参数矩阵，供 trainer 按 epoch 聚合。

    进程级单例 `static_param_recorder`。模型每过一个 batch 调用
    record([B, N], param_names=...)；trainer 在 epoch 边界调用
    reset() / epoch_stats() / epoch_profile()。
    """

    def __init__(self):
        self.enabled = True
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        """清空当前收集的 batch，开始新的一段记录（如新 epoch）"""
        with self._lock:
            self._batches = []

    def record(self, params, param_names=None):
        """记录一个 batch 的静态参数矩阵。

        Parameters
        ----------
        params : torch.Tensor 或 numpy.ndarray, shape [B, N]
            每个样本（列）的 N 个静态参数实际使用值（反标准化后）。
            会被 detach 到 CPU 保存。
        param_names : list of str, 可选
            第 2 维的参数名；缺省用位置编号 p0..pN-1。
        """
        if not self.enabled:
            return
        if hasattr(params, "detach"):
            params = params.detach().cpu().numpy()
        arr = np.asarray(params, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(
                f"static_param_recorder 需要 [B, N] 输入, 得到 {arr.shape}"
            )
        if param_names is None:
            param_names = [f"p{i}" for i in range(arr.shape[1])]
        if len(param_names) != arr.shape[1]:
            raise ValueError(
                f"param_names 长度 {len(param_names)} 与参数数 {arr.shape[1]} 不一致"
            )
        with self._lock:
            self._batches.append((arr, list(param_names)))

    def has_data(self):
        with self._lock:
            return len(self._batches) > 0

    def get_batches(self):
        """返回当前收集的所有 batch（按记录顺序）: list of (values, names)"""
        with self._lock:
            return list(self._batches)

    def epoch_stats(self):
        """聚合当前收集的所有静态参数值（跨样本和 batch）的分布统计量。

        Returns
        -------
        list of dict or None
            [{param, n_values, mean, std, min, p05, p25, p50, p75, p95,
              max, cv}, ...]；无数据时返回 None
        """
        batches = self.get_batches()
        if not batches:
            return None
        names = batches[0][1]
        out = []
        for ch, name in enumerate(names):
            vals = np.concatenate([b[0][:, ch].ravel() for b in batches])
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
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
                }
            )
        return out or None

    def epoch_profile(self, qs=PROFILE_QS):
        """跨流域池化的均值与分位数剖面（训练期用，逐流域归属不可靠）。

        Returns
        -------
        tuple or None
            (param_names, means [N], profile [N, len(qs)], n_values)；
            无数据时返回 None
        """
        batches = self.get_batches()
        if not batches:
            return None
        names = batches[0][1]
        vals = np.concatenate([b[0] for b in batches], axis=0)
        vals = vals[np.isfinite(vals).all(axis=-1)]
        if vals.size == 0:
            return None
        means = vals.mean(axis=0).astype(np.float32)
        # np.quantile(vals, qs, axis=0) 为 [len(qs), N], 转置为 [N, len(qs)]
        profile = np.quantile(vals, qs, axis=0).T.astype(np.float32)
        return names, means, profile, vals.shape[0]


def write_meta_json(out_dir):
    """写出静态参数记录文件的字段说明（每次保存剖面时刷新）"""
    meta = {
        "description": (
            "静态参数 (时不变参数) 在训练期 (逐 epoch)、验证期、测试期的变化"
            "记录。dxaj-hsvp 记录 12 个 static_mlp 参数 (K,B,IM,UM,LM,DM,C,"
            "EX,A,THETA,CI,CG)；dxaj 记录 15 个参数 (xaj_mz 顺序)。值为"
            "反标准化后的实际使用值；静态参数沿时间恒定, 仅在训练迭代中演化。"
            "训练期 batch 列混合流域, 只存跨流域池化统计; 验证/测试期"
            "逐流域值见 static_param_valid/test_epochN.nc。"
        ),
        "files": {
            "static_param_by_epoch.csv": {
                "columns": [
                    "epoch", "mode", "param", "n_values", "mean", "std",
                    "min", "p05", "p25", "p50", "p75", "p95", "max", "cv",
                ],
                "note": (
                    "param: 静态参数名；cv = std/|mean|；统计量为跨流域、"
                    "跨 batch 池化分布；test/valid 行由逐 epoch 评估 "
                    "(model_evaluate, record_tag 区分) 追加，valid 行写于 "
                    "<test_path>/valid/"
                ),
            },
            "static_param_profile_by_epoch.nc": {
                "note": (
                    "训练期逐 epoch 跨流域池化统计 (netCDF)："
                    "static_param_mean dims (epoch, param)；"
                    "static_param_q dims (epoch, param, quantile)，quantile"
                    " = p05,p25,p50,p75,p95。训练期 batch 列混合流域, 不做"
                    "逐流域拆分。验证/测试期逐流域值见 "
                    "static_param_valid/test_epochN.nc"
                ),
            },
            "static_param_{tag}_epochN.nc": {
                "note": (
                    "评估集逐流域静态参数值 (netCDF)，tag 由 "
                    "evaluation_cfgs[record_tag] 决定（默认 test，验证期评估置 "
                    "valid 并输出到 <输出目录>/valid/ 子目录），attr epoch 为"
                    "所用模型 epoch。连续期（每 batch 为流域维分片 [B_i, N]，"
                    "流域数 > batch_size 时沿 basin 维拼接）：dims (basin, "
                    "param)，basin 为流域 id；逐事件（每 batch 单事件 "
                    "[1, N]）：dims (event, basin, param)，每事件只填其所属"
                    "流域的列（其余 NaN），event 坐标为 event_ids，数据集须"
                    "提供 event_basin_ids。"
                ),
            },
        },
    }
    meta_path = os.path.join(out_dir, "static_param_record_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4, ensure_ascii=False)


# 进程级单例：模型记录、trainer 聚合
static_param_recorder = StaticParamRecorder()
