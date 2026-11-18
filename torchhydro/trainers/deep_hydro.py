"""
Author: Wenyu Ouyang
Date: 2024-04-08 18:15:48
LastEditTime: 2024-11-06 12:05:49
LastEditors: Wenyu Ouyang
Description: HydroDL model class
FilePath: \torchhydro\torchhydro\trainers\deep_hydro.py
Copyright (c) 2024-2024 Wenyu Ouyang. All rights reserved.
"""

import copy
import csv
import os
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from functools import reduce
from typing import Dict, Tuple

import numpy as np
import xarray as xr
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import *
from torch.utils.data import DataLoader
from tqdm import tqdm

from torchhydro.configs.config import update_nested_dict
from torchhydro.datasets.data_dict import datasets_dict
from torchhydro.datasets.data_sets import BaseDataset
from torchhydro.datasets.sampler import (
    fl_sample_basin,
    fl_sample_region,
    data_sampler_dict,
)
from torchhydro.models.model_dict_function import (
    pytorch_criterion_dict,
    pytorch_model_dict,
    pytorch_opt_dict,
)
from torchhydro.models.model_utils import get_the_device
from torchhydro.models.alpha_recorder import alpha_recorder, write_meta_json
from torchhydro.models.param_recorder import (
    PARAM_NAMES,
    param_recorder,
    write_meta_json as write_param_meta_json,
)
from torchhydro.models.static_param_recorder import (
    static_param_recorder,
    write_meta_json as write_static_meta_json,
)
from torchhydro.trainers.train_logger import TrainLogger
from torchhydro.trainers.train_utils import (
    EarlyStopper,
    average_weights,
    denormalize4eval,
    evaluate_validation,
    compute_validation,
    model_infer,
    read_pth_from_model_loader,
    torch_single_train,
)

# 剖面分位数坐标名（与记录器 PROFILE_QS 顺序一致: p05,p25,p50,p75,p95）
PROFILE_Q_NAMES = ["p05", "p25", "p50", "p75", "p95"]


class DeepHydroInterface(ABC):
    """
    An abstract class used to handle different configurations
    of hydrological deep learning models + hyperparams for training, test, and predict functions.
    This class assumes that data is already split into test train and validation at this point.
    """

    def __init__(self, cfgs: Dict):
        """
        Parameters
        ----------
        cfgs
            configs for initializing DeepHydro
        """

        self._cfgs = cfgs

    @property
    def cfgs(self):
        """all configs"""
        return self._cfgs

    @property
    def weight_path(self):
        """weight path"""
        return self._cfgs["model_cfgs"]["weight_path"]

    @weight_path.setter
    def weight_path(self, weight_path):
        self._cfgs["model_cfgs"]["weight_path"] = weight_path

    @abstractmethod
    def load_model(self, mode="train") -> object:
        """Get a Hydro DL model"""
        raise NotImplementedError

    @abstractmethod
    def make_dataset(self, is_tra_val_te: str) -> object:
        """
        Initializes a pytorch dataset.

        Parameters
        ----------
        is_tra_val_te
            train or valid or test

        Returns
        -------
        object
            a dataset class loading data from data source
        """
        raise NotImplementedError

    @abstractmethod
    def model_train(self):
        """
        Train the model
        """
        raise NotImplementedError

    @abstractmethod
    def model_evaluate(self):
        """
        Evaluate the model
        """
        raise NotImplementedError


class DeepHydro(DeepHydroInterface):
    """
    The Base Trainer class for Hydrological Deep Learning models
    """

    def __init__(
        self,
        cfgs: Dict,
        pre_model=None,
    ):
        """
        Parameters
        ----------
        cfgs
            configs for the model
        pre_model
            a pre-trained model, if it is not None,
            we will use its weights to initialize this model
            by default None
        """
        super().__init__(cfgs)
        self.device_num = cfgs["training_cfgs"]["device"] # [0, 1] # 
        self.device = get_the_device(self.device_num)
        self.pre_model = pre_model
        self.model = self.load_model()
        if cfgs["training_cfgs"]["train_mode"]:
            self.traindataset = self.make_dataset("train")
            if cfgs["data_cfgs"]["t_range_valid"] is not None:
                self.validdataset = self.make_dataset("valid")
        self.testdataset: BaseDataset = self.make_dataset("test")
        print(f"Torch is using {str(self.device)}")

    def load_model(self, mode="train"):
        """
        Load a time series forecast model in pytorch_model_dict in model_dict_function.py

        Returns
        -------
        object
            model in pytorch_model_dict in model_dict_function.py
        """
        if mode == "infer":
            self.weight_path = self._get_trained_model()
        elif mode != "train":
            raise ValueError("Invalid mode; must be 'train' or 'infer'")
        model_cfgs = self.cfgs["model_cfgs"]
        model_name = model_cfgs["model_name"]
        if model_name not in pytorch_model_dict:
            raise NotImplementedError(
                f"Error the model {model_name} was not found in the model dict. Please add it."
            )
        if self.pre_model is not None:
            model = self._load_pretrain_model()
        elif self.weight_path is not None:
            # load model from pth file (saved weights and biases)
            model = self._load_model_from_pth()
        else:
            model = pytorch_model_dict[model_name](**model_cfgs["model_hyperparam"])
            # model_data = torch.load(weight_path)
            # model.load_state_dict(model_data)
        if torch.cuda.device_count() > 1 and len(self.device_num) > 1:
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            which_first_tensor = self.cfgs["training_cfgs"]["which_first_tensor"]
            sequece_first = which_first_tensor == "sequence"
            parallel_dim = 1 if sequece_first else 0
            model = nn.DataParallel(model, device_ids=self.device_num, dim=parallel_dim)
        model.to(self.device)
        return model

    def _load_pretrain_model(self):
        """load a pretrained model as the initial model"""
        return self.pre_model

    def _load_model_from_pth(self):
        weight_path = self.weight_path
        model_cfgs = self.cfgs["model_cfgs"]
        model_name = model_cfgs["model_name"]
        model = pytorch_model_dict[model_name](**model_cfgs["model_hyperparam"])
        checkpoint = torch.load(weight_path, map_location=self.device)
        model.load_state_dict(checkpoint)
        print("Weights sucessfully loaded")
        return model

    def make_dataset(self, is_tra_val_te: str):
        """
        Initializes a pytorch dataset.

        Parameters
        ----------
        is_tra_val_te
            train or valid or test

        Returns
        -------
        object
            an object initializing from class in datasets_dict in data_dict.py
        """
        data_cfgs = self.cfgs["data_cfgs"]
        dataset_name = data_cfgs["dataset"]

        if dataset_name in list(datasets_dict.keys()):
            dataset = datasets_dict[dataset_name](data_cfgs, is_tra_val_te)
        else:
            raise NotImplementedError(
                f"Error the dataset {str(dataset_name)} was not found in the dataset dict. Please add it."
            )
        return dataset

    def model_train(self) -> None:
        """train a hydrological DL model"""
        # A dictionary of the necessary parameters for training
        training_cfgs = self.cfgs["training_cfgs"]
        # The file path to load model weights from; defaults to "model_save"
        model_filepath = self.cfgs["data_cfgs"]["test_path"]
        data_cfgs = self.cfgs["data_cfgs"]
        es = None
        if training_cfgs["early_stopping"]:
            es = EarlyStopper(training_cfgs["patience"])
        criterion = self._get_loss_func(training_cfgs)
        opt = self._get_optimizer(training_cfgs)
        scheduler = self._get_scheduler(training_cfgs, opt)
        max_epochs = training_cfgs["epochs"]
        start_epoch = training_cfgs["start_epoch"]
        # use PyTorch's DataLoader to load the data into batches in each epoch
        data_loader, validation_data_loader = self._get_dataloader(
            training_cfgs, data_cfgs
        )

        logger = TrainLogger(model_filepath, self.cfgs, opt)
        # —— alpha 记录 (dxaj-hsvp 融合权重训练过程分析) ——
        alpha_csv_path = os.path.join(
            self.cfgs["data_cfgs"]["test_path"], "alpha_by_epoch.csv"
        )
        alpha_profile_path = os.path.join(
            self.cfgs["data_cfgs"]["test_path"], "alpha_profile_by_epoch.nc"
        )
        train_alpha_profiles = []  # (epoch, (t, counts, profile)) or (epoch, None)
        # —— SM/KI/KG 记录 (dxaj-hsvp-mask 消融实验: 时变 vs 非时变) ——
        param_csv_path = os.path.join(
            self.cfgs["data_cfgs"]["test_path"], "param_by_epoch.csv"
        )
        param_profile_path = os.path.join(
            self.cfgs["data_cfgs"]["test_path"], "param_profile_by_epoch.nc"
        )
        train_param_profiles = []  # (epoch, (t, counts, profile)) or (epoch, None)
        # —— 静态参数记录 (dxaj 15 参数 / dxaj-hsvp 12 参数, 三时期变化) ——
        static_param_csv_path = os.path.join(
            self.cfgs["data_cfgs"]["test_path"], "static_param_by_epoch.csv"
        )
        static_param_profile_path = os.path.join(
            self.cfgs["data_cfgs"]["test_path"], "static_param_profile_by_epoch.nc"
        )
        # (epoch, 池化剖面 or None); epoch 结束即快照,
        # 因为下个 epoch 的 reset 会清空记录器
        train_static_param_profiles = []
        for epoch in range(start_epoch, max_epochs + 1):
            alpha_recorder.reset()
            param_recorder.reset()
            static_param_recorder.reset()
            with logger.log_epoch_train(epoch) as train_logs:
                total_loss, n_iter_ep = torch_single_train(
                    self.model,
                    opt,
                    criterion,
                    data_loader,
                    device=self.device,
                    which_first_tensor=training_cfgs["which_first_tensor"],
                )
                train_logs["train_loss"] = total_loss
                train_logs["model"] = self.model
            train_alpha_profiles.append(
                (epoch, alpha_recorder.profile_quantiles())
            )
            self._log_alpha_epoch(epoch, "train", alpha_csv_path)
            train_param_profiles.append(
                (epoch, param_recorder.profile_quantiles())
            )
            self._log_param_epoch(epoch, "train", param_csv_path)
            train_static_param_profiles.append(
                (epoch, static_param_recorder.epoch_profile())
            )
            self._log_static_param_epoch(epoch, "train", static_param_csv_path)

            valid_loss = None
            valid_metrics = None
            if data_cfgs["t_range_valid"] is not None:
                alpha_recorder.reset()
                param_recorder.reset()
                static_param_recorder.reset()
                with logger.log_epoch_valid(epoch) as valid_logs:
                    valid_loss, valid_metrics = self._1epoch_valid(
                        training_cfgs, criterion, validation_data_loader, valid_logs
                    )
                # 验证期只记池化统计行 (csv)；逐流域完整序列由逐 epoch 评估
                # 存到 valid/ 子目录 (alpha/param_valid_epochN.nc)
                self._log_alpha_epoch(epoch, "valid", alpha_csv_path)
                self._log_param_epoch(epoch, "valid", param_csv_path)
                self._log_static_param_epoch(epoch, "valid", static_param_csv_path)

            self._scheduler_step(training_cfgs, scheduler, valid_loss)
            logger.save_session_param(
                epoch, total_loss, n_iter_ep, valid_loss, valid_metrics
            )
            logger.save_model_and_params(self.model, epoch, self.cfgs)
            if es and not es.check_loss(
                self.model,
                valid_loss,
                self.cfgs["data_cfgs"]["test_path"],
            ):
                print("Stopping model now")
                break
        # 训练结束：保存每个 epoch 的 alpha 训练期逐时间步剖面 (nc)
        self._save_alpha_profiles(alpha_profile_path, train_alpha_profiles)
        # 训练结束：保存每个 epoch 的 SM/KI/KG 训练期逐时间步剖面 (nc)
        self._save_param_profiles(param_profile_path, train_param_profiles)
        # 训练结束：保存每个 epoch 的静态参数跨流域池化剖面 (nc)
        self._save_static_param_profiles(
            static_param_profile_path, train_static_param_profiles
        )
        # logger.plot_model_structure(self.model)
        logger.tb.close()

        # return the trained model weights and bias and the epoch loss
        return self.model.state_dict(), sum(logger.epoch_loss) / len(logger.epoch_loss)

    def _get_scheduler(self, training_cfgs, opt):
        lr_scheduler_cfg = training_cfgs["lr_scheduler"]

        if "lr" in lr_scheduler_cfg and "lr_factor" not in lr_scheduler_cfg:
            scheduler = LambdaLR(opt, lr_lambda=lambda epoch: 1.0)
        elif isinstance(lr_scheduler_cfg, dict) and all(
            isinstance(epoch, int) for epoch in lr_scheduler_cfg
        ):
            scheduler = LambdaLR(
                opt, lr_lambda=lambda epoch: lr_scheduler_cfg.get(epoch, 1.0)
            )
        elif "lr_factor" in lr_scheduler_cfg and "lr_patience" not in lr_scheduler_cfg:
            scheduler = ExponentialLR(opt, gamma=lr_scheduler_cfg["lr_factor"])
        elif "lr_factor" in lr_scheduler_cfg:
            scheduler = ReduceLROnPlateau(
                opt,
                mode="min",
                factor=lr_scheduler_cfg["lr_factor"],
                patience=lr_scheduler_cfg["lr_patience"],
            )
        else:
            raise ValueError("Invalid lr_scheduler configuration")

        return scheduler

    def _scheduler_step(self, training_cfgs, scheduler, valid_loss):
        lr_scheduler_cfg = training_cfgs["lr_scheduler"]
        required_keys = {"lr_factor", "lr_patience"}
        if required_keys.issubset(lr_scheduler_cfg.keys()):
            scheduler.step(valid_loss)
        else:
            scheduler.step()

    def _1epoch_valid(
        self, training_cfgs, criterion, validation_data_loader, valid_logs
    ):
        valid_obss_np, valid_preds_np, valid_loss = compute_validation(
            self.model,
            criterion,
            validation_data_loader,
            device=self.device,
            which_first_tensor=training_cfgs["which_first_tensor"],
        )
        valid_logs["valid_loss"] = valid_loss
        if self.cfgs["evaluation_cfgs"]["calc_metrics"]:
            target_col = self.cfgs["data_cfgs"]["target_cols"]
            valid_metrics = evaluate_validation(
                validation_data_loader,
                valid_preds_np,
                valid_obss_np,
                self.cfgs["evaluation_cfgs"],
                target_col,
            )
            valid_logs["valid_metrics"] = valid_metrics
            return valid_loss, valid_metrics
        return valid_loss, None

    # ------------------------------------------------------------------
    # alpha 记录 (dxaj-hsvp 融合权重训练过程分析)
    # ------------------------------------------------------------------

    ALPHA_CSV_FIELDS = [
        "epoch", "mode", "n_values", "mean", "std", "min",
        "p05", "p25", "p50", "p75", "p95", "max", "frac_gt_05",
    ]

    def _log_alpha_epoch(self, epoch, mode, csv_path):
        """把 alpha_recorder 本 epoch 的分布统计量追加写入 alpha_by_epoch.csv"""
        stats = alpha_recorder.epoch_stats()
        if stats is None:
            return
        # 同一 (epoch, mode) 只记一次：训练结束的 model_evaluate 与显式的
        # 逐 epoch 评估可能对同一模型重复评估（结果相同），去重避免统计污染
        seen = set()
        if os.path.exists(csv_path):
            with open(csv_path, newline="") as f:
                for row in csv.DictReader(f):
                    seen.add((row["epoch"], row["mode"]))
        if (str(epoch), mode) in seen:
            print(f"[alpha] epoch {epoch} {mode}: 与已有记录重复，跳过写入")
            return
        new_file = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.ALPHA_CSV_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow({"epoch": epoch, "mode": mode, **stats})
        print(
            f"[alpha] epoch {epoch} {mode}: mean={stats['mean']:.4f} "
            f"std={stats['std']:.4f} p50={stats['p50']:.4f} "
            f"frac>0.5={stats['frac_gt_05']:.3f} (n={stats['n_values']})"
        )

    def _save_alpha_profiles(self, nc_path, train_profiles):
        """保存每个 epoch 的 alpha 训练期逐时间步分位数剖面为 netCDF
        (训练结束一次性写入)

        dims (epoch, t, quantile)：alpha_profile [n_epoch, T, 5]、counts
        [n_epoch, T]；quantile 坐标 p05,p25,p50,p75,p95。仅训练期（窗口制
        池化统计）；验证/测试期逐流域序列见 alpha_valid/test_epochN.nc。
        """
        train_profiles = [(e, p) for e, p in train_profiles if p is not None]
        if not train_profiles:
            return
        t0, c0, p0 = train_profiles[0][1]
        # 训练窗口长度固定 (warmup+forecast_length)，各 epoch 的 t 轴一致
        epochs = np.array([e for e, _ in train_profiles])
        profile = np.stack([p for _, (_, _, p) in train_profiles])
        counts = np.stack([c for _, (_, c, _) in train_profiles])
        ds = xr.Dataset(
            {"alpha_profile": (("epoch", "t", "quantile"), profile),
             "counts": (("epoch", "t"), counts)},
            coords={"epoch": epochs, "t": t0, "quantile": PROFILE_Q_NAMES},
            attrs={"note": "训练期逐 epoch 逐时间步池化分位数剖面; "
                           "t=0 为训练窗口起点 (窗口在事件内滑动)"},
        )
        ds.to_netcdf(nc_path)
        write_meta_json(os.path.dirname(nc_path))
        print(f"[alpha] 逐 epoch 剖面已保存: {nc_path}")

    def _alpha_test_epoch(self):
        """当前评估所用模型的 epoch 号 (从 model_loader 配置推断)"""
        model_loader = self.cfgs["evaluation_cfgs"].get("model_loader") or {}
        epoch = model_loader.get("test_epoch")
        if epoch is None:
            m = re.search(r"model_Ep(\d+)\.pth", str(model_loader.get("pth_path", "")))
            epoch = int(m.group(1)) if m else None
        return epoch

    def _test_basin_ids(self):
        """测试集 batch 列对应的流域 id（取自 target_scaler 的 basin 坐标）。

        多流域连续期评估时记录器的 batch 为 [T, B]，B 即 target_data 的
        basin 维；取不到 basin 坐标时返回 None。
        """
        try:
            target_data = self.testdataset.target_scaler.data_target
        except AttributeError:
            return None
        if "basin" not in target_data.dims:
            return None
        return [str(b) for b in target_data.coords["basin"].values]

    def _test_times(self):
        """评估数据集的时间轴坐标（连续期评估有日历时返回 datetime64 数组，
        供序列 nc 自带日历；取不到 time 坐标时返回 None）。"""
        try:
            target_data = self.testdataset.target_scaler.data_target
        except AttributeError:
            return None
        if "time" not in target_data.dims:
            return None
        return np.asarray(target_data.coords["time"].values)

    def _record_tag(self):
        """记录文件的 tag（默认 "test"，验证期评估时置 "valid"，
        使 nc/csv 分目录保存时文件名与统计行 mode 区分 test/valid）。"""
        return self.cfgs["evaluation_cfgs"].get("record_tag", "test")

    def _record_mode(self):
        """序列记录的连续期/逐事件判别: evaluation_cfgs["record_mode"]
        必须显式指定 "continuous" (连续期, dims time×basin) 或 "event"
        (逐事件, dims event×time NaN 补齐)；缺省或非法值直接报错，
        不做自动判断（旧 auto 启发式依赖 batch 数/坐标长度等巧合性质，
        不可靠，已废弃）。"""
        mode = self.cfgs["evaluation_cfgs"].get("record_mode")
        if mode not in ("continuous", "event"):
            raise ValueError(
                "evaluation_cfgs 缺少 record_mode; 请显式设置 "
                "'continuous' (连续期评估, 如 CAMELS 日模拟) 或 "
                "'event' (逐事件评估, 如 yihe 次洪)")
        return mode

    def _event_col_mapping(self, batches, basin_ids, tag):
        """逐事件 batch → 所属流域列的索引映射（逐事件记录必用）。

        event 模式要求 dataset 必须提供 event_basin_ids（与 event_ids
        平行, 每事件所属流域, 按 eval 顺序）；缺失或对应不上（数量不符、
        流域不在 basin_ids 内）直接报错, 不做静默退化, 避免不同流域事件
        混进同一列。batch 形状由各调用方自行检查（alpha/param 单列
        [T, 1[, 3]], static 单事件 [1, N]）。返回每 batch 对应 basin_ids
        的列索引。
        """
        event_basin_ids = getattr(self.testdataset, "event_basin_ids", None)
        if event_basin_ids is None:
            raise ValueError(
                f"[{tag}] event 模式要求数据集提供 event_basin_ids 属性"
                f"（与 event_ids 平行, 每事件所属流域）")
        if len(event_basin_ids) != len(batches):
            raise ValueError(
                f"[{tag}] event_basin_ids 数量 {len(event_basin_ids)} 与 "
                f"batch 数 {len(batches)} 不一致")
        if basin_ids is None:
            raise ValueError(
                f"[{tag}] 测试期数据无 basin 坐标, 无法把事件对应到流域列")
        id_to_col = {bid: j for j, bid in enumerate(basin_ids)}
        missing = sorted({b for b in event_basin_ids if b not in id_to_col})
        if missing:
            raise ValueError(
                f"[{tag}] event_basin_ids 含 basin_ids 之外的流域: {missing}")
        return np.array([id_to_col[b] for b in event_basin_ids])

    def _save_alpha_test(self, out_dir):
        """保存评估集完整 alpha 序列为 netCDF 并追加 CSV 统计行

        tag 取 evaluation_cfgs["record_tag"]（默认 "test"，验证期评估置
        "valid"），文件名 alpha_{tag}_epochN.nc，attr epoch 记录所用模型
        epoch。统一按流域维保存（不论 B=1 还是多流域）：
        - 连续期（每 batch 为流域维分片 [T, B_i]，流域数 > batch_size 时
          沿 basin 维拼接）：dims (time, basin)，time 为日期坐标、basin 为
          流域 id 坐标；
        - 逐事件（变长事件）：按最长事件 NaN 补齐为 dims (event, time, basin)，
          event 坐标为 event_ids、basin 为测试期流域 id（每事件只填其
          所属流域的列, 其余 NaN; 数据集必须提供 event_basin_ids, 对应
          不上直接报错）。
        """
        epoch = self._alpha_test_epoch()
        tag = f"epoch{epoch}" if epoch is not None else "final"
        batches = alpha_recorder.get_batches()
        if not batches:
            return
        rec_tag = self._record_tag()
        rec_mode = self._record_mode()
        epoch_attr = int(epoch) if epoch is not None else -1
        basin_ids = self._test_basin_ids()
        times = self._test_times()
        nc_path = os.path.join(out_dir, f"alpha_{rec_tag}_{tag}.nc")
        if rec_mode == "continuous":
            # 连续期：每 batch 是 basin 维的一个分片 [T, B_i]（流域数 >
            # batch_size 时多个 batch，末批可不足 batch_size），按 batch
            # 顺序（shuffle=False，即 basin_ids 顺序）沿 basin 维拼接恢复
            # 全流域 [T, B]；B=1 也保留流域维
            t_len = batches[0].shape[0]
            if any(b.ndim != 2 or b.shape[0] != t_len for b in batches):
                raise ValueError(
                    f"[alpha] record_mode=continuous 但 batch 形状不一致, "
                    f"无法沿 basin 维拼接: {[b.shape for b in batches]}")
            arr = np.concatenate(batches, axis=1)
            if basin_ids is None or len(basin_ids) != arr.shape[1]:
                raise ValueError(
                    f"[alpha] basin_ids 数量 "
                    f"{None if basin_ids is None else len(basin_ids)} 与拼接后"
                    f"流域数 {arr.shape[1]} 不一致")
            if times is None or len(times) < arr.shape[0]:
                raise ValueError(
                    f"[alpha] 时间轴长度 "
                    f"{None if times is None else len(times)} 不足 {arr.shape[0]}")
            # 数据集时间轴含预热期前缀（warmup 不计入 batch），取末尾与
            # batch 等长的部分即模型实际输出期
            times = times[-arr.shape[0]:]
            ds = xr.Dataset(
                {"alpha": (("time", "basin"), arr.astype(np.float32))},
                coords={"time": times, "basin": basin_ids},
                attrs={"epoch": epoch_attr},
            )
            ds.to_netcdf(nc_path)
        else:
            # 逐事件（变长）：NaN 补齐为 (event, time, basin)。basin 坐标用
            # 测试期真实流域 id：每事件只填其所属流域的列（按
            # event_basin_ids 对应），其余 NaN，不同流域事件互不混淆；
            # 数据集必须提供 event_basin_ids，对应不上直接报错
            event_ids = getattr(self.testdataset, "event_ids", None)
            if event_ids is None or len(event_ids) != len(batches):
                event_ids = [f"event_{i}" for i in range(len(batches))]
            if not all(b.ndim == 2 and b.shape[1] == 1 for b in batches):
                raise ValueError(
                    f"[alpha] 逐事件 batch 应为单列 [T, 1], 得到 "
                    f"{[tuple(b.shape) for b in batches]}")
            max_t = max(b.shape[0] for b in batches)
            cols = self._event_col_mapping(batches, basin_ids, tag="alpha")
            n_basin = len(basin_ids)
            arr = np.full((len(batches), max_t, n_basin), np.nan,
                          dtype=np.float32)
            for i, b in enumerate(batches):
                col = b[:, 0]
                arr[i, : col.shape[0], cols[i]] = col.astype(np.float32)
            ds = xr.Dataset(
                {"alpha": (("event", "time", "basin"), arr)},
                coords={"event": list(event_ids),
                        "time": np.arange(max_t),
                        "basin": list(basin_ids)},
                attrs={"epoch": epoch_attr},
            )
            ds.to_netcdf(nc_path)
        self._log_alpha_epoch(
            epoch if epoch is not None else -1,
            rec_tag,
            os.path.join(out_dir, "alpha_by_epoch.csv"),
        )

    # ------------------------------------------------------------------
    # SM/KI/KG 参数记录 (dxaj-hsvp-mask 消融实验: 时变 vs 非时变)
    # ------------------------------------------------------------------

    PARAM_CSV_FIELDS = [
        "epoch", "mode", "param", "n_values", "mean", "std", "min",
        "p05", "p25", "p50", "p75", "p95", "max", "cv", "temporal_std_med",
    ]

    def _log_param_epoch(self, epoch, mode, csv_path):
        """把 param_recorder 本 epoch 的分布统计量追加写入 param_by_epoch.csv"""
        stats = param_recorder.epoch_stats()
        if stats is None:
            return
        # 同一 (epoch, mode, param) 只记一次: 训练结束的 model_evaluate 与显式的
        # 逐 epoch 评估可能对同一模型重复评估 (结果相同), 去重避免统计污染
        seen = set()
        if os.path.exists(csv_path):
            with open(csv_path, newline="") as f:
                for row in csv.DictReader(f):
                    seen.add((row["epoch"], row["mode"], row["param"]))
        rows = [
            {"epoch": epoch, "mode": mode, **s}
            for s in stats
            if (str(epoch), mode, s["param"]) not in seen
        ]
        if not rows:
            return
        new_file = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.PARAM_CSV_FIELDS)
            if new_file:
                writer.writeheader()
            for row in rows:
                writer.writerow(row)
        for row in rows:
            print(
                f"[param] epoch {epoch} {mode} {row['param']}: "
                f"mean={row['mean']:.4f} std={row['std']:.4f} "
                f"cv={row['cv']:.4f} temporal_std_med={row['temporal_std_med']:.4f}"
            )

    def _save_param_profiles(self, nc_path, train_profiles):
        """保存每个 epoch 的 SM/KI/KG 训练期逐时间步分位数剖面为 netCDF
        (训练结束一次性写入)

        dims (epoch, t, param, quantile)：param_profile [n_epoch, T, 3, 5]、
        counts [n_epoch, T]；param 坐标 [SM, KI, KG]、quantile 坐标
        p05,p25,p50,p75,p95。仅训练期（窗口制池化统计）；验证/测试期
        逐流域序列见 param_valid/test_epochN.nc。
        """
        train_profiles = [(e, p) for e, p in train_profiles if p is not None]
        if not train_profiles:
            return
        t0, c0, p0 = train_profiles[0][1]
        # 训练窗口长度固定 (warmup+forecast_length)，各 epoch 的 t 轴一致
        epochs = np.array([e for e, _ in train_profiles])
        profile = np.stack([p for _, (_, _, p) in train_profiles])
        counts = np.stack([c for _, (_, c, _) in train_profiles])
        ds = xr.Dataset(
            {"param_profile": (("epoch", "t", "param", "quantile"), profile),
             "counts": (("epoch", "t"), counts)},
            coords={"epoch": epochs, "t": t0, "param": PARAM_NAMES,
                    "quantile": PROFILE_Q_NAMES},
            attrs={"note": "训练期逐 epoch 逐时间步池化分位数剖面 (SM,KI,KG); "
                           "t=0 为训练窗口起点 (窗口在事件内滑动)"},
        )
        ds.to_netcdf(nc_path)
        write_param_meta_json(os.path.dirname(nc_path))
        print(f"[param] 逐 epoch 剖面已保存: {nc_path}")

    def _save_param_test(self, out_dir):
        """保存评估集完整 SM/KI/KG 参数序列为 netCDF 并追加 CSV 统计行

        tag 取 evaluation_cfgs["record_tag"]（默认 "test"，验证期评估置
        "valid"），文件名 param_{tag}_epochN.nc，attr epoch 记录所用模型
        epoch。统一按流域维保存（不论 B=1 还是多流域）：
        - 连续期（每 batch 为流域维分片 [T, B_i, 3]，流域数 > batch_size
          时沿 basin 维拼接）：dims (time, basin, param)，param 坐标
          [SM, KI, KG]；
        - 逐事件（变长事件）：按最长事件 NaN 补齐为 dims
          (event, time, basin, param)，event 坐标为 event_ids、basin 为
          测试期流域 id（每事件只填其所属流域的列, 其余 NaN; 数据集必须
          提供 event_basin_ids, 对应不上直接报错）。
        """
        epoch = self._alpha_test_epoch()
        tag = f"epoch{epoch}" if epoch is not None else "final"
        batches = param_recorder.get_batches()
        if not batches:
            return
        rec_tag = self._record_tag()
        rec_mode = self._record_mode()
        epoch_attr = int(epoch) if epoch is not None else -1
        basin_ids = self._test_basin_ids()
        times = self._test_times()
        nc_path = os.path.join(out_dir, f"param_{rec_tag}_{tag}.nc")
        if rec_mode == "continuous":
            # 连续期：每 batch 是 basin 维的一个分片 [T, B_i, 3]（流域数 >
            # batch_size 时多个 batch，末批可不足 batch_size），按 batch
            # 顺序（shuffle=False，即 basin_ids 顺序）沿 basin 维拼接恢复
            # 全流域 [T, B, 3]；B=1 也保留流域维
            t_len = batches[0].shape[0]
            if any(b.ndim != 3 or b.shape[0] != t_len for b in batches):
                raise ValueError(
                    f"[param] record_mode=continuous 但 batch 形状不一致, "
                    f"无法沿 basin 维拼接: {[b.shape for b in batches]}")
            arr = np.concatenate(batches, axis=1)
            if basin_ids is None or len(basin_ids) != arr.shape[1]:
                raise ValueError(
                    f"[param] basin_ids 数量 "
                    f"{None if basin_ids is None else len(basin_ids)} 与拼接后"
                    f"流域数 {arr.shape[1]} 不一致")
            if times is None or len(times) < arr.shape[0]:
                raise ValueError(
                    f"[param] 时间轴长度 "
                    f"{None if times is None else len(times)} 不足 {arr.shape[0]}")
            # 数据集时间轴含预热期前缀（warmup 不计入 batch），取末尾与
            # batch 等长的部分即模型实际输出期
            times = times[-arr.shape[0]:]
            ds = xr.Dataset(
                {"params": (("time", "basin", "param"),
                            arr.astype(np.float32))},
                coords={"time": times, "basin": basin_ids,
                        "param": PARAM_NAMES},
                attrs={"epoch": epoch_attr},
            )
            ds.to_netcdf(nc_path)
        else:
            # 逐事件（变长）：NaN 补齐为 (event, time, basin, param)。
            # basin 坐标用测试期真实流域 id：每事件只填其所属流域的列
            # （按 event_basin_ids 对应），其余 NaN，不同流域事件互不混淆；
            # 数据集必须提供 event_basin_ids，对应不上直接报错
            event_ids = getattr(self.testdataset, "event_ids", None)
            if event_ids is None or len(event_ids) != len(batches):
                event_ids = [f"event_{i}" for i in range(len(batches))]
            if not all(b.ndim == 3 and b.shape[1] == 1 for b in batches):
                raise ValueError(
                    f"[param] 逐事件 batch 应为单列 [T, 1, 3], 得到 "
                    f"{[tuple(b.shape) for b in batches]}")
            max_t = max(b.shape[0] for b in batches)
            cols = self._event_col_mapping(batches, basin_ids, tag="param")
            n_basin = len(basin_ids)
            arr = np.full((len(batches), max_t, n_basin, 3), np.nan,
                          dtype=np.float32)
            for i, b in enumerate(batches):
                col = b[:, 0, :]
                arr[i, : col.shape[0], cols[i], :] = col.astype(np.float32)
            ds = xr.Dataset(
                {"params": (("event", "time", "basin", "param"), arr)},
                coords={"event": list(event_ids),
                        "time": np.arange(max_t),
                        "basin": list(basin_ids),
                        "param": PARAM_NAMES},
                attrs={"epoch": epoch_attr},
            )
            ds.to_netcdf(nc_path)
        self._log_param_epoch(
            epoch if epoch is not None else -1,
            rec_tag,
            os.path.join(out_dir, "param_by_epoch.csv"),
        )

    # ------------------------------------------------------------------
    # 静态参数记录 (dxaj 15 参数 / dxaj-hsvp 12 参数: 三时期变化)
    # ------------------------------------------------------------------

    STATIC_PARAM_CSV_FIELDS = [
        "epoch", "mode", "param", "n_values", "mean", "std", "min",
        "p05", "p25", "p50", "p75", "p95", "max", "cv",
    ]

    def _log_static_param_epoch(self, epoch, mode, csv_path):
        """把 static_param_recorder 本 epoch 的分布统计量追加写入
        static_param_by_epoch.csv"""
        stats = static_param_recorder.epoch_stats()
        if stats is None:
            return
        # 同一 (epoch, mode, param) 只记一次: 训练结束的 model_evaluate 与显式的
        # 逐 epoch 评估可能对同一模型重复评估 (结果相同), 去重避免统计污染
        seen = set()
        if os.path.exists(csv_path):
            with open(csv_path, newline="") as f:
                for row in csv.DictReader(f):
                    seen.add((row["epoch"], row["mode"], row["param"]))
        rows = [
            {"epoch": epoch, "mode": mode, **s}
            for s in stats
            if (str(epoch), mode, s["param"]) not in seen
        ]
        if not rows:
            return
        new_file = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.STATIC_PARAM_CSV_FIELDS)
            if new_file:
                writer.writeheader()
            for row in rows:
                writer.writerow(row)
        for row in rows:
            print(
                f"[static_param] epoch {epoch} {mode} {row['param']}: "
                f"mean={row['mean']:.4f} std={row['std']:.4f} "
                f"cv={row['cv']:.4f} (n={row['n_values']})"
            )

    def _save_static_param_profiles(self, nc_path, train_profiles):
        """保存每个 epoch 的训练期静态参数为 netCDF (训练结束一次性写入)

        训练期 batch 列混合流域, 只存跨流域池化统计 (静态参数无时间维):
        - static_param_mean: dims (epoch, param)
        - static_param_q: dims (epoch, param, quantile),
          quantile = p05,p25,p50,p75,p95
        验证/测试期逐流域值见 static_param_valid/test_epochN.nc。
        """
        pooled = [(e, p) for e, p in train_profiles if p is not None]
        if not pooled:
            return
        e0, p0 = pooled[0]
        epochs = np.array([e for e, _ in pooled])
        means = np.stack([p[1] for _, p in pooled])   # [n_epoch, N]
        quants = np.stack([p[2] for _, p in pooled])  # [n_epoch, N, Q]
        ds = xr.Dataset(
            {
                "static_param_mean": (("epoch", "param"), means),
                "static_param_q": (("epoch", "param", "quantile"), quants),
            },
            coords={"epoch": epochs, "param": list(p0[0]),
                    "quantile": PROFILE_Q_NAMES},
            attrs={"note": "训练期逐 epoch 跨流域池化均值与分位数 "
                           "(batch 列混合流域, 不做逐流域拆分)"},
        )
        ds.to_netcdf(nc_path)
        write_static_meta_json(os.path.dirname(nc_path))
        print(f"[static_param] 逐 epoch 池化剖面已保存: {nc_path}")

    def _save_static_param_test(self, out_dir):
        """保存评估集逐流域静态参数值为 netCDF 并追加 CSV 统计行

        tag 取 evaluation_cfgs["record_tag"]（默认 "test"，验证期评估置
        "valid"），文件名 static_param_{tag}_epochN.nc，attr epoch 记录所用
        模型 epoch。静态参数沿时间恒定, 每流域一个值：
        - 连续期（每 batch 为流域维分片 [B_i, N]，流域数 > batch_size 时
          沿 basin 维拼接）：dims (basin, param)，basin 为流域 id；
        - 逐事件（每 batch 单事件 [1, N]）：dims (event, basin, param)，
          event 坐标为 event_ids、basin 为测试期流域 id（每事件只填其
          所属流域的列, 其余 NaN; 数据集必须提供 event_basin_ids）。
        """
        epoch = self._alpha_test_epoch()
        tag = f"epoch{epoch}" if epoch is not None else "final"
        batches = static_param_recorder.get_batches()
        if not batches:
            return
        rec_tag = self._record_tag()
        rec_mode = self._record_mode()
        epoch_attr = int(epoch) if epoch is not None else -1
        basin_ids = self._test_basin_ids()
        n_params = batches[0][0].shape[1]
        param_names = batches[0][1]
        # 参数名由模型在 record 时携带 (HSV_STATIC_PARAM_NAMES /
        # DXAJ_PARAM_NAMES); 同一次评估只跑一个模型, 各 batch 应一致
        if any(b[1] != param_names for b in batches):
            raise ValueError(
                f"[static_param] 各 batch 的参数名不一致: "
                f"{sorted({tuple(b[1]) for b in batches})}")
        nc_path = os.path.join(out_dir, f"static_param_{rec_tag}_{tag}.nc")
        if rec_mode == "continuous":
            if any(b[0].ndim != 2 for b in batches):
                raise ValueError(
                    f"[static_param] record_mode=continuous 但 batch 形状"
                    f"不一致, 无法沿 basin 维拼接: "
                    f"{[b[0].shape for b in batches]}")
            arr = np.concatenate([b[0] for b in batches], axis=0)
            if basin_ids is None or len(basin_ids) != arr.shape[0]:
                raise ValueError(
                    f"[static_param] basin_ids 数量 "
                    f"{None if basin_ids is None else len(basin_ids)} 与拼接后"
                    f"流域数 {arr.shape[0]} 不一致")
            ds = xr.Dataset(
                {"static_param": (("basin", "param"), arr.astype(np.float32))},
                coords={"basin": basin_ids, "param": param_names},
                attrs={"epoch": epoch_attr},
            )
            ds.to_netcdf(nc_path)
        else:
            event_ids = getattr(self.testdataset, "event_ids", None)
            if event_ids is None or len(event_ids) != len(batches):
                raise ValueError(
                    f"[static_param] event_ids 缺失或数量 "
                    f"{None if event_ids is None else len(event_ids)} 与 "
                    f"batch 数 {len(batches)} 不一致")
            # 逐事件: 每 batch 单事件 [1, N]
            if not all(b[0].ndim == 2 and b[0].shape[0] == 1 for b in batches):
                raise ValueError(
                    f"[static_param] 逐事件 batch 应为单事件 [1, N], 得到 "
                    f"{[tuple(b[0].shape) for b in batches]}")
            cols = self._event_col_mapping(
                [b[0] for b in batches], basin_ids, tag="static_param"
            )
            n_basin = len(basin_ids)
            arr = np.full((len(batches), n_basin, n_params), np.nan,
                          dtype=np.float32)
            for i, b in enumerate(batches):
                arr[i, cols[i], :] = b[0][0].astype(np.float32)
            ds = xr.Dataset(
                {"static_param": (("event", "basin", "param"), arr)},
                coords={"event": list(event_ids),
                        "basin": list(basin_ids),
                        "param": param_names},
                attrs={"epoch": epoch_attr},
            )
            ds.to_netcdf(nc_path)
        self._log_static_param_epoch(
            epoch if epoch is not None else -1,
            rec_tag,
            os.path.join(out_dir, "static_param_by_epoch.csv"),
        )

    def _get_trained_model(self):
        model_loader = self.cfgs["evaluation_cfgs"]["model_loader"]
        model_pth_dir = self.cfgs["data_cfgs"]["test_path"]
        return read_pth_from_model_loader(model_loader, model_pth_dir)

    def model_evaluate(self) -> Tuple[Dict, np.array, np.array]:
        """
        A function to evaluate a model, called at end of training.

        Returns
        -------
        tuple[dict, np.array, np.array]
            eval_log, denormalized predictions and observations
        """
        self.model = self.load_model(mode="infer")
        preds_xr, obss_xr = self.inference()
        return preds_xr, obss_xr

    def inference(self) -> Tuple[xr.Dataset, xr.Dataset]:
        """infer using trained model and unnormalized results"""
        data_cfgs = self.cfgs["data_cfgs"]
        training_cfgs = self.cfgs["training_cfgs"]
        evaluation_cfgs = self.cfgs["evaluation_cfgs"]
        device = get_the_device(self.cfgs["training_cfgs"]["device"])
        test_dataloader = self._get_dataloader(training_cfgs, data_cfgs, mode="infer")
        seq_first = training_cfgs["which_first_tensor"] == "sequence"
        self.model.eval()
        # 测试集逐事件 alpha 序列 (dxaj-hsvp 逐 epoch 评估时保存)
        alpha_recorder.reset()
        # 测试集逐事件 SM/KI/KG 序列 (dxaj-hsvp-mask 逐 epoch 评估时保存)
        param_recorder.reset()
        # 测试集逐流域静态参数 (dxaj/dxaj-hsvp 逐 epoch 评估时保存)
        static_param_recorder.reset()
        # here the batch is just an index of lookup table, so any batch size could be chosen
        test_preds = []
        obss = []
        with torch.no_grad():
            for xs, ys in test_dataloader:
                # here the a batch doesn't mean a basin; it is only an index in lookup table
                # for NtoN mode, only basin is index in lookup table, so the batch is same as basin
                # for Nto1 mode, batch is only an index
                ys, pred = model_infer(seq_first, device, self.model, xs, ys)
                test_preds.append(pred.cpu().numpy())
                obss.append(ys.cpu().numpy())

        if alpha_recorder.has_data():
            self._save_alpha_test(data_cfgs["test_path"])
        if param_recorder.has_data():
            self._save_param_test(data_cfgs["test_path"])
        if static_param_recorder.has_data():
            self._save_static_param_test(data_cfgs["test_path"])

        # Check if all batches have the same shape (except batch dim).
        # If not (e.g., per-event eval for flood events with variable lengths),
        # we pad to the max length and build xarray directly.
        can_vstack = all(p.shape[1:] == test_preds[0].shape[1:] for p in test_preds)
        if can_vstack:
            pred = reduce(lambda x, y: np.vstack((x, y)), test_preds)
            obs = reduce(lambda x, y: np.vstack((x, y)), obss)
            if pred.ndim == 2:
                # TODO: check
                # the ndim is 2 meaning we use an Nto1 mode
                # as lookup table is (basin 1's all time length, basin 2's all time length, ...)
                # params of reshape should be (basin size, time length)
                pred = pred.flatten().reshape(test_dataloader.test_data.y.shape[0], -1, 1)
                obs = obs.flatten().reshape(test_dataloader.test_data.y.shape[0], -1, 1)

            if evaluation_cfgs["rolling"]:
                # TODO: now we only guarantee each time has only one value,
                # so we directly reshape the data rather than a real rolling
                ngrid = self.testdataset.ngrid
                nt = self.testdataset.nt
                target_len = len(data_cfgs["target_cols"])
                prec_window = data_cfgs["prec_window"]
                forecast_length = data_cfgs["forecast_length"]
                window_size = prec_window + forecast_length
                rho = data_cfgs["forecast_history"]
                recover_len = nt - rho + prec_window
                samples = int(pred.shape[0] / ngrid)
                pred_ = np.full((ngrid, recover_len, target_len), np.nan)
                obs_ = np.full((ngrid, recover_len, target_len), np.nan)
                # recover pred to pred_ and obs to obs_
                pred_4d = pred.reshape(ngrid, samples, window_size, target_len)
                obs_4d = obs.reshape(ngrid, samples, window_size, target_len)
                for i in range(ngrid):
                    for j in range(recover_len - window_size + 1):
                        pred_[i, j : j + window_size, :] = pred_4d[i, j, :, :]
                for i in range(ngrid):
                    for j in range(recover_len - window_size + 1):
                        obs_[i, j : j + window_size, :] = obs_4d[i, j, :, :]
                pred = pred_.reshape(ngrid, recover_len, target_len)
                obs = obs_.reshape(ngrid, recover_len, target_len)

            pred_xr, obs_xr = denormalize4eval(
                test_dataloader, pred, obs, rolling=evaluation_cfgs["rolling"]
            )
        else:
            # Variable-length events: pad to max length and build xarray directly
            dataset = test_dataloader.dataset
            max_len = max(p.shape[1] for p in test_preds)
            n_events = len(test_preds)
            target_len = test_preds[0].shape[2]
            target_col = data_cfgs["target_cols"]
            event_ids = getattr(
                dataset, "event_ids", [f"event_{i}" for i in range(n_events)]
            )

            pred_padded = np.full(
                (n_events, max_len, target_len), np.nan, dtype=np.float32
            )
            obs_padded = np.full(
                (n_events, max_len, target_len), np.nan, dtype=np.float32
            )
            for i, (p, o) in enumerate(zip(test_preds, obss)):
                seq_len = p.shape[1]
                pred_padded[i, :seq_len, :] = p[0, :, :]
                obs_padded[i, :seq_len, :] = o[0, :, :]

            # For pbm_norm=True, no denormalization is needed; build xarray directly
            units = {col: "unknown" for col in target_col}
            if (
                hasattr(dataset, "target_scaler")
                and dataset.target_scaler is not None
                and dataset.target_scaler.pbm_norm
            ):
                target_units = (
                    getattr(dataset.target_scaler.data_target, "attrs", {})
                    .get("units", {})
                )
                units.update(
                    {k: v for k, v in target_units.items() if k in target_col}
                )

            pred_xr = xr.Dataset()
            obs_xr = xr.Dataset()
            for i, col in enumerate(target_col):
                pred_xr[col] = xr.DataArray(
                    pred_padded[:, :, i],
                    dims=["basin", "time"],
                    coords={"basin": event_ids, "time": np.arange(max_len)},
                    attrs={"units": units.get(col, "unknown")},
                )
                obs_xr[col] = xr.DataArray(
                    obs_padded[:, :, i],
                    dims=["basin", "time"],
                    coords={"basin": event_ids, "time": np.arange(max_len)},
                    attrs={"units": units.get(col, "unknown")},
                )
            pred_xr.attrs["units"] = units
            obs_xr.attrs["units"] = units

        return pred_xr, obs_xr

    def _get_optimizer(self, training_cfgs):
        params_in_opt = self.model.parameters()
        return pytorch_opt_dict[training_cfgs["optimizer"]](
            params_in_opt, **training_cfgs["optim_params"]
        )

    def _get_loss_func(self, training_cfgs):
        criterion_init_params = {}
        if "criterion_params" in training_cfgs:
            loss_param = training_cfgs["criterion_params"]
            if loss_param is not None:
                for key in loss_param.keys():
                    if key == "loss_funcs":
                        criterion_init_params[key] = pytorch_criterion_dict[
                            loss_param[key]
                        ]()
                    else:
                        criterion_init_params[key] = loss_param[key]
        return pytorch_criterion_dict[training_cfgs["criterion"]](
            **criterion_init_params
        )

    def _get_dataloader(self, training_cfgs, data_cfgs, mode="train"):
        if mode == "infer":
            ngrid = self.testdataset.ngrid
            if data_cfgs["sampler"] != "BasinBatchSampler":
                # TODO: this case should be tested more
                return DataLoader(
                    self.testdataset,
                    batch_size=getattr(
                        self.testdataset, "eval_batch_size", training_cfgs["batch_size"]
                    ),
                    shuffle=False,
                    sampler=None,
                    batch_sampler=None,
                    drop_last=False,
                    timeout=0,
                    worker_init_fn=None,
                )
            test_num_samples = self.testdataset.num_samples
            return DataLoader(
                self.testdataset,
                batch_size=test_num_samples // ngrid,
                shuffle=False,
                drop_last=False,
                timeout=0,
            )
        
        worker_num = 0
        pin_memory = False
        if "num_workers" in training_cfgs:
            worker_num = training_cfgs["num_workers"]
            print(f"using {str(worker_num)} workers")
        if "pin_memory" in training_cfgs:
            pin_memory = training_cfgs["pin_memory"]
            print(f"Pin memory set to {str(pin_memory)}")
        sampler = self._get_sampler(data_cfgs, self.traindataset)
        data_loader = DataLoader(
            self.traindataset,
            batch_size=training_cfgs["batch_size"],
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=worker_num,
            pin_memory=pin_memory,
            timeout=0,
        )
        if data_cfgs["t_range_valid"] is not None:
            validation_data_loader = DataLoader(
                self.validdataset,
                batch_size=getattr(
                    self.validdataset, "eval_batch_size", training_cfgs["batch_size"]
                ),
                shuffle=False,
                num_workers=worker_num,
                pin_memory=pin_memory,
                timeout=0,
            )
            return data_loader, validation_data_loader

        return data_loader, None

    def _get_sampler(self, data_cfgs, train_dataset):
        """
        return data sampler based on the provided configuration and training dataset.

        Parameters
        ----------
        data_cfgs : dict
            Configuration dictionary containing parameters for data sampling. Expected keys are:
            - "batch_size": int, size of each batch.
            - "forecast_history": int, number of past time steps to consider.
            - "warmup_length": int, length of the warmup period.
            - "forecast_length": int, number of future time steps to predict.
            - "sampler": dict, containing:
            - "name": str, name of the sampler to use.
            - "sampler_hyperparam": dict, optional hyperparameters for the sampler.
        train_dataset : Dataset
            The training dataset object which contains the data to be sampled. Expected attributes are:
            - ngrid: int, number of grids in the dataset.
            - nt: int, number of time steps in the dataset.

        Returns
        -------
        sampler_class
            An instance of the specified sampler class, initialized with the provided dataset and hyperparameters.

        Raises
        ------
        NotImplementedError
            If the specified sampler name is not found in the `data_sampler_dict`.
        """
        if data_cfgs["sampler"] is None:
            return None
        batch_size = data_cfgs["batch_size"]
        rho = data_cfgs["forecast_history"]
        warmup_length = data_cfgs["warmup_length"]
        horizon = data_cfgs["forecast_length"]
        ngrid = train_dataset.ngrid
        nt = train_dataset.nt
        sampler_name = data_cfgs["sampler"]
        if sampler_name not in data_sampler_dict:
            raise NotImplementedError(f"Sampler {sampler_name} not implemented yet")
        sampler_class = data_sampler_dict[sampler_name]
        sampler_hyperparam = {}
        if sampler_name == "KuaiSampler":
            sampler_hyperparam |= {
                "batch_size": batch_size,
                "warmup_length": warmup_length,
                "rho_horizon": rho + horizon,
                "ngrid": ngrid,
                "nt": nt,
            }
        return sampler_class(train_dataset, **sampler_hyperparam)


class FedLearnHydro(DeepHydro):
    """Federated Learning Hydrological DL model"""

    def __init__(self, cfgs: Dict):
        super().__init__(cfgs)
        # a user group which is a dict where the keys are the user index
        # and the values are the corresponding data for each of those users
        train_dataset = self.traindataset
        fl_hyperparam = self.cfgs["model_cfgs"]["fl_hyperparam"]
        # sample training data amongst users
        if fl_hyperparam["fl_sample"] == "basin":
            # Sample a basin for a user
            user_groups = fl_sample_basin(train_dataset)
        elif fl_hyperparam["fl_sample"] == "region":
            # Sample a region for a user
            user_groups = fl_sample_region(train_dataset)
        else:
            raise NotImplementedError()
        self.user_groups = user_groups

    @property
    def num_users(self):
        """number of users in federated learning"""
        return len(self.user_groups)

    def model_train(self) -> None:
        # BUILD MODEL
        global_model = self.model

        # copy weights
        global_weights = global_model.state_dict()

        # Training
        train_loss, train_accuracy = [], []
        print_every = 2

        training_cfgs = self.cfgs["training_cfgs"]
        model_cfgs = self.cfgs["model_cfgs"]
        max_epochs = training_cfgs["epochs"]
        start_epoch = training_cfgs["start_epoch"]
        fl_hyperparam = model_cfgs["fl_hyperparam"]
        # total rounds in a FL system is max_epochs
        for epoch in tqdm(range(start_epoch, max_epochs + 1)):
            local_weights, local_losses = [], []
            print(f"\n | Global Training Round : {epoch} |\n")

            global_model.train()
            m = max(int(fl_hyperparam["fl_frac"] * self.num_users), 1)
            # randomly select m users, they will be the clients in this round
            idxs_users = np.random.choice(range(self.num_users), m, replace=False)

            for idx in idxs_users:
                # each user will be used to train the model locally
                # user_gourps[idx] means the idx of dataset for a user
                user_cfgs = self._get_a_user_cfgs(idx)
                local_model = DeepHydro(
                    user_cfgs,
                    pre_model=copy.deepcopy(global_model),
                )
                w, loss = local_model.model_train()
                local_weights.append(copy.deepcopy(w))
                local_losses.append(copy.deepcopy(loss))

            # update global weights
            global_weights = average_weights(local_weights)

            # update global weights
            global_model.load_state_dict(global_weights)

            loss_avg = sum(local_losses) / len(local_losses)
            train_loss.append(loss_avg)

            # Calculate avg training accuracy over all users at every epoch
            list_acc = []
            global_model.eval()
            for c in range(self.num_users):
                one_user_cfg = self._get_a_user_cfgs(c)
                local_model = DeepHydro(
                    one_user_cfg,
                    pre_model=global_model,
                )
                acc, _, _ = local_model.model_evaluate()
                list_acc.append(acc)
            values = [list(d.values())[0][0] for d in list_acc]
            filtered_values = [v for v in values if not np.isnan(v)]
            train_accuracy.append(sum(filtered_values) / len(filtered_values))

            # print global training loss after every 'i' rounds
            if (epoch + 1) % print_every == 0:
                print(f" \nAvg Training Stats after {epoch+1} global rounds:")
                print(f"Training Loss : {np.mean(np.array(train_loss))}")
                print("Train Accuracy: {:.2f}% \n".format(100 * train_accuracy[-1]))

    def _get_a_user_cfgs(self, idx):
        """To get a user's configs for local training"""
        user = self.user_groups[idx]

        # update data_cfgs
        # Use defaultdict to collect dates for each basin
        basin_dates = defaultdict(list)

        for _, (basin, time) in user.items():
            basin_dates[basin].append(time)

        # Initialize a list to store distinct basins
        basins = []

        # for each basin, we can find its date range
        date_ranges = {}
        for basin, times in basin_dates.items():
            basins.append(basin)
            date_ranges[basin] = (np.min(times), np.max(times))
        # get the longest date range
        longest_date_range = max(date_ranges.values(), key=lambda x: x[1] - x[0])
        # transform the date range of numpy data into string
        longest_date_range = [
            np.datetime_as_string(dt, unit="D") for dt in longest_date_range
        ]
        user_cfgs = copy.deepcopy(self.cfgs)
        # update data_cfgs
        update_nested_dict(
            user_cfgs, ["data_cfgs", "t_range_train"], longest_date_range
        )
        # for local training in FL, we don't need a validation set
        update_nested_dict(user_cfgs, ["data_cfgs", "t_range_valid"], None)
        # for local training in FL, we don't need a test set, but we should set one to avoid error
        update_nested_dict(user_cfgs, ["data_cfgs", "t_range_test"], longest_date_range)
        update_nested_dict(user_cfgs, ["data_cfgs", "object_ids"], basins)

        # update training_cfgs
        # we also need to update some training params for local training from FL settings
        update_nested_dict(
            user_cfgs,
            ["training_cfgs", "epochs"],
            user_cfgs["model_cfgs"]["fl_hyperparam"]["fl_local_ep"],
        )
        update_nested_dict(
            user_cfgs,
            ["evaluation_cfgs", "test_epoch"],
            user_cfgs["model_cfgs"]["fl_hyperparam"]["fl_local_ep"],
        )
        # don't need to save model weights for local training
        update_nested_dict(
            user_cfgs,
            ["training_cfgs", "save_epoch"],
            None,
        )
        # there are two settings for batch size in configs, we need to update both of them
        update_nested_dict(
            user_cfgs,
            ["training_cfgs", "batch_size"],
            user_cfgs["model_cfgs"]["fl_hyperparam"]["fl_local_bs"],
        )
        update_nested_dict(
            user_cfgs,
            ["data_cfgs", "batch_size"],
            user_cfgs["model_cfgs"]["fl_hyperparam"]["fl_local_bs"],
        )

        # update model_cfgs finally
        # For local model, its model_type is Normal
        update_nested_dict(user_cfgs, ["model_cfgs", "model_type"], "Normal")
        update_nested_dict(
            user_cfgs,
            ["model_cfgs", "fl_hyperparam"],
            None,
        )
        return user_cfgs


class TransLearnHydro(DeepHydro):
    def __init__(self, cfgs: Dict, pre_model=None):
        super().__init__(cfgs, pre_model)

    def load_model(self, mode="train"):
        """Load model for transfer learning"""
        model_cfgs = self.cfgs["model_cfgs"]
        if self.weight_path is None and self.pre_model is None:
            raise NotImplementedError(
                "For transfer learning, we need a pre-trained model"
            )
        model = super().load_model(mode)
        if (
            "weight_path_add" in model_cfgs
            and "freeze_params" in model_cfgs["weight_path_add"]
        ):
            freeze_params = model_cfgs["weight_path_add"]["freeze_params"]
            for param in freeze_params:
                exec(f"model.{param}.requires_grad = False")
        return model

    def _load_model_from_pth(self):
        weight_path = self.weight_path
        model_cfgs = self.cfgs["model_cfgs"]
        model_name = model_cfgs["model_name"]
        model = pytorch_model_dict[model_name](**model_cfgs["model_hyperparam"])
        checkpoint = torch.load(weight_path, map_location=self.device)
        if "weight_path_add" in model_cfgs:
            if "excluded_layers" in model_cfgs["weight_path_add"]:
                # delete some layers from source model if we don't need them
                excluded_layers = model_cfgs["weight_path_add"]["excluded_layers"]
                for layer in excluded_layers:
                    del checkpoint[layer]
                print("sucessfully deleted layers")
            else:
                print("directly loading identically-named layers of source model")
        model.load_state_dict(checkpoint, strict=False)
        print("Weights sucessfully loaded")
        return model


class MultiTaskHydro(DeepHydro):
    def __init__(self, cfgs: Dict, pre_model=None):
        super().__init__(cfgs, pre_model)

    def _get_optimizer(self, training_cfgs):
        params_in_opt = self.model.parameters()
        if training_cfgs["criterion"] == "UncertaintyWeights":
            # log_var = torch.zeros((1,), requires_grad=True)
            log_vars = [
                torch.zeros((1,), requires_grad=True, device=self.device)
                for _ in range(training_cfgs["multi_targets"])
            ]
            params_in_opt = list(self.model.parameters()) + log_vars
        return pytorch_opt_dict[training_cfgs["optimizer"]](
            params_in_opt, **training_cfgs["optim_params"]
        )

    def _get_loss_func(self, training_cfgs):
        if "criterion_params" in training_cfgs:
            loss_param = training_cfgs["criterion_params"]
            if loss_param is not None:
                criterion_init_params = {
                    key: (
                        pytorch_criterion_dict[loss_param[key]]()
                        if key == "loss_funcs"
                        else loss_param[key]
                    )
                    for key in loss_param.keys()
                }
        if training_cfgs["criterion"] == "MultiOutWaterBalanceLoss":
            # TODO: hard code for streamflow and ET
            stat_dict = self.traindataset.target_scaler.stat_dict
            stat_dict_keys = list(stat_dict.keys())
            q_name = np.intersect1d(
                [
                    "usgsFlow",
                    "streamflow",
                    "Q",
                    "qobs",
                ],
                stat_dict_keys,
            )[0]
            et_name = np.intersect1d(
                [
                    "ET",
                    "LE",
                    "GPP",
                    "Ec",
                    "Es",
                    "Ei",
                    "ET_water",
                    # sum pf ET components in PML V2
                    "ET_sum",
                ],
                stat_dict_keys,
            )[0]
            q_mean = self.training.target_scaler.stat_dict[q_name][2]
            q_std = self.training.target_scaler.stat_dict[q_name][3]
            et_mean = self.training.target_scaler.stat_dict[et_name][2]
            et_std = self.training.target_scaler.stat_dict[et_name][3]
            means = [q_mean, et_mean]
            stds = [q_std, et_std]
            criterion_init_params["means"] = means
            criterion_init_params["stds"] = stds
        return pytorch_criterion_dict[training_cfgs["criterion"]](
            **criterion_init_params
        )


class DistributedDeepHydro(MultiTaskHydro):
    # TODO: not finished yet
    def __init__(self, world_size, cfgs: Dict):
        super().__init__(cfgs, cfgs["model_cfgs"]["weight_path"])
        self.world_size = world_size

    def setup(self, rank):
        os.environ["MASTER_ADDR"] = self.cfgs["training_cfgs"]["master_addr"]
        os.environ["MASTER_PORT"] = self.cfgs["training_cfgs"]["port"]
        dist.init_process_group(
            backend="nccl", init_method="env://", world_size=self.world_size, rank=rank
        )
        torch.cuda.set_device(rank)
        self.device = torch.device(rank)
        self.rank = rank

    def cleanup(self):
        dist.destroy_process_group()

    def load_model(self, mode="train"):
        if mode == "infer":
            if self.weight_path is None:
                # for continue training
                self.weight_path = self._get_trained_model()
        elif mode != "train":
            raise ValueError("Invalid mode; must be 'train' or 'infer'")
        model_cfgs = self.cfgs["model_cfgs"]
        model_name = model_cfgs["model_name"]
        if model_name not in pytorch_model_dict:
            raise NotImplementedError(
                f"Error the model {model_name} was not found in the model dict. Please add it."
            )
        if self.pre_model is not None:
            return self._load_pretrain_model()
        elif self.weight_path is not None:
            # load model from pth file (saved weights and biases)
            return self._load_model_from_pth()
        else:
            return pytorch_model_dict[model_name](**model_cfgs["model_hyperparam"])

    def model_train(self):
        model = self.load_model().to(self.device)
        self.model = DDP(model, device_ids=[self.rank])
        training_cfgs = self.cfgs["training_cfgs"]
        # The file path to load model weights from; defaults to "model_save"
        model_filepath = self.cfgs["data_cfgs"]["test_path"]
        data_cfgs = self.cfgs["data_cfgs"]
        es = None
        if training_cfgs["early_stopping"]:
            es = EarlyStopper(training_cfgs["patience"])
        criterion = self._get_loss_func(training_cfgs)
        opt = self._get_optimizer(training_cfgs)
        scheduler = self._get_scheduler(training_cfgs, opt)
        max_epochs = training_cfgs["epochs"]
        start_epoch = training_cfgs["start_epoch"]
        # use PyTorch's DataLoader to load the data into batches in each epoch
        data_loader, validation_data_loader = self._get_dataloader(
            training_cfgs, data_cfgs
        )
        logger = TrainLogger(model_filepath, self.cfgs, opt)
        for epoch in range(start_epoch, max_epochs + 1):
            data_loader.sampler.set_epoch(epoch)
            with logger.log_epoch_train(epoch) as train_logs:
                total_loss, n_iter_ep = torch_single_train(
                    self.model,
                    opt,
                    criterion,
                    data_loader,
                    device=self.device,
                    which_first_tensor=training_cfgs["which_first_tensor"],
                )
                train_logs["train_loss"] = total_loss
                train_logs["model"] = self.model

            valid_loss = None
            valid_metrics = None
            if data_cfgs["t_range_valid"] is not None:
                with logger.log_epoch_valid(epoch) as valid_logs:
                    valid_loss, valid_metrics = self._1epoch_valid(
                        training_cfgs, criterion, validation_data_loader, valid_logs
                    )

            self._scheduler_step(training_cfgs, scheduler, valid_loss)
            logger.save_session_param(
                epoch, total_loss, n_iter_ep, valid_loss, valid_metrics
            )
            logger.save_model_and_params(self.model, epoch, self.cfgs)
            if es and not es.check_loss(
                self.model,
                valid_loss,
                self.cfgs["data_cfgs"]["test_path"],
            ):
                print("Stopping model now")
                break
        # if self.rank == 0:
        # logging.log(1, f"Training complete in: {time.time() - start_time:.2f} seconds"

    def run(self):
        self.setup(self.rank)
        self.model_train()
        self.model_evaluate()
        self.cleanup()


def train_worker(rank, world_size, cfgs):
    trainer = DistributedDeepHydro(world_size, cfgs)
    trainer.rank = rank
    trainer.run()


model_type_dict = {
    "Normal": DeepHydro,
    "FedLearn": FedLearnHydro,
    "TransLearn": TransLearnHydro,
    "MTL": MultiTaskHydro,
    "DDP_MTL": DistributedDeepHydro,
}
