import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from torchhydro.datasets.data_sets import DplDataset
from torchhydro.datasets.data_utils import warn_if_nan


class ChuheDplDataset(DplDataset):
    """DplDataset for Chuhe flood events.

    Key features:
    1. No global NaN interpolation between events (events are isolated)
    2. Training samples only generated within valid event segments
    3. Windows cannot cross event boundaries

    Usage notes:
    - Make sure chuhe_prep.py has been run to generate event_segments.json
    - For valid/test, it is recommended to set batch_size=1 and use a
      time period that covers only a single event, to avoid NaN gaps.
    """

    def __init__(self, data_cfgs: dict, is_tra_val_te: str):
        self.event_segments = self._load_event_segments(data_cfgs)
        self.event_ids = []  # populated in _create_lookup_table
        super().__init__(data_cfgs, is_tra_val_te)
        # Eval mode returns variable-length events; must use batch_size=1
        self.eval_batch_size = 1

    def _load_event_segments(self, data_cfgs):
        source_path = data_cfgs["source_cfgs"]["source_path"]
        seg_path = os.path.join(source_path, "event_segments.json")
        if not os.path.exists(seg_path):
            raise FileNotFoundError(
                f"Event segments file not found: {seg_path}. "
                f"Please run chuhe_prep.py first."
            )
        with open(seg_path, "r") as f:
            return json.load(f)

    def _kill_nan(self, x, y, c):
        """Override to disable global NaN interpolation.

        For event-based data, NaN values between events must NOT be
        interpolated. We rely on _create_lookup_table to filter out
        any windows that contain NaN.
        """
        warn_if_nan(x, nan_mode="all")
        warn_if_nan(y, nan_mode="all")
        warn_if_nan(c, nan_mode="all")
        return x, y, c

    def _create_lookup_table(self):
        """Create lookup table that only samples inside valid events."""
        lookup = []
        self.event_lookup = []  # (basin_idx, event_start, event_end) for eval mode
        basin_coordinates = len(self.t_s_dict["sites_id"])
        rho = self.rho
        warmup_length = self.warmup_length
        horizon = self.horizon
        nt = self.nt

        # Time axis (unified for all basins when t_range is unified)
        if isinstance(self.times, list):
            times_array = self.times[0].values  # fallback
        else:
            times_array = self.times.values

        for basin_idx in tqdm(
            range(basin_coordinates), file=sys.stdout, disable=False
        ):
            basin_id = self.t_s_dict["sites_id"][basin_idx]
            events = self.event_segments.get(basin_id, [])

            # Build event_lookup for eval mode (all modes)
            for ev_idx, event in enumerate(events):
                seg_start, seg_end = self._event_to_indices(event, times_array)
                if seg_start is None or seg_end is None:
                    continue
                # Event must be longer than warmup to produce any predictions
                if seg_end - seg_start > warmup_length:
                    self.event_lookup.append((basin_idx, seg_start, seg_end))
                    self.event_ids.append(f"{basin_id}_E{ev_idx}")

            if self.is_tra_val_te != "train":
                # For valid/test, we use event_lookup in __getitem__ instead
                continue

            # Train mode: generate windows only inside events
            for event in events:
                seg_start, seg_end = self._event_to_indices(event, times_array)
                if seg_start is None or seg_end is None:
                    continue

                # Window [f-warmup, f+rho+horizon) must lie inside [seg_start, seg_end)
                f_start = seg_start + warmup_length
                f_end = seg_end - rho - horizon

                if f_start >= f_end:
                    print(
                        f"  Warning: Event {basin_id} too short for "
                        f"warmup={warmup_length}, rho={rho}, horizon={horizon}"
                    )
                    continue

                for f in range(f_start, f_end):
                    # Sanity check: no NaN in the window
                    x_win = self.x[
                        basin_idx, f - warmup_length : f + rho + horizon, :
                    ]
                    y_win = self.y[basin_idx, f : f + rho + horizon, :]
                    if np.any(np.isnan(x_win)) or np.any(np.isnan(y_win)):
                        continue
                    lookup.append((basin_idx, f))

        self.lookup_table = dict(enumerate(lookup))
        self.num_samples = len(lookup)

    def __len__(self):
        if self.train_mode:
            return self.num_samples
        return len(self.event_lookup)

    def __getitem__(self, item):
        if self.train_mode:
            return super().__getitem__(item)

        # Eval mode: return one independent event window
        basin_idx, event_start, event_end = self.event_lookup[item]
        warmup = self.warmup_length

        x_norm = self.x[basin_idx, event_start:event_end, :]
        if self.target_as_input:
            x_norm = self.train_dataset.x[basin_idx, event_start:event_end, :]

        if self.c is None or self.c.shape[-1] == 0:
            xc_norm = torch.from_numpy(x_norm).float()
        else:
            c_norm = self.c[basin_idx, :]
            c_norm = (
                np.repeat(c_norm, x_norm.shape[0], axis=0)
                .reshape(c_norm.shape[0], -1)
                .T
            )
            xc_norm = torch.from_numpy(
                np.concatenate((x_norm, c_norm), axis=1)
            ).float()

        if self.target_as_input:
            y_norm = torch.from_numpy(
                self.train_dataset.y[basin_idx, event_start:event_end, :]
            ).float()
            z_train = torch.cat((xc_norm, y_norm), -1)
        elif self.constant_only:
            z_train = torch.from_numpy(self.c[basin_idx, :]).float()
        else:
            z_train = xc_norm

        x_train = self.x_origin[basin_idx, event_start:event_end, :]
        y_train = self.y_origin[basin_idx, event_start + warmup:event_end, :]

        return (
            torch.from_numpy(x_train).float(),
            z_train,
        ), torch.from_numpy(y_train).float()

    @staticmethod
    def _event_to_indices(event, times_array):
        """Convert event start/end times to integer indices in times_array."""
        start_dt = pd.to_datetime(event["start"])
        end_dt = pd.to_datetime(event["end"])
        seg_start = int(np.searchsorted(times_array, np.datetime64(start_dt)))
        seg_end = int(
            np.searchsorted(times_array, np.datetime64(end_dt), side="right")
        )
        return seg_start, seg_end

    @staticmethod
    def _window_in_any_event(f, warmup_length, rho, horizon, events, times_array):
        """Check whether the full window [f-warmup, f+rho+horizon) lies inside any event."""
        w_start = f - warmup_length
        w_end = f + rho + horizon
        for event in events:
            seg_start, seg_end = ChuheDplDataset._event_to_indices(
                event, times_array
            )
            if seg_start is None:
                continue
            if w_start >= seg_start and w_end <= seg_end:
                return True
        return False
