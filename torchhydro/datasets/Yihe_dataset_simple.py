import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import xarray as xr
from tqdm import tqdm

# NumPy 2.x + PyTorch 1.13 compatibility: torch.from_numpy uses strict
# type checking (type(obj) is np.ndarray) which breaks with NumPy >= 2.0.
# Redirect to torch.as_tensor which accepts NumPy 2.x arrays.
if not hasattr(torch, '_from_numpy_original'):
    torch._from_numpy_original = torch.from_numpy
    torch.from_numpy = torch.as_tensor

from torchhydro.datasets.data_sets import DplDataset
from torchhydro.datasets.data_utils import warn_if_nan
from torchhydro.datasets.grd_era5_reader import GrdEra5Reader


class YiheDplDatasetSimple(DplDataset):
    """Simplified DplDataset for Yihe flood events.

    All P+PET (warmup, event body, gaps — and the base-class x_origin
    used for normalization stats) comes from GRD-ERA5_LC via the Yihe
    adapter; pre_et0_long.nc is not used anywhere. GRD-ERA5_LC coverage
    is assumed and enforced (raises if a padded period is not covered).

    Key features:
    1. No global NaN interpolation between events (events are isolated)
    2. Training samples only generated within valid event segments
    3. Short, closely-spaced events are merged into continuous sequences
       (configurable via event_merge_gap, default 168h = 7 days)
    4. Warmup: each (merged) event is prepended with warmup_length
       hours of real P+PET data from GRD-ERA5_LC, ending at the runoff
       start — the start of the valid-streamflow block overlapping the
       event, derived from the streamflow nc data (the event_segments
       start is the precipitation start and is NOT used as the runoff
       start). Q=NaN during warmup so no streamflow periods are
       consumed.
    5. Body: from the runoff start to the merged event end, P+PET from
       GRD-ERA5_LC and Q from the streamflow nc data. Gaps between
       merged sub-events keep GRD-ERA5_LC P+PET with Q=NaN; model state
       propagates continuously through real forcing data.

    Usage notes:
    - Make sure prep_nc.py has been run to generate event_segments.json
    - For valid/test, it is recommended to set batch_size=1 and use a
      time period that covers only a single event, to avoid NaN gaps.
    """

    def __init__(self, data_cfgs: dict, is_tra_val_te: str):
        self.event_segments = self._load_event_segments(data_cfgs)
        self.event_ids = []  # populated in _create_lookup_table
        # 与 event_ids 平行的每事件流域 id（按 eval 顺序），供序列 nc
        # 把每事件填入其所属流域列（多流域事件集; event 模式必需）
        self.event_basin_ids = []
        # Cached padded event data: (basin_idx, ev_idx) -> {
        #     'x_raw', 'x_norm': (warmup + event_len, n_vars)
        #     'y_raw':            (warmup + event_len, 1)
        # }
        self._event_data = {}
        # Normalization stats (dapengscaler_stat.json), loaded in
        # _create_lookup_table after the base class writes/loads them
        self._stat_dict = None
        # GRD-ERA5_LC continuous data reader (sole forcing data source)
        self._grd_reader = GrdEra5Reader()
        # Event merge gap threshold (hours), 0 = no merging
        self._merge_gap_h = data_cfgs.get("event_merge_gap", 168)
        super().__init__(data_cfgs, is_tra_val_te)
        # Eval mode returns variable-length events; must use batch_size=1
        self.eval_batch_size = 1

    @staticmethod
    def _merge_events(events, gap_threshold_hours):
        """Merge adjacent events whose gap is less than gap_threshold_hours.

        Parameters
        ----------
        events : list of dict
            Each dict has 'start' and 'end' keys with datetime strings.
        gap_threshold_hours : int
            Maximum gap in hours to consider two events mergeable.

        Returns
        -------
        list of dict
            Merged events: [{start, end, sub_events: [orig_event, ...]}, ...]
        """
        if not events or gap_threshold_hours <= 0:
            return [
                {"start": ev["start"], "end": ev["end"],
                 "sub_events": [ev]}
                for ev in events
            ]

        sorted_ev = sorted(events, key=lambda e: e["start"])
        merged = []
        current = {
            "start": sorted_ev[0]["start"],
            "end": sorted_ev[0]["end"],
            "sub_events": [sorted_ev[0]],
        }

        for ev in sorted_ev[1:]:
            curr_end = pd.to_datetime(current["end"])
            next_start = pd.to_datetime(ev["start"])
            gap_h = (next_start - curr_end).total_seconds() / 3600.0

            if gap_h < gap_threshold_hours:
                # Merge: extend end and append sub_event
                current["end"] = ev["end"]
                current["sub_events"].append(ev)
            else:
                # Start a new merged event
                merged.append(current)
                current = {
                    "start": ev["start"],
                    "end": ev["end"],
                    "sub_events": [ev],
                }

        merged.append(current)
        return merged

    def _load_event_segments(self, data_cfgs):
        source_path = data_cfgs["source_cfgs"]["source_path"]
        seg_path = os.path.join(source_path, "event_segments.json")
        if not os.path.exists(seg_path):
            raise FileNotFoundError(
                f"Event segments file not found: {seg_path}. "
                f"Please run prep_nc.py first."
            )
        with open(seg_path, "r") as f:
            return json.load(f)

    def _load_stat_dict(self, data_cfgs):
        """Load normalization statistics for computing padded normalized values.

        Called from _create_lookup_table, i.e. after the base class
        _normalize() has written (train) or asserted (valid/test) the
        stat file — so it must exist here.
        """
        test_path = data_cfgs.get("test_path", "")
        stat_path = os.path.join(test_path, "dapengscaler_stat.json")
        if not os.path.exists(stat_path):
            raise FileNotFoundError(
                f"Normalization stats not found: {stat_path}"
            )
        with open(stat_path, "r") as f:
            self._stat_dict = json.load(f)

    def _kill_nan(self, x, y, c):
        """Override to disable global NaN interpolation."""
        warn_if_nan(x, nan_mode="all")
        warn_if_nan(y, nan_mode="all")
        warn_if_nan(c, nan_mode="all")
        return x, y, c

    # ------------------------------------------------------------------
    # Lookup table
    # ------------------------------------------------------------------

    def _create_lookup_table(self):
        """Create lookup table and build merged event data.

        Events are first merged if their gap is less than _merge_gap_h.
        Each merged event is built as a continuous sequence:
          - Warmup: P+PET from GRD-ERA5_LC for [q_start - warmup, q_start),
            where q_start is the runoff start — the start of the
            valid-streamflow block (from the streamflow nc data)
            overlapping the event, NOT the precipitation start of the
            event. Q=NaN.
          - Body: [q_start, merged_end] — ALL P+PET from GRD-ERA5_LC,
            Q from the event nc streamflow data (NaN between sub-events).

        Training windows are generated where Q is valid. The warmup
        context [f-warmup, f) can freely span gaps — this is the key
        advantage: warmup uses real P+PET without consuming streamflow
        periods.
        """
        lookup = []
        self.event_lookup = []  # (basin_idx, merged_ev_idx) for eval
        basin_coordinates = len(self.t_s_dict["sites_id"])
        rho = self.rho
        warmup_length = self.warmup_length
        horizon = self.horizon
        merge_gap_h = self._merge_gap_h

        # Load normalization stats now: the base class _normalize() ran
        # before this method and wrote (train) / loaded (valid/test) the
        # stat file in test_path.
        self._load_stat_dict(self.data_cfgs)

        # Time axis of the loaded numpy arrays: y_origin comes from the
        # streamflow nc sliced by t_range; the GRD-ERA5 forcing shares
        # this axis (see Yihe.read_ts_xrdataset). Event timestamps are
        # mapped onto it here.
        t_range = self.data_cfgs[f"t_range_{self.is_tra_val_te}"]
        ds_t = xr.open_dataset(self.data_source.classify_path("streamflow"))
        times_array = ds_t.sel(time=slice(t_range[0], t_range[1])).time.values
        ds_t.close()

        n_events_total = 0
        n_merged = 0
        n_grd_warmup = 0
        n_skipped_no_q = 0
        initial_event_count = 0

        for basin_idx in tqdm(
            range(basin_coordinates), file=sys.stdout, disable=False
        ):
            basin_id = self.t_s_dict["sites_id"][basin_idx]
            raw_events = self.event_segments.get(basin_id, [])
            initial_event_count += len(raw_events)

            # --- Valid-Q blocks from the streamflow nc data (y_origin) ---
            # The runoff start of an event is the start of the contiguous
            # valid-Q block overlapping the event — derived from the Q
            # data itself. event_segments.json only records the rain-based
            # event span (its "start" is the precipitation start, NOT the
            # runoff start), so it is used only to associate blocks with
            # events, never as the runoff start itself.
            q_valid = ~np.isnan(self.y_origin[basin_idx, :, 0])
            q_diff = np.diff(np.concatenate(
                [[0], q_valid.astype(np.int64), [0]]
            ))
            q_block_starts = np.where(q_diff == 1)[0]
            q_block_ends = np.where(q_diff == -1)[0]  # exclusive

            # --- Merge events ---
            merged_events = self._merge_events(raw_events, merge_gap_h)
            if merge_gap_h > 0 and len(raw_events) != len(merged_events):
                print(
                    f"  [EventMerge] {basin_id}: {len(raw_events)} events "
                    f"→ {len(merged_events)} merged (gap < {merge_gap_h}h)"
                )

            for merged_ev_idx, merged_ev in enumerate(merged_events):
                n_events_total += 1
                if len(merged_ev["sub_events"]) > 1:
                    n_merged += 1

                n_vars = self.x.shape[-1]
                merged_start_dt = pd.to_datetime(merged_ev["start"])
                merged_end_dt = pd.to_datetime(merged_ev["end"])

                # --- Runoff start: start of the first Q block overlapping
                #     the merged event span (Q-data driven) ---
                seg_start = int(np.searchsorted(
                    times_array, np.datetime64(merged_start_dt)
                ))
                seg_end = int(np.searchsorted(
                    times_array, np.datetime64(merged_end_dt), side="right"
                ))
                overlap = np.where(
                    (q_block_starts < seg_end) & (q_block_ends > seg_start)
                )[0]
                if len(overlap) == 0:
                    # No streamflow block overlaps the merged event within
                    # the loaded time range — nothing to build.
                    n_skipped_no_q += 1
                    continue
                q_start_idx = int(q_block_starts[overlap[0]])
                q_start_dt = pd.to_datetime(times_array[q_start_idx])

                # Body ends at the merged event end, clipped to the loaded
                # time range (Q only exists within it). The event "end" is
                # inclusive (its hour belongs to the event), so the GRD
                # read must extend one hour beyond it.
                body_last_dt = min(
                    merged_end_dt, pd.to_datetime(times_array[-1])
                )
                body_end_idx = int(np.searchsorted(
                    times_array, np.datetime64(body_last_dt), side="right"
                ))
                body_end_dt = body_last_dt + pd.Timedelta(hours=1)
                body_len = body_end_idx - q_start_idx

                # --- Padded forcing: warmup + body, ALL from GRD-ERA5_LC ---
                warmup_start_dt = (
                    q_start_dt - pd.Timedelta(hours=warmup_length)
                )
                try:
                    padded_raw = self._grd_reader.get_data(
                        warmup_start_dt, body_end_dt
                    )
                except (KeyError, ValueError, OSError, FileNotFoundError) as e:
                    raise RuntimeError(
                        f"GRD-ERA5_LC does not cover padded period "
                        f"{warmup_start_dt} -> {body_end_dt} for event "
                        f"{basin_id} (runoff start {q_start_dt})"
                    ) from e
                if np.any(np.isnan(padded_raw)):
                    raise RuntimeError(
                        f"GRD-ERA5_LC has NaN in padded period "
                        f"{warmup_start_dt} -> {body_end_dt} for event "
                        f"{basin_id} (runoff start {q_start_dt})"
                    )
                if padded_raw.shape[0] != warmup_length + body_len:
                    raise RuntimeError(
                        f"GRD-ERA5_LC length mismatch for event {basin_id}: "
                        f"got {padded_raw.shape[0]}h, expected "
                        f"{warmup_length + body_len}h"
                    )

                x_warmup_raw = padded_raw[:warmup_length]
                x_warmup_norm = self._normalize_x_raw(x_warmup_raw, n_vars)
                y_warmup = np.full(
                    (warmup_length, 1), np.nan, dtype=np.float32
                )
                if warmup_length > 0:
                    n_grd_warmup += 1

                # 2. Event body: Q from nc data, P+PET from GRD-ERA5_LC
                x_body_raw = padded_raw[warmup_length:]
                x_body_norm = self._normalize_x_raw(x_body_raw, n_vars)
                y_body = self.y_origin[
                    basin_idx, q_start_idx:body_end_idx, :
                ]

                # 3. Concatenate warmup + body
                x_raw = np.concatenate([x_warmup_raw, x_body_raw], axis=0)
                x_norm = np.concatenate([x_warmup_norm, x_body_norm], axis=0)
                y_raw = np.concatenate([y_warmup, y_body], axis=0)

                # Cache
                self._event_data[(basin_idx, merged_ev_idx)] = {
                    'x_raw': x_raw,
                    'x_norm': x_norm,
                    'y_raw': y_raw,
                    'sub_events': merged_ev["sub_events"],
                }

                # --- Build lookup ---
                padded_len = warmup_length + body_len

                # Eval lookup
                if padded_len > warmup_length + 6:
                    self.event_lookup.append(
                        (basin_idx, merged_ev_idx)
                    )
                    label = (
                        f"{basin_id}_M{merged_ev_idx}"
                        if len(merged_ev["sub_events"]) > 1
                        else f"{basin_id}_E{merged_ev_idx}"
                    )
                    self.event_ids.append(label)
                    self.event_basin_ids.append(basin_id)

                if self.is_tra_val_te != "train":
                    continue

                # Training windows: any f whose target window has valid Q
                # (windows spanning NaN-Q gaps are skipped by the check).
                for f in range(warmup_length, padded_len - rho - horizon):
                    y_check = y_raw[f : f + rho + horizon, 0]
                    if np.any(np.isnan(y_check)):
                        continue
                    x_check = x_norm[
                        f - warmup_length : f + rho + horizon, :
                    ]
                    if np.any(np.isnan(x_check)):
                        continue
                    lookup.append(
                        (basin_idx, f, merged_ev_idx)
                    )

        self.lookup_table = dict(enumerate(lookup))
        self.num_samples = len(lookup)

        # Print summary
        merge_info = ""
        if merge_gap_h > 0 and n_merged > 0:
            merge_info = (
                f", {n_merged}/{n_events_total} merged "
                f"(from {initial_event_count} original)"
            )
        skip_info = (
            f", {n_skipped_no_q} skipped (no Q in range)"
            if n_skipped_no_q > 0
            else ""
        )
        print(
            f"  [SmartWarmup] {n_events_total} events "
            f"({n_grd_warmup} with {warmup_length}h GRD-ERA5_LC warmup "
            f"ending at runoff start)"
            f"{merge_info}{skip_info}"
        )

    def _normalize_x_raw(self, x_raw, n_vars):
        """Normalize raw x data (n_hours, 2) using self._stat_dict.

        Matches DapengScaler's convention for prcp/PET (both in
        gamma_norm_cols): z = (log10(sqrt(|x|) + 0.1) - mean) / std,
        where mean/std are cal_stat_gamma stats of the transformed
        values — identical to _trans_norm in data_utils.
        Column 0 = prcp, Column 1 = PET.
        Extra columns beyond 2 are filled with PET.
        """
        n_hours = x_raw.shape[0]
        x_norm = np.zeros((n_hours, n_vars), dtype=np.float32)
        col_names = ["prcp", "PET"]

        for vi in range(n_vars):
            var_name = col_names[vi] if vi < len(col_names) else "PET"
            s = self._stat_dict[var_name]
            raw_col = x_raw[:, vi] if vi < x_raw.shape[1] else x_raw[:, 1]
            x_norm[:, vi] = (np.log10(np.sqrt(np.abs(raw_col)) + 0.1) - s[2]) / s[3]

        return x_norm

    # ------------------------------------------------------------------
    # Data access — simple slicing from cached padded event data
    # ------------------------------------------------------------------

    def __len__(self):
        if self.train_mode:
            return self.num_samples
        return len(self.event_lookup)

    def __getitem__(self, item):
        if self.train_mode:
            return self._get_train_item(item)
        return self._get_eval_item(item)

    def _get_train_item(self, item):
        """Slice a training window from the pre-built padded event data."""
        basin_idx, f, ev_idx = self.lookup_table[item]
        warmup = self.warmup_length
        rho = self.rho
        horizon = self.horizon

        data = self._event_data[(basin_idx, ev_idx)]
        window_start = f - warmup
        window_end = f + rho + horizon

        x_norm = data['x_norm'][window_start:window_end, :]
        x_raw = data['x_raw'][window_start:window_end, :]
        y_raw = data['y_raw'][f:window_end, :]

        # Build z_train: normalized x + static attributes
        if self.c is None or self.c.shape[-1] == 0:
            z_train = torch.from_numpy(x_norm).float()
        else:
            c_data = self.c[basin_idx, :]
            c_data = np.repeat(c_data, x_norm.shape[0], axis=0).reshape(
                c_data.shape[0], -1
            ).T
            xc_norm = np.concatenate((x_norm, c_data), axis=1)
            z_train = torch.from_numpy(xc_norm).float()

        return (
            torch.from_numpy(x_raw).float(),
            z_train,
        ), torch.from_numpy(y_raw).float()

    def _get_eval_item(self, item):
        """Return the full padded event for evaluation.

        Model warmup consumes the GRD-ERA5_LC prefix ending at the
        runoff start; prediction covers the real event from there.
        """
        basin_idx, ev_idx = self.event_lookup[item]
        warmup = self.warmup_length

        data = self._event_data[(basin_idx, ev_idx)]

        x_norm = data['x_norm']
        x_raw = data['x_raw']
        # y starts after the warmup period (real event data only)
        y_raw = data['y_raw'][warmup:, :]

        # Build z_train
        if self.c is None or self.c.shape[-1] == 0:
            z_train = torch.from_numpy(x_norm).float()
        else:
            c_data = self.c[basin_idx, :]
            c_data = np.repeat(c_data, x_norm.shape[0], axis=0).reshape(
                c_data.shape[0], -1
            ).T
            xc_norm = np.concatenate((x_norm, c_data), axis=1)
            z_train = torch.from_numpy(xc_norm).float()

        return (
            torch.from_numpy(x_raw).float(),
            z_train,
        ), torch.from_numpy(y_raw).float()
