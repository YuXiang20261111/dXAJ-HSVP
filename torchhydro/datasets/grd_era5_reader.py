"""
GRD-ERA5_LC continuous forcing data reader.

Reads yearly nc files from data/GRD-ERA5/output_new/ and provides continuous
P+PET data for arbitrary time ranges within 2008-2023.

Data format: luanchuan_YYYY_hourly_prefilled.nc
  - Dims: (time,) — no basin dimension
  - Vars: prcp (mm/h), PET (mm/h)
  - Time: CST (UTC+8), hourly
"""

import os
import numpy as np
import pandas as pd
import xarray as xr


class GrdEra5Reader:
    """Reads GRD-ERA5_LC yearly nc files for continuous P+PET data.

    Usage::

        grd = GrdEra5Reader()
        if grd.covers(pd.Timestamp("2010-06-01"), pd.Timestamp("2010-07-01")):
            data = grd.get_data(pd.Timestamp("2010-06-01"),
                                pd.Timestamp("2010-07-01"))
            # data.shape == (720, 2)  → [prcp, PET]
    """

    def __init__(self, data_dir=None):
        if data_dir is None:
            # 项目内相对路径, 与 Yihe.py 的 data/yihe 定位方式一致
            data_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "data", "GRD-ERA5", "output_new",
            )
        self._data_dir = data_dir
        self._cache: dict = {}  # year -> xr.Dataset
        self._files: dict = {}  # year -> filename (set by _discover_years)

        # Discover available years
        self._available_years = self._discover_years()
        if not self._available_years:
            print("[GrdEra5Reader] WARNING: No GRD-ERA5_LC nc files found "
                  f"in {data_dir}")
        else:
            yr_min, yr_max = min(self._available_years), max(self._available_years)
            print(f"[GrdEra5Reader] Found {len(self._available_years)} years "
                  f"({yr_min}-{yr_max}) in {data_dir}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def covers(self, t_start, t_end):
        """Check whether the GRD-ERA5_LC data fully covers [t_start, t_end).

        Returns True if all timestamps in the range have valid prcp and PET
        data (after forward-filling minor prcp gaps).
        """
        t_start = pd.Timestamp(t_start)
        t_end = pd.Timestamp(t_end)

        # t_end 是开区间, 最后实际触及的是 t_end - 1h 所在年份
        last_touch = t_end - pd.Timedelta(hours=1)
        years_needed = range(t_start.year, last_touch.year + 1)
        for yr in years_needed:
            if yr not in self._available_years:
                return False

        try:
            data = self.get_data(t_start, t_end)
        except (KeyError, ValueError, OSError):
            return False

        # After ffill in get_data, check for remaining NaN
        if np.any(np.isnan(data)):
            return False
        return True

    def get_data(self, t_start, t_end):
        """Extract P+PET data for [t_start, t_end).

        Positional (isel) slicing per yearly file: each year's time axis
        is exactly Jan-1 00:00 .. Dec-31 23:00 (8784h leap / 8760h
        otherwise), so hour offsets within a year are exact — no
        inclusive-slice boundary effects.

        Returns:
            np.ndarray of shape (n_hours, 2), float32, columns [prcp, PET].
            prcp NaN gaps are forward-filled.
        """
        t_start = pd.Timestamp(t_start)
        t_end = pd.Timestamp(t_end)

        n_hours = int((t_end - t_start) / pd.Timedelta(hours=1))
        if n_hours <= 0:
            raise ValueError(f"Invalid time range: {t_start} -> {t_end}")

        # t_end 是开区间, 最后实际触及的是 t_end - 1h 所在年份
        # (t_end 恰为 1 月 1 日 00:00 时不应要求下一年的文件)
        last_touch = t_end - pd.Timedelta(hours=1)
        missing = [
            yr for yr in range(t_start.year, last_touch.year + 1)
            if yr not in self._available_years
        ]
        if missing:
            raise KeyError(
                f"No GRD-ERA5_LC data for years {missing} "
                f"(range {t_start} -> {t_end})"
            )

        pieces = []
        cursor = t_start
        remaining = n_hours
        while remaining > 0:
            ds = self._load_year(cursor.year)
            year_start = pd.Timestamp(f"{cursor.year}-01-01")
            i0 = int((cursor - year_start) / pd.Timedelta(hours=1))
            if i0 < 0 or i0 >= ds.time.size:
                raise ValueError(
                    f"GRD-ERA5_LC file for {cursor.year} does not "
                    f"cover timestamp {cursor}"
                )
            n_piece = min(remaining, ds.time.size - i0)
            sl = ds.isel(time=slice(i0, i0 + n_piece))
            piece = np.stack(
                [
                    sl["prcp"].values.astype(np.float32),
                    sl["PET"].values.astype(np.float32),
                ],
                axis=-1,
            )  # (n_piece, 2)
            pieces.append(piece)
            remaining -= n_piece
            cursor += pd.Timedelta(hours=n_piece)

        result = np.concatenate(pieces, axis=0)
        if result.shape[0] != n_hours:
            raise ValueError(
                f"Expected {n_hours} hours, got {result.shape[0]}. "
                f"Range: {t_start} -> {t_end}"
            )

        # Forward-fill minor prcp NaN gaps
        return self._ffill_prcp(result)

    @property
    def t_min(self):
        """Earliest available timestamp."""
        if not self._available_years:
            return None
        yr = min(self._available_years)
        return pd.Timestamp(f"{yr}-01-01")

    @property
    def t_max(self):
        """Latest available timestamp (end of last year)."""
        if not self._available_years:
            return None
        yr = max(self._available_years)
        return pd.Timestamp(f"{yr+1}-01-01")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _discover_years(self):
        """Scan data_dir for luanchuan_YYYY_hourly[_prefilled].nc files.

        `_hourly_prefilled.nc` (output_new) takes precedence over the
        older `_hourly.nc` naming.
        """
        files = {}
        if not os.path.isdir(self._data_dir):
            return []
        for fname in os.listdir(self._data_dir):
            if not fname.startswith("luanchuan_"):
                continue
            base = fname[len("luanchuan_"):]
            for suffix in ("_hourly_prefilled.nc", "_hourly.nc"):
                if not base.endswith(suffix):
                    continue
                try:
                    yr = int(base[: -len(suffix)])
                except ValueError:
                    continue
                if yr not in files or suffix == "_hourly_prefilled.nc":
                    files[yr] = fname
                break
        self._files = files
        return sorted(files)

    def _load_year(self, year):
        """Load a single year's nc file, with caching."""
        if year not in self._cache:
            fname = self._files.get(year)
            if fname is None:
                raise FileNotFoundError(
                    f"GRD-ERA5_LC file not found for year {year} "
                    f"in {self._data_dir}"
                )
            path = os.path.join(self._data_dir, fname)
            if not os.path.exists(path):
                raise FileNotFoundError(f"GRD-ERA5_LC file not found: {path}")
            ds = xr.open_dataset(path)
            # Ensure time is sorted
            ds = ds.sortby("time")
            self._cache[year] = ds
        return self._cache[year]

    @staticmethod
    def _ffill_prcp(data):
        """Forward-fill NaN values in the prcp column (column 0)."""
        # data shape: (n_hours, 2), column 0 = prcp
        prcp = data[:, 0]
        mask = np.isnan(prcp)
        if not np.any(mask):
            return data
        # ffill using pandas for simplicity
        s = pd.Series(prcp)
        s = s.ffill()
        # Any remaining NaN at the start → fill with 0
        s = s.fillna(0.0)
        data = data.copy()
        data[:, 0] = s.values.astype(np.float32)
        return data
