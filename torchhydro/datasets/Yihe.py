import xarray as xr
import numpy as np
import pandas as pd
import os

from torchhydro.datasets.grd_era5_reader import GrdEra5Reader


class Yihe:
    """Adapter class for the Yihe (伊河) dataset to match Camels interface

    数据特点：
    - 小时尺度数据 (prcp: mm/h, PET: mm/h, streamflow: m^3/s)
    - 三个子流域：东湾(DW)、栾川(LC)、潭头(TT)
    - 数据由场次洪水拼接而成，无数据时段为 NaN
    - 降水/蒸发 (prcp/PET) 来自 GRD-ERA5_LC（连续覆盖 2008-2023，
      仅 LC 流域），不再使用 pre_et0_long.nc；
      径流来自 streamflow_long.nc，两者时间轴一致
    """

    # GRD-ERA5 提供的变量（其余变量走 nc 文件）
    _GRD_VARS = ("prcp", "PET")
    # GRD-ERA5_LC 目前仅覆盖栾川流域
    _GRD_BASINS = {"LC"}

    def __init__(self, data_path=None) -> None:
        if data_path is None:
            self.data_source_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "data", "yihe"
            )
        else:
            self.data_source_dir = data_path

        self.basins = self.get_basin_list()

        self.vars = ["prcp", "PET", "streamflow"]
        self.units = {
            'prcp': 'mm/h',
            'PET': 'mm/h',
            'streamflow': 'm^3/s',
            "Q": 'm^3/s',
            "discharge": 'm^3/s',
            "flow": 'm^3/s',
        }

        # 伊河可用的属性变量
        self.attr_vars = [
            'elev_mean', 'slope_mean', 'area_gages2', 'forest_frac',
            'lai_max', 'lai_diff', 'dom_land_cover_frac', 'dom_land_cover',
            'soil_depth_statsgo', 'soil_porosity', 'soil_conductivity',
            'max_water_content', 'geol_porosity', 'geol_permeability',
        ]

        self.attr_units = {
            'elev_mean': 'm', 'slope_mean': '%', 'area_gages2': 'km^2',
            'forest_frac': '-', 'lai_max': '-', 'lai_diff': '-',
            'dom_land_cover_frac': '-', 'dom_land_cover': '-',
            'soil_depth_statsgo': 'm', 'soil_porosity': '-',
            'soil_conductivity': 'cm/hr', 'max_water_content': 'm',
            'geol_porosity': '-', 'geol_permeability': 'm^2',
        }

        self.grd_reader = GrdEra5Reader()

    def get_basin_list(self):
        """从 streamflow_long.nc 动态读取流域列表（P+PET 已改由 GRD-ERA5 提供）"""
        nc_path = os.path.join(self.data_source_dir, 'streamflow_long.nc')
        if os.path.exists(nc_path):
            ds = xr.open_dataset(nc_path)
            basins = list(ds.basin.values)
            ds.close()
            return basins
        return ["DW", "LC", "TT"]  # fallback

    @property
    def all_basins(self):
        return self.basins

    @property
    def t_range(self):
        """streamflow_long.nc 的完整时间范围"""
        nc_path = os.path.join(self.data_source_dir, 'streamflow_long.nc')
        ds = xr.open_dataset(nc_path)
        times = pd.to_datetime(ds.time.values)
        ds.close()
        return [times[0].strftime("%Y-%m-%d"), times[-1].strftime("%Y-%m-%d")]

    @property
    def all_t_range(self):
        return self.t_range

    def read_area(self, gage_id_lst) -> np.ndarray:
        return self.read_attr_xrdataset(gage_id_lst, ["area_gages2"])

    def classify_path(self, var):
        if var in ["streamflow", "Q", "discharge", "flow"]:
            return os.path.join(self.data_source_dir, 'streamflow_long.nc')
        raise ValueError(
            f"'{var}' 没有对应的 nc 文件路径：prcp/PET 已改由 GRD-ERA5 提供，"
            f"请通过 read_ts_xrdataset 读取"
        )

    def read_ts_xrdataset(self, gage_id_lst, t_range, var_lst):
        """Read time-series data as xarray Dataset

        - streamflow: streamflow_long.nc
        - prcp/PET:   GRD-ERA5_LC（仅 LC 流域），时间轴与
          streamflow_long.nc 在 t_range 内的切片保持一致
        """
        combined_ds = xr.Dataset()
        if isinstance(gage_id_lst, str):
            gage_id_lst = [gage_id_lst]
        grd_vars = [v for v in var_lst if v in self._GRD_VARS]
        nc_vars = [v for v in var_lst if v not in self._GRD_VARS]

        if nc_vars:
            var_path = self.classify_path("streamflow")
            if os.path.exists(var_path):
                ds = xr.open_dataset(var_path)
                for var in nc_vars:
                    da = ds[var] if var in ds else None
                    if da is None:
                        continue
                    sliced_da = da.sel(
                        basin=gage_id_lst,
                        time=slice(t_range[0], t_range[1])
                    )
                    combined_ds[var] = sliced_da
                    combined_ds[var].attrs = getattr(
                        ds[var], 'attrs', {"units": self.units.get(var, "unknown")}
                    )
                ds.close()

        if grd_vars:
            grd_ds = self._read_grd_xrdataset(gage_id_lst, t_range, grd_vars)
            for var in grd_vars:
                combined_ds[var] = grd_ds[var]
            if "basin" not in combined_ds.coords:
                combined_ds = combined_ds.assign_coords(
                    basin=grd_ds.basin, time=grd_ds.time
                )

        return combined_ds

    def _read_time_axis(self, t_range):
        """streamflow_long.nc 在 t_range 内的小时时间轴（与径流数据一致）"""
        nc_path = os.path.join(self.data_source_dir, 'streamflow_long.nc')
        ds = xr.open_dataset(nc_path)
        times = ds.sel(time=slice(t_range[0], t_range[1])).time.values
        ds.close()
        return times

    def _read_grd_xrdataset(self, gage_id_lst, t_range, var_lst):
        """从 GRD-ERA5_LC 读取 prcp/PET，构建 basin×time 的 xr.Dataset"""
        unsupported = set(gage_id_lst) - self._GRD_BASINS
        if unsupported:
            raise ValueError(
                f"GRD-ERA5 降水蒸发数据仅覆盖 LC（luanchuan）流域，"
                f"不支持: {sorted(unsupported)}"
            )
        times = self._read_time_axis(t_range)
        if len(times) == 0:
            raise RuntimeError(
                f"t_range {t_range} 与 streamflow_long.nc 时间轴无重叠"
            )
        data = self.grd_reader.get_data(
            pd.Timestamp(times[0]),
            pd.Timestamp(times[-1]) + pd.Timedelta(hours=1),
        )
        if data.shape[0] != len(times):
            raise RuntimeError(
                f"GRD-ERA5 长度与 streamflow_long.nc 时间轴不一致: "
                f"{data.shape[0]} vs {len(times)}"
            )
        ds = xr.Dataset(coords={"basin": gage_id_lst, "time": times})
        for i, var in enumerate(self._GRD_VARS):
            if var in var_lst:
                ds[var] = (
                    ("basin", "time"),
                    np.repeat(data[:, i][None, :], len(gage_id_lst), axis=0),
                    {"units": "mm/h"},
                )
        return ds

    # basin name mapping: Yihe codes → names in multi_basin_static_attributes.nc
    _ATTR_BASIN_MAP = {"DW": "yihe_dongwan", "LC": "yihe_luanchuan", "TT": "yihe_tantou"}

    def read_attr_xrdataset(self, gage_id_lst, var_lst, **kwargs):
        """Read attributes from multi_basin_static_attributes.nc"""
        attr_path = os.path.join(self.data_source_dir, "multi_basin_static_attributes.nc")
        ds = xr.open_dataset(attr_path)

        if 'attribute' in ds.dims:
            if len(ds.data_vars) == 1:
                var_name = list(ds.data_vars.keys())[0]
                da = ds[var_name]
                ds = da.to_dataset(dim="attribute")

        if var_lst:
            available_vars = [var for var in var_lst if var in ds]
            if not available_vars:
                raise ValueError(f"None of the requested variables {var_lst} found in dataset")
            ds = ds[available_vars]

        if gage_id_lst:
            if isinstance(gage_id_lst, str):
                gage_id_lst = [gage_id_lst]

            if 'basin' in ds.dims:
                # map DW/LC/TT to names in the nc file
                nc_names = [self._ATTR_BASIN_MAP.get(b, b) for b in gage_id_lst]
                existing = set(ds.basin.values)
                valid = [n for n in nc_names if n in existing]
                missing = [b for b, n in zip(gage_id_lst, nc_names) if n not in existing]
                if missing:
                    print(f"Warning: basins not in attributes: {missing}")
                ds = ds.sel(basin=valid)
                # rename back to Yihe codes
                reverse_map = {v: k for k, v in self._ATTR_BASIN_MAP.items()}
                ds = ds.assign_coords(basin=[reverse_map.get(b, b) for b in ds.basin.values])

        return ds

    def read_mean_prcp(self, gage_id_lst, unit="mm/d") -> xr.Dataset:
        """multi_basin_static_attributes.nc 里 p_mean 的单位是 mm/day，
        按请求单位换算后返回（与 Hushan.py 的约定一致）。

        注: 原实现照搬自 Chuhe.py（其 p_mean 存的是 mm/h），把 mm/day 的存储值
        当成 mm/h 直接返回，导致 DapengScaler 拿到的除数偏大 24 倍。
        """
        if gage_id_lst:
            data = self.read_attr_xrdataset(gage_id_lst, ["p_mean"])
        else:
            raise RuntimeError('Please check your input of attric nc file')

        if unit in ["mm/d", "mm/day"]:
            converted_data = data
        elif unit in ["mm/h", "mm/hour"]:
            converted_data = data / 24
        else:
            raise ValueError("unit must be one of ['mm/h', 'mm/hour', 'mm/d', 'mm/day']")
        return converted_data
