import xarray as xr
import numpy as np
import pandas as pd
import os

from torchhydro import CACHE_DIR, SETTING


class Chuhe:
    """Adapter class for the Chuhe (滁河) dataset to match Camels interface

    数据特点：
    - 小时尺度数据 (prcp: mm/h, PET: mm/h, streamflow: m^3/s)
    - 两个子流域：滁州(CHZ) 和 高亮集(GLJ)
    - 数据由场次洪水拼接而成，无数据时段为 NaN
    """

    def __init__(self, data_path=None) -> None:
        if data_path is None:
            self.data_source_dir = os.path.join(
                '/home/sunrc/work/hydromodel/data',
                "chuhe"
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

        # 滁河可用的属性变量（比Hushan少很多）
         # Define attribute variables
        self.attr_vars = [
            'elev_mean','slope_mean', 'area_gages2', 'forest_frac', 
            'lai_max', 'lai_diff','dom_land_cover_frac', 'dom_land_cover', 
            'root_depth_50', 'soil_depth_statsgo','soil_porosity', 
            'soil_conductivity', 'max_water_content', 'geol_1st_class', 
            'geol_2nd_class', 'geol_porostiy','geol_permeability'
                          ]

        self.attr_units = {
        'elev_mean': 'm',
        'slope_mean': '%', 
        'area_gages2': 'km^2', 
        'forest_frac': '-', 
        'lai_max': '-', 
        'lai_diff': '-',
        'dom_land_cover_frac': '-', 
        'dom_land_cover': '-', 

        'root_depth_50': 'mm', 

        'soil_depth_statgso': 'm',
        'soil_porosity': '-', 
        'soil_conductivity': 'cm/hr', 
        'max_water_content':'m', 

        'geol_1st_class': '-', 
        'geol_2nd_class':'-', 
        'geol_porostiy': '-',
        'geol_permeability': 'm^2', 


        'p_mean':'mm/d',
        }

    def get_basin_list(self):
        return ["CHZ", "GLJ"]

    @property
    def all_basins(self):
        return self.basins

    @property
    def all_t_range(self):
        return self.t_range

    def read_area(self, gage_id_lst) -> np.ndarray:
        return self.read_attr_xrdataset(gage_id_lst, ["area_gages2"])

    def classify_path(self, var):
        if var in ["streamflow", "Q", "discharge", "flow"]:
            return os.path.join(self.data_source_dir, 'streamflow_long.nc')
        return os.path.join(self.data_source_dir, 'pre_et0_long.nc')

    def read_ts_xrdataset(self, gage_id_lst, t_range, var_lst):
        """Read time-series data as xarray Dataset"""
        combined_ds = xr.Dataset()

        for var in var_lst:
            var_path = self.classify_path(var)
            if os.path.exists(var_path):
                ds = xr.open_dataset(var_path)
                da = ds[var] if var in ds else None

                if da is not None:
                    sliced_da = da.sel(
                        basin=gage_id_lst,
                        time=slice(t_range[0], t_range[1])
                    )

                    combined_ds[var] = sliced_da
                    combined_ds[var].attrs = getattr(
                        ds[var], 'attrs', {"units": self.units.get(var, "unknown")}
                    )

        return combined_ds

    def read_attr_xrdataset(self, gage_id_lst, var_lst, **kwargs):
        """Read attributes as xarray Dataset"""
        attr_path = os.path.join(self.data_source_dir, "static_attributes_dataset.nc")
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
                existing_basins = set(ds.basin.values)
                requested_basins = set(gage_id_lst)
                missing_basins = requested_basins - existing_basins
                if missing_basins:
                    print(f"Warning: Requested basins not found in dataset: {missing_basins}")
                ds = ds.sel(basin=[b for b in gage_id_lst if b in existing_basins])

        return ds

    def read_mean_prcp(self, gage_id_lst, unit="mm/h") -> xr.Dataset:
        if gage_id_lst:
            data = self.read_attr_xrdataset(gage_id_lst, ["p_mean"])
        else:
            raise RuntimeError('Please check your input of attric nc file')

        if unit in ["mm/h", "mm/hour"]:
            converted_data = data
        elif unit in ["mm/d", "mm/day"]:
            converted_data = data * 24
        else:
            raise ValueError("unit must be one of ['mm/h', 'mm/hour', 'mm/d', 'mm/day']")
        return converted_data
