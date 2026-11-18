import xarray as xr
import numpy as np
import pandas as pd
import os

from torchhydro import CACHE_DIR, SETTING


class Hushan:
    """Adapter class for the Hushan dataset to match Camels interface"""

    def __init__(self, data_path=None) -> None:
        # Initialize with default paths if none provided
        if data_path is None:
            self.data_source_dir = os.path.join(
                '/home/sunrc/work/hydromodel/data',
                "hushan"
            )
        else:
            self.data_source_dir = data_path
        
        # Define dataset properties
        self.basins = self.get_basin_list()
        
        # Set custom time range (2017-2023 for Hushan dataset)
        # self.t_range = ["2017-01-01", "2023-01-01"]
        
        # Define variables and their units
        self.vars = ["water_temp", "gate_opening", "reservoir_inflow", "reservoir_level"]
        self.units = {
            "water_temp": "°C",
            "gate_opening": "m",
            "reservoir_inflow": "cms",
            "reservoir_level": "m",

            'prcp': 'mm/day',
            'PET': 'mm/day',
            'streamflow': 'm^3/s',
            "Q": 'm^3/s', 
            "discharge": 'm^3/s', 
            "flow": 'm^3/s',
        }
        
        # Define attribute variables
        self.attr_vars = [
            'elev_mean','slope_mean', 'area_gages2', 'frac_forest', 
            'lai_max', 'lai_diff','dom_land_cover_frac', 'dom_land_cover', 
            'root_depth_50', 'soil_depth_statsgo','soil_porosity', 
            'soil_conductivity', 'max_water_content', 'geol_1st_class', 
            'geol_2nd_class', 'geol_porostiy','geol_permeability'
                          ]
        
        self.attr_units = {
        'elev_mean': 'm',
        'slope_mean': '%', 
        'area_gages2': 'km^2', 
        'frac_forest': '-', 
        'lai_max': '-', 
        'lai_diff': '-',
        'dom_land_cover_frac': '-', 
        'dom_land_cover': '-', 

        'root_depth_50': 'mm', 

        'soil_depth_statsgo': 'm',
        'soil_porosity': '-', 
        'soil_conductivity': 'cm/d', 
        'max_water_content':'m', 


        'geol_1st_class': '-', 
        'geol_2nd_class':'-', 
        'geol_porostiy': '-',
        'geol_permeability': 'm^2', 


        'p_mean':'mm/d',
        }

    def get_basin_list(self):
        """Return list of basins (for Hushan, only one basin exists)"""
        return ["HU1"]

    @property
    def all_basins(self):
        return self.basins

    @property
    def all_t_range(self):
        return self.t_range

    def read_area(self, gage_id_lst) -> np.ndarray:
        return self.read_attr_xrdataset(gage_id_lst, ["area_gages2"])


    def classify_path(self,var_list):
        for i in ["streamflow", "Q", "discharge", "flow"]:
            if i in var_list:
                return os.path.join(self.data_source_dir , 'streamflow_long.nc')
        print('make sure you are using the correct variable name for streamflow, which should be one of "streamflow", "Q", "discharge", "flow"')
        
        return os.path.join(self.data_source_dir , 'pre_et0_long.nc')

    def read_ts_xrdataset(self, gage_id_lst, t_range, var_lst):
        """Read time-series data as xarray Dataset"""
        # Initialize empty dataset
        combined_ds = xr.Dataset()
        
        for var in var_lst:
            var_path = self.classify_path(var_lst)
            if os.path.exists(var_path):
                ds = xr.open_dataset(var_path)
                
                # Select the specific variable from the dataset
                da = ds[var] if var in ds else None
                
                if da is not None:
                    # Apply filtering
                    sliced_da = da.sel(
                        basin=gage_id_lst,
                        time=slice(t_range[0], t_range[1])
                    ).dropna("time", how="all")
                    
                    # Add to combined dataset
                    combined_ds[var] = sliced_da
                    # Preserve or update attributes
                    combined_ds[var].attrs = getattr(ds[var], 'attrs', {"units": self.units.get(var, "unknown")})
        
        return combined_ds

    def read_attr_xrdataset(self, gage_id_lst, var_lst, **kwargs):
        """Read attributes as xarray Dataset"""
        attr_path = os.path.join(self.data_source_dir, "multi_basin_static_attributes.nc")
        ds = xr.open_dataset(attr_path)
        
        # If attributes are stacked in a single variable with 'attribute' dimension
        # (This part is only needed if your static_attributes_dataset.nc has a special structure)
        if 'attribute' in ds.dims:
            # If the attributes are stored in a single DataArray with 'attribute' dim
            if len(ds.data_vars) == 1:
                var_name = list(ds.data_vars.keys())[0]
                da = ds[var_name]
                # Convert to Dataset with each attribute as a separate variable
                ds = da.to_dataset(dim="attribute")
        
        # Select requested variables
        if var_lst:
            available_vars = [var for var in var_lst if var in ds]
            if not available_vars:
                raise ValueError(f"None of the requested variables {var_lst} found in dataset")
            ds = ds[available_vars]
        
        # Apply basin filtering
        if gage_id_lst:
            # Convert to list if single string is provided
            if isinstance(gage_id_lst, str):
                gage_id_lst = [gage_id_lst]
            
            # Check if all requested basins exist
            if 'basin' in ds.dims:
                existing_basins = set(ds.basin.values)
                requested_basins = set(gage_id_lst)
                missing_basins = requested_basins - existing_basins
                
                if missing_basins:
                    print(f"Warning: Requested basins not found in dataset: {missing_basins}")
                
                ds = ds.sel(basin=[b for b in gage_id_lst if b in existing_basins])
        
        return ds
    
    def read_mean_prcp(self, gage_id_lst, unit="mm/d") -> xr.Dataset:
        if gage_id_lst:
            data = self.read_attr_xrdataset(gage_id_lst, ["p_mean"])
        else:
            raise RuntimeError('Please check your input of attric nc file, make sure it contains the variable "p_mean" for mean precipitation')

        if unit in ["mm/d", "mm/day"]:
            converted_data = data
        elif unit in ["mm/h", "mm/hour"]:
            converted_data = data / 24
        elif unit in ["mm/3h", "mm/3hour"]:
            converted_data = data / 8
        elif unit in ["mm/8d", "mm/8day"]:
            converted_data = data * 8
        else:
            raise ValueError(
                "unit must be one of ['mm/d', 'mm/day', 'mm/h', 'mm/hour', 'mm/3h', 'mm/3hour', 'mm/8d', 'mm/8day']"
            )
        return converted_data

