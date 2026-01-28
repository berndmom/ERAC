# -*- coding: utf-8 -*-
"""
Created on Wed Oct 18 10:58:01 2023

@author: bernd
"""
### Load packages
import numpy as np
import xarray as xr

import default_settings as DS
from show_data import show_data

### date range
date = ["2022-05-26 01:00:00", "2022-05-26 20:59:59"]
# date = ["2023-07-28 09:00:00", "2023-07-29 16:59:59"]

root_path = "data/220526/"
# root_path = ["data/230728/", "data/230729/"]

result = show_data(DS, date)
result.scatter_limit = DS.scatter_limit
ds_categorize, ds_pluvio, ds_disdr, ds_sim, ds_selection = result.load_period(root_path)

### Make plots
result.create_plot(type="overview")
#result.create_plot(type="specific attenuation")
# time_array = ["2022-05-26 06:05", "2022-05-26 08:50", "2022-05-26 10:30", "2022-05-26 14:00"]
# result.create_plot(type="profiles", time_profiles=time_array)
# result.create_plot(type="dsd_overview", time="2022-05-26 11:32")

### End
