# -*- coding: utf-8 -*-
"""
Created on Wed Oct 18 10:58:01 2023

@author: bernd
"""
### Load packages
import numpy as np
import pandas as pd
import xarray as xr
from glob import glob

import utils
from load_SMEARII import SMEARII
from evaporation import evaporation
from PyTMatrix import radar_variables

class load_data(object):
    def __init__(self, path_files, date, DS):
        self.DS = DS
        self.path = path_files
        self.date = date

    def __call__(self):
        print(self.date)
        ds_categorize        = self.load_categorize()
        self.data_SMEAR      = self.load_SMEARII()
        ds_pluvio            = self.load_pluvio()
        ds_disdr             = self.load_disdrometer()
        ds_sim, ds_selection = self.load_sim_selection()
        return ds_categorize, ds_pluvio, ds_disdr, ds_sim, ds_selection
    
    def load_sim_selection(self):
        ### Load DSD selection
        ds_selection = xr.open_dataset([i for i in self.path if "select" in i][0])

        ### Load DSD simulations
        path_files = sorted(glob("data/sim_dsd/*"))
        for indx_file, file in enumerate(path_files):
            if file == path_files[0]:
                ds_sims = xr.open_dataset(file)
            else:
                ds_temp = xr.open_dataset(file)
                ds_temp = ds_temp.assign_coords(intrinsic=ds_temp.intrinsic.data + (10 ** 5 * indx_file))  # Change values from 3 to 6
                ds_sims = xr.concat([ds_sims, ds_temp], dim="intrinsic")
        return ds_sims, ds_selection

    def load_categorize(self):
        ### Load categorize
        load_vars = ["Z", "v", "beta", "altitude", "radar_gas_atten", "radar_liquid_atten", "radar_rain_atten", "radar_melting_atten"]
        ds_categorize = xr.open_dataset([i for i in self.path if "categorize" in i][0])[load_vars]
        ds_categorize["range"] = (["height"], ds_categorize.height.data - ds_categorize.altitude.data)

        # Uncorrect attenuation corrections
        gas_attn    = np.where(ds_categorize.radar_gas_atten.data >= 0, ds_categorize.radar_gas_atten.data, 0)
        liquid_attn = np.where(ds_categorize.radar_liquid_atten.data >= 0, ds_categorize.radar_liquid_atten.data, 0)
        rain_attn   = np.where(ds_categorize.radar_rain_atten.data >= 0, ds_categorize.radar_rain_atten.data, 0)
        melting_attn= np.where(ds_categorize.radar_melting_atten.data >= 0, ds_categorize.radar_melting_atten.data, 0)
        ds_categorize["Z_uncorrected"] = (["time", "height"], ds_categorize.Z.data - gas_attn - liquid_attn - rain_attn - melting_attn)

        ### Load classification
        ds_class = xr.open_dataset([i for i in self.path if "classification" in i][0])[["target_classification"]]
        ds_categorize = xr.merge([ds_categorize, ds_class])
        ds_categorize = ds_categorize.sel(time=slice(self.date[0], self.date[1]))

        ## Apply near-field correction
        nf_correction = np.repeat(utils.near_field(self.DS, ds_categorize.range.data)[np.newaxis,:], ds_categorize.time.size, axis=0)
        Z_indxnan = ~np.isnan(ds_categorize.Z_uncorrected.data[:,:3])
        nf_correction= np.where(Z_indxnan == False, 0, nf_correction)
        Z_near_field = ds_categorize.Z_uncorrected.data.copy()
        Z_near_field[:,:3] = Z_near_field[:,:3] + np.absolute(nf_correction)
        ds_categorize["Z_near_field"] = (["time", "height"], Z_near_field)

        ## Apply Parallax correction
        parallax_dual, parallax_single = utils.parallax(self.DS, ds_categorize.range.data)
        Z_wo_parallax = ds_categorize.Z_uncorrected.data.copy()
        parallax_dual = np.repeat(parallax_dual[np.newaxis,:], ds_categorize.time.size, axis=0)
        ds_categorize["Z_wo_parallax"] = (["time", "height"], Z_wo_parallax + parallax_dual)
        return ds_categorize
    
    def load_pluvio(self):
        ds_pluvio = xr.open_dataset([i for i in self.path if "pluvio400" in i][0])[["bucket_accu_RT", "bucket_accu_NRT"]]
        ds_pluvio["bucket_accu_NRT"] = ds_pluvio.bucket_accu_NRT * 60
        return ds_pluvio

    def load_disdrometer(self):         ### Left at evaporation
        load_vars = ["synop_WaWa", "n_particles", "number_concentration", "fall_velocity", "data_raw", "diameter_spread"]
        ds_disdr = xr.open_dataset([i for i in self.path if "parsivel" in i][0])[load_vars].sel(time=slice(self.date[0], self.date[1]))
        ds_disdr_dsd = ds_disdr[["n_particles", "number_concentration"]].copy()
        ds_disdr_dsd = ds_disdr_dsd.assign_coords({"velocity": ds_disdr.velocity.data})
        ds_disdr_dsd["data_raw"] = (["time", "velocity", "diameter"], ds_disdr.data_raw.data) # Dimensions are switched
        ### Filter disdrometer
        # Diameter truncation
        truncation_limit = np.where(ds_disdr_dsd.diameter < (self.DS.disdr["truncation"] * 10 ** -3))[0]
        ds_disdr_dsd["number_concentration"][:, truncation_limit] = np.nan
        ds_disdr_dsd["data_raw"][:, :, truncation_limit] = 0
        ds_disdr_dsd["n_particles"][:] = ds_disdr_dsd.data_raw.sum(dim=["diameter", "velocity"])
        # Synop and number of particles
        ds_disdr_dsd = ds_disdr_dsd.where((ds_disdr["synop_WaWa"] >= self.DS.disdr["synop"][0]) & (ds_disdr["synop_WaWa"] <= self.DS.disdr["synop"][1]), 0)
        ds_disdr_dsd = ds_disdr_dsd.where((ds_disdr_dsd["n_particles"] >= self.DS.disdr["num_par"]), 0)
        # Velocity-diameter diagram and gaps
        ds_disdr_dsd = utils.filter_vd_diagram(self.DS, ds_disdr_dsd, ds_disdr)
        ds_disdr_dsd = utils.filter_gaps(self.DS, ds_disdr_dsd)
        ds_disdr_dsd = ds_disdr_dsd.where((ds_disdr_dsd["n_particles_filtered"] >= self.DS.disdr["num_par"]), 0)
        ds_disdr_dsd_evap = ds_disdr_dsd.copy()

        ## Account for the evaporation of the droplet
        psd_D  = ds_disdr.diameter.data*1000                         # mm
        psd_dD = ds_disdr.diameter_spread*1000                       # mm
        calc_evap = evaporation(self.data_SMEAR, ds_disdr_dsd_evap, self.DS, psd_D, psd_dD)
        ds_disdr_dsd_evap = calc_evap()

        ### Get radar variables /w rain evaporation
        ds_dsd_param = ds_disdr_dsd_evap[["D0", "mu", "Nw"]].copy().dropna(dim="time", how="any")
        radar_scatter = radar_variables(self.DS.pytmatrix_ltable, self.DS.scatter_limit)
        radar_scatter.wavelength = "W"
        ds_radar_variables_evap = radar_scatter.prep_scatter(ds_dsd_param, "time")
        ds_disdr_dsd_evap = xr.merge([ds_disdr_dsd_evap, ds_radar_variables_evap], fill_value=0, compat="override")

        ### Save for select simulations
        ds_disdr_dsd_evap.to_netcdf("data/disdr_evap_dsd.nc")
        return ds_disdr_dsd_evap
    
    def load_SMEARII(self): # RH, T, psd_D, psd_dD, stn_lvl
        SMEAR_var = self.DS.weather_station["rel_hum_SMEAR"] + self.DS.weather_station["temp_SMEAR"]
        load_SMEARII = SMEARII(SMEAR_var, self.date)
        data_SMEARII = load_SMEARII()
        data_SMEARII = data_SMEARII.set_index(data_SMEARII.index - pd.DateOffset(hours=2)).to_xarray().sel(time=slice(self.date[0], self.date[1]))
        for key in self.DS.weather_station["var_names"]:
            data_SMEARII = data_SMEARII.rename({key: self.DS.weather_station["var_names"][key]})

        ### field observations
        data_field = pd.read_csv([i for i in self.path if "pta" in i][0], sep="\s+", header=None, skiprows=1, names=["date", "P", "T", "RH", "p1", "p2", "p3", "p4"])
        for file in [i for i in self.path if "pta" in i][1:]:
            data_field = pd.concat([data_field, pd.read_csv(file, sep="\s+", header=None, skiprows=1, names=["date", "P", "T", "RH", "p1", "p2", "p3", "p4"])])
        rh = np.array(data_field["RH"].values)
        temp = np.array(data_field["T"].values)
        time_range = []
        for i in range(data_field.index.size):
            minute = int(np.round((data_field.date.iloc[i] - int(data_field.date.iloc[i])) *60))
            day = data_field.date.index[i]
            time_range += [pd.to_datetime(str(day[0])+ "-" +str(day[1])+ "-" +str(day[2])+ " " +str(int(data_field.date.iloc[i]))+ ":" +str(minute)+ ":00",
               format='%Y-%m-%d %H:%M:%S')]

        pd_time_range = pd.date_range(start=time_range[0], end=time_range[-1], freq="min")
        count_time = 0
        for t in pd_time_range:
            if t not in time_range:
                rh = np.insert(rh, count_time, np.nan)
                temp = np.insert(temp, count_time, np.nan)
            count_time+=1

        data_SMEARII["T15"]  = (["time"], temp[np.where((pd_time_range>=self.date[0]) & (pd_time_range<=self.date[1]))])
        data_SMEARII["RH15"] = (["time"], rh[np.where((pd_time_range>=self.date[0]) & (pd_time_range<=self.date[1]))])
        return data_SMEARII

### End
