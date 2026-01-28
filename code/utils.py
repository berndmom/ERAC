# -*- coding: utf-8 -*-
"""
Created on Wed Oct 18 10:58:01 2023

@author: bernd
"""
### Load packages
import numpy as np
import xarray as xr
from scipy.integrate import trapz

def DSD_parameters(data_dsd, data_raw):
    D_median    = np.repeat((data_raw.diameter.data*1000)[np.newaxis,:], data_dsd.time.size, axis=0)
    D_spread    = np.repeat((data_raw.diameter_spread.data * 1000)[np.newaxis,:], data_dsd.time.size, axis=0)

    number_density = data_dsd['n_concentration_filtered']

    M3 = trapz((D_median ** 3) * number_density, D_median, D_spread)
    M4 = trapz((D_median ** 4) * number_density, D_median, D_spread)

    # Calculate parameters
    Dm      = M4 / M3  # Dm = M4/M3
    Dm_repeat = np.repeat(Dm[:, np.newaxis], data_dsd.diameter.size, axis=1)
    # sigma = sqrt((D-Dm)*M3/M3)  # mm
    sigma   = np.sqrt(trapz((D_median - Dm_repeat) ** 2 * ((D_median ** 3) * number_density), D_median, D_spread) / M3)
    mu      = (Dm ** 2 / sigma ** 2) - 4  # mu = (Dm**2/sigma**2) - 4
    D0      = ((3.67 + mu) / (4 + mu)) * Dm  # D0 = (3.67+mu) / (4+mu) * Dm based on mu
    Nw      = ((3.67) ** 4 / 6) * (M3 / D0 ** 4)  # Nw = (3.67)**4 / 6 * (M3 / D0**4)

    data_list = [Dm, mu, D0, Nw]
    for indx_param, dsd_param in enumerate(["Dm","mu", "D0", "Nw"]):
        data_dsd[dsd_param] = (['time'], data_list[indx_param])
    return data_dsd

def filter_gaps(DS, data_dsd):
    key_list = list(data_dsd.keys())[3:]
    indx_time = np.where(data_dsd.n_concentration_filtered.sum(dim="diameter").data>0)[0]
    indx_values = np.where(data_dsd["n_concentration_filtered"] > 0)

    for i in indx_time:
        indx_time_values = indx_values[1][np.where(indx_values[0]==i)[0]]

        if indx_time_values.shape[0] >= DS.disdr["length"]:
            ### Check continuity
            count_continuity = 0
            continuity_range = []

            for count, indx_streak in enumerate(np.diff(indx_time_values)):
                if count_continuity == DS.disdr["length"]-1:
                    continue
                elif indx_streak == 1:
                    continuity_diff = indx_time_values[count+1] - indx_time_values[count]
                    if continuity_diff == 1:
                        count_continuity += 1
                        continuity_range += [count, count+1]
                elif count_continuity < DS.disdr["length"]-1:
                    count_continuity = 0
                    continuity_range = []

            if count_continuity >=DS.disdr["length"]-1:
                ### Check gap
                continuity_left = indx_time_values[:continuity_range[0]][::-1]
                continuity_right = indx_time_values[continuity_range[-1]+1:]

                for j in continuity_left:
                    if (indx_time_values[continuity_range[0]] - j) > DS.disdr["gap"]:
                        data_dsd["n_concentration_filtered"][i][:indx_time_values[continuity_range[0]]] = 0
                        data_dsd["n_particles_diameter"][i][indx_time_values[continuity_range[-1]] + 1:] = 0
                    else:
                        continuity_range[0] = continuity_range[0] - 1

                for j in continuity_right:
                    if j - (indx_time_values[continuity_range[-1]]) > DS.disdr["gap"]:
                        data_dsd["n_concentration_filtered"][i][indx_time_values[continuity_range[-1]]+1:] = 0
                        data_dsd["n_particles_diameter"][i][indx_time_values[continuity_range[-1]] + 1:] = 0
                    else:
                        continuity_range[-1] = continuity_range[-1] + 1
            else:
                for indx_param in key_list:
                    data_dsd[indx_param][i] = 0
        else:
            for indx_param in key_list:
                data_dsd[indx_param][i] = 0

    data_dsd["n_particles_filtered"] = (["time"], data_dsd.n_particles_diameter.sum(dim=["diameter"]).data)
    return data_dsd

def filter_vd_diagram(DS, data_dsd, data_raw):
    D_mid       = data_raw.diameter.data
    D_spread    = data_raw.diameter_spread.data
    v_mid       = data_raw.velocity.data

    V_atlas = np.abs(9.65 - 10.3 * np.exp(-0.6 * D_mid*1000)).T
    if DS.disdr["border"] == True:  # Sampling volume corrected for border cases:
        Vs_calc = (DS.disdr["area"][0] - ((10 ** -3 * D_mid)) / 2) * DS.disdr["area"][1] * V_atlas * DS.disdr["time_interval"]
    else:  # Sampling volume:
        Vs_calc = DS.disdr["area"][0] * DS.disdr["area"][1] * V_atlas * DS.disdr["time_interval"]

    # Create mask
    mask_atlas = np.repeat(create_mask_VD(1.5 * V_atlas, 0.5 * V_atlas, v_mid)[np.newaxis,:,:], data_dsd.time.size, axis=0)
    data_dsd["data_raw_filtered"] =     (["time", "velocity", "diameter"], np.where(mask_atlas == 1, data_dsd.data_raw.data, 0))
    data_dsd["n_particles_diameter"] =  (["time", "diameter"], data_dsd.data_raw_filtered.sum(dim=["velocity"]).data)
    temp_n_concentration = data_dsd.data_raw_filtered.sum(dim=["velocity"]).data / np.repeat(((D_spread*1000) * Vs_calc)[np.newaxis,:], data_dsd.time.size, axis=0)
    data_dsd["n_concentration_filtered"] = (["time", "diameter"], temp_n_concentration)
    return data_dsd

def create_mask_VD(V_atlas_up, V_atlas_down, v_median):
    mask = np.empty((32, 32))

    for i in range(0, 32):
        for j in range(0, 32):
            if V_atlas_down[i] > v_median[j] or V_atlas_up[i] < v_median[j]:
                mask[i][j] = False
            else:
                mask[i][j] = True

    mask = mask.T
    return mask

def parallax(DS, range):
    # Parallax correction (dual antenna or single antenna)
    # Applied correction
    V_single= np.exp(3 * np.log(2) * ((DS.radar["delta"] ** 2) / ((range * DS.radar["beam"]) ** 2)))
    parallax_single = 10 * np.log10(1 / V_single)

    # New correction
    V_dual = np.exp(3 * np.log(2) * (((DS.radar["phi"] ** 2) + ((DS.radar["theta"] + (DS.radar["delta"] / range)) ** 2)) / (DS.radar["beam"] ** 2)))
    parallax_dual = 10 * np.log10(1 / V_dual)
    return parallax_dual, parallax_single

def near_field(DS, range):
    # Near field correction
    rf = (2 * (DS.radar["width"] ** 2)) / (3.19 * 10 ** -3)
    r0 = range[np.where(range <= rf)[0]]
    return 10 * np.log10((5.26 * 10 ** -5 + ((r0 / rf) ** 2.5)) / (0.0117 + ((r0 / rf) ** 2.5)))

### End
