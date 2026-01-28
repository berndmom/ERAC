# -*- coding: utf-8 -*-
"""
Created on Thu Oct 19 16:23:44 2023

@author: bernd
"""

import numpy as np
from scipy import interpolate
from scipy.integrate import trapz

class evaporation(object):
    def __init__(self, data_SMEAR, data_disdr, DS, psd_D, psd_dD):
        self.data_SMEAR = data_SMEAR
        self.data_disdr = data_disdr
        self.DS = DS
        self.psd_D = psd_D[3:]
        self.psd_dD = psd_dD[3:]
        
    def __call__(self):
        self.evaporation()
        return self.data_disdr

    def evaporation(self):
        ind_time    = self.data_disdr.time.shape[0]
        ind_Dclass  = self.psd_D.shape[0]
        data_evap = np.empty((ind_time, 149 + 1, ind_Dclass))
        data_evap[:, 0, :] = self.psd_D * 10 ** -3     # from mm to m

        ### Interpolate
        self.prepare_data()

        for time in range(0,ind_time):
            if self.data_disdr.n_particles.data[time]>0:
                data_RH, data_T = self.get_profile(self.data_SMEAR.isel(time=time))

                for count_height, height in enumerate(range(2,151,1)):
                    # Convert diameter to radius
                    rd = data_evap[time, count_height, :] / 2  # m
                    func_RH = interpolate.interp1d(self.DS.weather_station["altitude"], data_RH)  # select different height
                    RH = func_RH(height)
                    func_T = interpolate.interp1d(self.DS.weather_station["altitude"], data_T)       # select different height
                    T = 273.15 + func_T(height)
                    v = 9.65 - (10.3 * np.exp(-0.6 * (2 * rd * 10**3))) # D/rd in mm
                    # Evaporation decreases the droplet radius. This needs to be added (+ -> -).
                    rd_evap = self.calc_rd(rd, v, T, RH, dH=1)                  # input rd in meters
                    data_evap[time, count_height + 1, :] = 2 * (rd - rd_evap)   # saved as diameter
            else:
                data_evap[time,:] = np.nan

        # DSD parameters
        Dm     = np.empty((len(self.data_disdr.time)))          # mass-weighted mean diameter (mm)
        mu     = np.empty((len(self.data_disdr.time)))          # width of the dsd (-)
        D0     = np.empty((len(self.data_disdr.time)))          # median volume diameter based on mu (mm)
        Nw     = np.empty((len(self.data_disdr.time)))          # intercept parameter (mm-1 m-3)
        D_meas = np.empty((len(self.data_disdr.time),32))
        
        count_time = 0
        for indx_time, time in enumerate(self.data_disdr.time):
            if self.data_disdr.n_particles.data[indx_time]>0:
                Dm[count_time], mu[count_time], D0[count_time], Nw[count_time] = self.calc_DSD_para(self.data_disdr.isel(time=indx_time).n_concentration_filtered.data, data_evap[count_time,-1,:])
                D_meas[count_time, :3] = 0
                D_meas[count_time, 3:] = data_evap[count_time, -1, :]
            else:
                Dm[count_time], mu[count_time], D0[count_time], Nw[count_time] = 0, 0, 0, 0
                D_meas[count_time,:] = 0
            count_time +=1

        self.data_disdr["Dm"]=(['time'],  Dm)
        self.data_disdr["mu"]=(['time'],  mu)
        self.data_disdr["D0"]=(['time'],  D0)
        self.data_disdr["Nw"]=(['time'],  Nw)
        self.data_disdr["D_disdr"]=(["time", "diameter"], D_meas)
        return self.data_disdr

    def prepare_data(self):
        for key in self.data_SMEAR.keys():
            list_nan = np.where(np.isnan(self.data_SMEAR[key].data) == True)[0]
            if list_nan.size > 0:
                for indx_nan in list_nan:
                    earlier = np.where(np.absolute(self.data_SMEAR[key][indx_nan-3:indx_nan].data) > 0)[0].size
                    later   = np.where(np.absolute(self.data_SMEAR[key][indx_nan+1:indx_nan+4].data) > 0)[0].size
                    if (earlier>0) & (later>0):
                        self.data_SMEAR[key][indx_nan] = self.data_SMEAR[key][indx_nan-3:indx_nan+4].mean(dim="time").data
                    elif (earlier>0):
                        self.data_SMEAR[key][indx_nan] = self.data_SMEAR[key][indx_nan - 3:indx_nan].mean(dim="time").data

    def get_profile(self, temporary_data):
        rh_data   = [temporary_data["RH15"].data]
        temp_data = [temporary_data["T15"].data]

        for key in list(self.DS.weather_station["var_names"]):
            if "RH" in self.DS.weather_station["var_names"][key]:
                rh_data += [temporary_data[self.DS.weather_station["var_names"][key]].data]
            elif "T" in self.DS.weather_station["var_names"][key]:
                temp_data += [temporary_data[self.DS.weather_station["var_names"][key]].data]
        return rh_data, temp_data
            
    def calc_DSD_para(self, number_density, psd_Devap):
        num_den_check = number_density[3:]
        psd_Devap = psd_Devap * 10 ** 3
            
        if np.nansum(num_den_check)>0:
            num_den_check = np.where(num_den_check>0, num_den_check, 0.0)
            M3 = trapz((psd_Devap**3) * num_den_check, psd_Devap, self.psd_dD)
            M4 = trapz((psd_Devap**4) * num_den_check, psd_Devap, self.psd_dD)
            # Calculate parameters
            Dm = M4/M3                                                        # Dm = M4/M3
            # sigma = sqrt((D-Dm)*M3/M3)
            sigma = np.sqrt(trapz((psd_Devap-Dm)**2 * ((psd_Devap**3) * num_den_check), psd_Devap, self.psd_dD) / M3)# mm
            mu = (Dm**2 / sigma**2) - 4                                       # mu = (Dm**2/sigma**2) - 4               
            D0 = ((3.67 + mu) / (4 + mu)) * Dm                                # D0 = (3.67+mu) / (4+mu) * Dm based on mu                
            Nw = ((3.67)**4 / 6) * (M3 / D0**4)                               # Nw = (3.67)**4 / 6 * (M3 / D0**4) 
        else: 
            Dm, mu, D0, Nw = np.nan, np.nan, np.nan, np.nan
        return Dm, mu, D0, Nw             
            
    def calc_rd(self, rd, v, T, RH, dH):
        # Constants
        rho_l = 997  # (kg/m3)               mass density of liquid water
        R = 461.5  # (J/kg K)              indiv. gas constant for water vapor (J/kg K)
        # Mw =    18.015 * 10**-3         # (kg/mol)              molar mass water
        e0 = 6.1121  # (kPa) or (kg/m s2)    vapor pressure in equilibrium ...
        Dv = 2 * 10 ** -5  # (m2/s)                diffusivity of water vapor in air
        lv = 2.26 * 10 ** 6  # (J/kg)                latent heat of vaporization water
        # lv = 40.66 * 10 ** 3            # (J/mol)               latent heat of vaporization water
        kt = 2.4 * 10 ** -2  # (J/m s K)             conductivity of air
        Sk = 1  # (-)
        vair = 1.48 * 10 ** -5  # (m2/s)                kinematic viscosity of air

        # Vapor pressure (Buck equation) with P in kPa and T in Celsius
        es = e0 * np.exp((17.67 * (T - 273.15)) / ((T - 273.15) + 243.5)) * 10 ** 2  # from kPa to Pa
        # G; slowly varying function of physical variables
        Fd = (rho_l * R * T) / (Dv * es)
        Fk = ((rho_l * lv) / (kt * T)) * ((lv / (R * T)) - 1) * Sk

        # Ventilation effect
        Nre = 2 * rd * (v / vair)
        fvent = .78 + .28 * (Nre ** .5)

        # if Nre < 2.5:      fvent = 1 + .09 * Nre
        # else:              fvent = .78 + .28 * (Nre ** .5)
        return ((fvent * ((RH / 100) - 1) * dH) / (v * rd * (Fd + Fk)))

### End
