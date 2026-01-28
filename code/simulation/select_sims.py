# -*- coding: utf-8 -*-
import scipy
import scipy.stats as stats
import numpy as np
import pandas as pd
import xarray as xr
from glob import glob

import default_settings as DS
from PyTMatrix import radar_variables

class select_simulations(object):
    """Select matching simulation from observations
    
    Attributes:
    	file_sim: 	File with simulated drop size distribution parameters (D0, mu, Nw).
    	file_disdr:	Parsivel data containing DSD parameters (D0, mu, Nw).
    """
    
    def __init__(self, file_sim, file_disdr, next_day=False):
        self.file_sim = file_sim
        self.file_disdr = file_disdr
        self.next_day = next_day
        
    def __call__(self):
        path_files = sorted(glob(self.file_sim + "*"))
        print(path_files)
        for indx_file, file in enumerate(path_files):
            if file == path_files[0]:
                self.ds_sims = xr.open_dataset(file)
            else:
                ds_temp = xr.open_dataset(file)
                ds_temp = ds_temp.assign_coords(intrinsic=ds_temp.intrinsic.data + (10 ** 5 * indx_file))
                self.ds_sims = xr.concat([self.ds_sims, ds_temp], dim="intrinsic")
        self.ds_disdr = xr.open_dataset(self.file_disdr)
        self.normalize()
        self.select()
        
    def select(self):
        self.create_ds()

        norm_sim_median = self.ds_sims[["D0_norm", "mu_norm", "Nw_norm"]].median(dim="simulation")
        number_droplets = np.where(self.ds_disdr.n_particles.data==0, 0, np.log10(self.ds_disdr.n_particles.data))

        for indx_time in range(0, self.ds_disdr.time.size):
            if (number_droplets[indx_time] >= 2) and (number_droplets[indx_time] <= 4):
                ds_disdr_time = self.ds_disdr.isel(time=indx_time)
                ds_sims_copy = norm_sim_median.copy()

                radii = [self.poly1d_D0norm(np.log10(ds_disdr_time.n_particles.data)), self.poly1d_munorm(np.log10(ds_disdr_time.n_particles.data)),
                         self.poly1d_Nwnorm(np.log10(ds_disdr_time.n_particles.data))]

                sel_dsds = ds_sims_copy.where((ds_sims_copy.D0_norm > ds_disdr_time.D0_norm.data - radii[0]) & (ds_sims_copy.D0_norm < ds_disdr_time.D0_norm.data + radii[0]) &
                                              (ds_sims_copy.mu_norm > ds_disdr_time.mu_norm.data - radii[1]) & (ds_sims_copy.mu_norm < ds_disdr_time.mu_norm.data + radii[1]) &
                                              (ds_sims_copy.Nw_norm > ds_disdr_time.Nw_norm.data - radii[2]) & (ds_sims_copy.Nw_norm < ds_disdr_time.Nw_norm.data + radii[2])
                                              ).dropna(dim="intrinsic").intrinsic.data

                ### Check if there are selected DSD's
                if sel_dsds.size > 0:
                    self.ds_selection["intrinsic_selection"][indx_time, :sel_dsds.size] = sel_dsds

                    radar_scatter = radar_variables(DS.pytmatrix_ltable, DS.scatter_limit)
                    radar_scatter.wavelength = "W"
                    ds_radar_variables = radar_scatter.prep_scatter(self.ds_sims.sel(intrinsic=sel_dsds), "intrinsic")

                    for key in list(self.ds_selection.keys())[2:-1]:                    # (median, std, mean)
                        data_median = ds_radar_variables[key].median(dim="intrinsic")
                        data_std    = ds_radar_variables[key].std(dim="intrinsic")
                        data_mean   = ds_radar_variables[key].mean(dim="intrinsic")
                        data_margin = stats.t.ppf(0.95, df=sel_dsds.size-1) * (data_std / np.sqrt(sel_dsds.size))
                        self.ds_selection[key][indx_time, :] = [data_median, data_std, data_mean, data_margin]

                    self.ds_selection["flag"][indx_time] = 1
                else:
                    self.ds_selection["flag"][indx_time] = 2

        ### Calculation of total precipitation
        # Filling empty spaces
        no_fit = np.where(self.ds_selection["flag"] == 2)[0]
        self.ds_selection["R"][no_fit, 0] = self.ds_disdr.R.isel(time=no_fit).data
        self.ds_selection["R"][no_fit, 2] = self.ds_disdr.R.isel(time=no_fit).data

        if self.next_day:
            ### Second day
            print("day two")
            ds_sel_prev = xr.open_dataset("data/230728/230728_selected_simulations.nc")
            ds_combined = xr.merge([self.ds_selection, ds_sel_prev])
            print(ds_combined)
            data_median = ds_combined["R"][:, 0] / 60
            data_std    = ds_combined["R"][:, 1] / 60
            data_mean   = ds_combined["R"][:, 2] / 60

            data_std_zeros = np.where(data_std > 0, data_std, 0)
            tril_array     = np.tril(np.ones((data_std_zeros.size, data_std_zeros.size)))

            limit = ds_sel_prev.time.size
            self.ds_selection["Acc_precip"][:, 0] = np.nancumsum(data_median)[limit:]
            self.ds_selection["Acc_precip"][:, 1] = np.sqrt(np.diag(tril_array @ np.outer(data_std_zeros, data_std_zeros) @ tril_array.T)[limit:])
            self.ds_selection["Acc_precip"][:, 2] = np.nancumsum(data_mean)[limit:]
        else:
            # First day
            data_median = self.ds_selection["R"][:,0]   /60
            data_std    = self.ds_selection["R"][:,1]   /60
            data_mean   = self.ds_selection["R"][:,2]   /60
            data_margin = stats.t.ppf(0.95, df=sel_dsds.size-1) * (data_std / np.sqrt(sel_dsds.size))

            data_std_zeros = np.where(data_std > 0, data_std, 0)
            tril_array     = np.tril(np.ones((data_std_zeros.size, data_std_zeros.size)))

            self.ds_selection["Acc_precip"][:, 0] = np.nancumsum(data_median)
            self.ds_selection["Acc_precip"][:, 1] = np.sqrt(np.diag(tril_array @ np.outer(data_std_zeros, data_std_zeros) @ tril_array.T))
            self.ds_selection["Acc_precip"][:, 2] = np.nancumsum(data_mean)
            self.ds_selection["Acc_precip"][:, 3] = stats.t.ppf(0.95, df=sel_dsds.size-1) * (self.ds_selection["Acc_precip"][:, 1] / np.sqrt(sel_dsds.size))

        ### Save to netcdf
        self.ds_selection.to_netcdf("data/selected_simulations.nc")
    
    def normalize(self):
        ### Normalization (X-Xmin)/(Xmax-Xmin)
        ## Normalize simulations
        self.ds_sims["D0_norm"] = (self.ds_sims.D0_sim - self.ds_sims.min().D0_sim) / (self.ds_sims.max().D0_sim - self.ds_sims.min().D0_sim)
        self.ds_sims["mu_norm"] = (self.ds_sims.mu_sim - self.ds_sims.min().mu_sim) / (self.ds_sims.max().mu_sim - self.ds_sims.min().mu_sim)
        self.ds_sims["Nw_norm"] = ((np.log10(self.ds_sims.Nw_sim) - np.log10(self.ds_sims.min().Nw_sim)) /
                                  (np.log10(self.ds_sims.max().Nw_sim) - np.log10(self.ds_sims.min().Nw_sim)))

        ## Normalize disdrometer data
        prep_disdr_D0            = np.where(self.ds_disdr.D0 == 0, np.nan, self.ds_disdr.D0)
        self.ds_disdr["D0_norm"] = (["time"], (prep_disdr_D0 - self.ds_sims.min().D0_sim.data) /
                                    (self.ds_sims.max().D0_sim.data - self.ds_sims.min().D0_sim.data))
        prep_disdr_mu            = np.where(self.ds_disdr.mu == 0, np.nan, self.ds_disdr.mu)                ## 0 might need to be changed
        self.ds_disdr["mu_norm"] = (["time"], (prep_disdr_mu - self.ds_sims.min().mu_sim.data) /
                                    (self.ds_sims.max().mu_sim.data - self.ds_sims.min().mu_sim.data))
        prep_disdr_Nw            = np.where(self.ds_disdr.Nw == 0, np.nan, self.ds_disdr.Nw)
        self.ds_disdr["Nw_norm"] = (["time"], (np.log10(prep_disdr_Nw) - np.log10(self.ds_sims.min().Nw_sim.data)) /
                                   (np.log10(self.ds_sims.max().Nw_sim.data) - np.log10(self.ds_sims.min().Nw_sim.data)))

        ### Get DSD parameter std for every number of droplets
        n_particles_copy = self.ds_sims.n_intrinsic_particles.copy()
        n_particles_copy = n_particles_copy.where(np.log10(self.ds_sims.n_intrinsic_particles)<=4, drop=True)
        norm_sim_std = self.ds_sims[["D0_norm", "mu_norm", "Nw_norm"]].std(dim="simulation").sel(intrinsic=n_particles_copy.intrinsic)

        coef = [[], [], []]
        for indx_name, var_name in enumerate(["D0_norm", "mu_norm", "Nw_norm"]):
            H, xedges, yedges = np.histogram2d(np.log10(n_particles_copy.data), norm_sim_std[var_name], bins=400)
            xcenters, ycenters = (xedges[:-1] + xedges[1:]) / 2, (yedges[:-1] + yedges[1:]) / 2
            coef[indx_name] = np.polyfit(xcenters, ycenters[np.nanargmax(H, axis=1)], 2)


        self.poly1d_D0norm, self.poly1d_munorm, self.poly1d_Nwnorm = np.poly1d(coef[0]), np.poly1d(coef[1]), np.poly1d(coef[2])

        ### Plot DSD parameter radii estimation
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm
        ylim_var = [0.06, 0.08, 0.05]
        labels = ["a) $D_{0}$ ", "b) $\mu$", "c) $N_{w}$"]

        fig, ax = plt.subplots(5, figsize=(15, 8))
        plt.suptitle("Estimation of DSD parameter radii", fontsize=20)

        for indx_ax, var_name in enumerate(["D0_norm", "mu_norm", "Nw_norm"]):
            ax[indx_ax].set_title(labels[indx_ax], fontsize=16, loc="left")
            ax[indx_ax].hist2d(np.log10(n_particles_copy), norm_sim_std[var_name], bins=400, cmin=1, norm=LogNorm(vmin=1, vmax=400))
            ax[indx_ax].set(xlabel="Number of drops (log(#))", ylabel="Standard deviation (-)", ylim=(0, ylim_var[indx_ax]), xlim=(2,4))

        ax[0].plot(np.arange(2, 4.1, 0.1), self.poly1d_D0norm(np.arange(2, 4.1, 0.1)), "--", color="k")
        ax[1].plot(np.arange(2, 4.1, 0.1), self.poly1d_munorm(np.arange(2, 4.1, 0.1)), "--", color="k")
        ax[2].plot(np.arange(2, 4.1, 0.1), self.poly1d_Nwnorm(np.arange(2, 4.1, 0.1)), "--", color="k")
        ax[3].plot(np.arange(2, 4.1, 0.1), self.poly1d_D0norm(np.arange(2, 4.1, 0.1)), label=labels[0])
        ax[3].plot(np.arange(2, 4.1, 0.1), self.poly1d_munorm(np.arange(2, 4.1, 0.1)), label=labels[1])
        ax[3].plot(np.arange(2, 4.1, 0.1), self.poly1d_Nwnorm(np.arange(2, 4.1, 0.1)), label=labels[2])

        ax[3].legend()
        ax[3].set(xlabel="Number of drops (log(#))", ylabel="Standard deviation (-)", ylim=(0, 0.025), xlim=(2, 4))
        ax[3].set_title("d) Radii estimation curves", fontsize=16, loc="left")

        cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=LogNorm(vmin=1, vmax=400), cmap="viridis"), cax=ax[4])
        cbar.set_label(label='Number of simulations (#)', size=14)
        cbar.set_ticks([1, 10, 100], labels=["$10^{0}$", "$10^{1}$", "$10^{2}$"], size=12)

        for i in range(0, 4):
                ax[i].grid()
                ax[i].xaxis.label.set_fontsize(14)
                ax[i].yaxis.label.set_fontsize(14)
                for item in ax[i].get_xticklabels() + ax[i].get_yticklabels():
                    item.set_fontsize(12)

        ax[0].set(xticklabels=(""), xlabel=(""))
        ax[1].set(xticklabels=(""), xlabel=(""), ylabel=(""))
        ax[3].set(ylabel=(""))

        ax[0].set_position([0.125, 0.53, 0.35, 0.35])
        ax[1].set_position([0.5477272727272726, 0.53, 0.35, 0.35])
        ax[2].set_position([0.125, .125, 0.35, 0.35])
        ax[3].set_position([0.5477272727272726, 0.125, 0.35, 0.35])
        ax[4].set_position([0.905, 0.53, 0.01, 0.35])
        plt.savefig("figures/std_estimation.png", dpi=400)
        plt.show()

    def create_ds(self):
        """Create a data dictionary to store the data
        """
        time_size = self.ds_disdr.time.size
        empty_array = np.empty((time_size, 4))
        empty_array[:] = np.nan

        dict2xr = {"time":      {"dims": "time", "data": self.ds_disdr.time.data},
                   "stats":     {"dims": "stats", "data": np.arange(0,4), "attrs": {"units": "#", "long_name": "Statistics (median, std, mean, margin)"}},
                   "intrinsic": {"dims": "intrinsic", "data": np.arange(0, 10**4), "attrs": {"units": "#"}},

                   "flag"               : {"dims": "time", "data": np.zeros(time_size),
                                           "attrs": {"units": "-", "long_name": "Flag: 0: No precip, 1: precip /w DSD, 2: precip /wo DSD's"}},
                   "intrinsic_selection": {"dims": ("time", "intrinsic"), "data": np.zeros((time_size, 10**4)),
                                           "attrs": {"units": "#", "long_name": "Selected intrinsic simulations"}},

                   "D0":    {"dims": ("time", "stats"), "data": empty_array.copy(),
                             "attrs": {"units": "mm", "long_name": "Median volume diameter"}},
                   "mu":    {"dims": ("time", "stats"), "data": empty_array.copy(),
                             "attrs": {"units": "-", "long_name": "Parameter of gamma DSD"}},
                   "Nw":    {"dims": ("time", "stats"), "data": empty_array.copy(),
                             "attrs": {"units": "1/(mm*mm3)", "long_name": "intercept parameter of gamma DSD"}},
                   'Zh_dBZ':{"dims": ("time", "stats"), "data": empty_array.copy(),
                             "attrs": {"units": "dBZ", "long_name": "Radar reflectivity factor"}},
                   'R':     {"dims": ("time", "stats"), "data": empty_array.copy(),
                             "attrs": {"units": "mm", "long_name": "rainfall rate"}},
                   'mdv':   {"dims": ("time", "stats"), "data": empty_array.copy(),
                             "attrs": {"units": "m/s", "long_name": "Mean Doppler velocity"}},
                   'Ai':    {"dims": ("time", "stats"), "data": empty_array.copy(),
                             "attrs": {"units": "dB/km", "long_name": "rain attenuation"}},
                   'Acc_precip':  {"dims": ("time", "stats"), "data": np.zeros((time_size, 4)),
                             "attrs": {"units": "mm", "long_name": "Total precipitation"}},
                   }

        self.ds_selection = xr.Dataset.from_dict(dict2xr)

### End

