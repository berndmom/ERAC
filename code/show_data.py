# -*- coding: utf-8 -*-
"""
Created on Wed Oct 18 10:58:01 2023

@author: bernd
"""
### Load packages
import scipy 
import numpy as np
import pandas as pd
import xarray as xr
from glob import glob
from datetime import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from load_data import load_data
import plotting.overview as overview
import plotting.specific_att as sp_att
from PyTMatrix import radar_variables

class show_data(object):
    def __init__(self, DS, date):
        self.DS     = DS
        self.date   = [datetime.strptime(date[0], '%Y-%m-%d %H:%M:%S'), datetime.strptime(date[1], '%Y-%m-%d %H:%M:%S')]
    
    def load_period(self, root_path):
        if self.date[0].day == self.date[1].day:
            path_files = glob(root_path + "*")
            load_data_class = load_data(path_files, self.date, self.DS)
            self.ds_categorize, self.ds_pluvio, self.ds_disdr, self.ds_sim, self.ds_selection = load_data_class()
        else:
            for indx_day in range(self.date[0].day, self.date[1].day+1):
                if indx_day == self.date[0].day:
                    path_files = glob(root_path[0] + "*")
                    print(path_files)
                    date_str = (str(self.date[0].year) + "-" + "{:02d}".format(self.date[0].month) + "-" + "{:02d}".format(indx_day) + " 23:59:59")
                    temp_date = [self.date[0], datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S')]
                    load_data_class = load_data(path_files, temp_date, self.DS)
                    self.ds_categorize, self.ds_pluvio, self.ds_disdr, self.ds_sim, self.ds_selection = load_data_class()
                else:
                    path_files = glob(root_path[1] + "*")
                    print(path_files)
                    date_str = (str(self.date[1].year) + "-" + "{:02d}".format(self.date[1].month) + "-" + "{:02d}".format(indx_day) + " 00:00:00")
                    temp_date = [datetime.strptime(date_str, '%Y-%m-%d %H:%M:%S'), self.date[1]]
                    load_data_class = load_data(path_files, temp_date, self.DS)
                    temp_ds_categorize, temp_ds_pluvio, temp_ds_disdr, temp_ds_sim, temp_ds_selection = load_data_class()

            self.ds_categorize  = xr.concat([self.ds_categorize, temp_ds_categorize], dim="time")
            self.ds_pluvio      = xr.concat([self.ds_pluvio, temp_ds_pluvio], dim="time")
            self.ds_disdr       = xr.concat([self.ds_disdr, temp_ds_disdr], dim="time")
            self.ds_selection   = xr.concat([self.ds_selection, temp_ds_selection], dim="time")
        return self.ds_categorize, self.ds_pluvio, self.ds_disdr, self.ds_sim, self.ds_selection

    def create_plot(self, type, time=None, time_profiles=None):
        if type == "overview":
            overview.plot_overview(self.ds_categorize, self.ds_pluvio, self.ds_disdr, self.ds_selection, self.date)
        elif type == "specific attenuation":
            sp_att.plot_Ai(self.ds_categorize, self.ds_disdr, self.ds_selection, self.date)
        elif type == "dsd_overview":
            self.plot_dsd(time)
        elif type == "profiles":
            self.profiles(time_profiles)

    def profiles(self, time_profiles):
        fig, ax = plt.subplots(8,1, figsize=(18,10))
        #### Axes 0: Radar reflectivity
        self.ds_categorize.Z_uncorrected.T.plot(ax=ax[0], cmap="pyart_HomeyerRainbow", vmin=-30, vmax=25, add_colorbar=False)

        ##### Axes 1: Lidar (Ceilometer)
        norm_log = mpl.colors.LogNorm(vmin=10**-7 , vmax=10**-4)
        self.ds_categorize.beta.T.plot(ax=ax[1], cmap="pyart_LangRainbow12", norm=norm_log, add_colorbar=False)

        ### Axis settings
        ax[0].set(ylabel="Height (km)", xticklabels=[], ylim=(0, 12), xlabel="", xlim=(pd.to_datetime(self.date[0]), pd.to_datetime(self.date[1])),
                  yticks=[0, 2000, 4000, 6000, 8000, 10000, 12000], yticklabels=[0, 2, 4, 6, 8, 10, 12])
        ax[1].set(ylabel="Height (km)", xticklabels=[], ylim=(0, 2.5), xlabel="Time UTC", xlim=(pd.to_datetime(self.date[0]), pd.to_datetime(self.date[1])),
                  yticks=[0, 500, 1000, 1500, 2000, 2500], yticklabels=[0, .5, 1.0, 1.5, 2.0, 2.5])

        cmap = "pyart_HomeyerRainbow"
        norm = mpl.colors.Normalize(vmin=-30, vmax=25)
        cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax[2], orientation='vertical')
        cbar.set_label(label='Zh (dBZ)', size=16)
        cbar.set_ticks(np.arange(-30, 21, 10), labels=np.arange(-30, 21, 10), size=14)

        cmap = "pyart_LangRainbow12"
        cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_log, cmap=cmap), cax=ax[3], orientation='vertical')
        cbar.set_label(label='Att. backsca. coeff. \n ($sr^{-1}$ $m^{-1}$)', size=16)
        cbar.set_ticks([10**-7, 10**-6, 10**-5, 10**-4], labels=["$10^{-7}$", "$10^{-6}$", "$10^{-5}$", "$10^{-4}$"], size=14)

        ### Radar variables
        ds_cat_corr = self.ds_categorize.sel(time=self.ds_selection.time, method="nearest").isel(height=slice(2, 370)).shift(time=1)
        radar_range = np.repeat((ds_cat_corr.height.data - ds_cat_corr.altitude.data)[np.newaxis, :], ds_cat_corr.time.size, axis=0)

        ### Selection variables
        select_refl_med = np.where(10 ** (self.ds_selection.Zh_dBZ.data[:, 0] / 10) > 0, self.ds_selection.Zh_dBZ.data[:, 0], np.nan)
        sp_att_med = np.repeat(self.ds_selection.Ai.data[:, 0][:, np.newaxis], ds_cat_corr.height.size, axis=1)

        sp_att_med_zeros = np.where(sp_att_med > 0, sp_att_med, 0)
        ds_cat_corr["Z_Ai_corrected"] = (("time", "height"), ds_cat_corr.Z_uncorrected.data + (radar_range * (sp_att_med_zeros / 1000)))
        ds_cat_corr["radome_correction"] = ("time", select_refl_med - ds_cat_corr.Z_Ai_corrected.data[:, 0])
        radome_correction_zeros = np.where(np.absolute(ds_cat_corr["radome_correction"]) > 0, ds_cat_corr["radome_correction"], 0)
        ds_cat_corr["Z_radome_corrected"] = (("time", "height"), ds_cat_corr.Z_Ai_corrected.data +
                                             np.repeat(radome_correction_zeros[:, np.newaxis], ds_cat_corr.height.size, axis=1))

        title_labels = ["(a) Radar reflectivity factor", "(b) Attenuated backscatter coefficient", "", "", "(c) " + time_profiles[0][-5:],
                        "(d) " + time_profiles[1][-5:], "(e) " + time_profiles[2][-5:], "(f) " + time_profiles[3][-5:]]
        xlimits = [[12.5,16.5], [13,17], [15,19], [15,18]]

        for indx_ax in range(0, 4):
            ds_cat_corr_time = ds_cat_corr.sel(time=time_profiles[indx_ax], method='nearest')
            ax[1].plot([ds_cat_corr_time.time.data, ds_cat_corr_time.time.data], [0, 5000], "--", color='black', lw=3)
            selection_time  = self.ds_selection.sel(time=time_profiles[indx_ax], method='nearest')
            disdr_time      = self.ds_disdr.sel(time=time_profiles[indx_ax], method="nearest")
            mask_ml         = np.where((ds_cat_corr_time.target_classification > 0) & (ds_cat_corr_time.target_classification < 4), True, False)
            melting_layer   = ds_cat_corr_time.height.data[np.max(np.where(mask_ml == True)[0])]

            # Simulation
            ax[indx_ax + 4].errorbar(selection_time.Zh_dBZ.data[0], 175, xerr=2 * selection_time.Zh_dBZ.data[1], ecolor="grey", lw=7, alpha=.5)
            ax[indx_ax + 4].errorbar(selection_time.Zh_dBZ.data[0], 175, xerr=selection_time.Zh_dBZ.data[1], ecolor="grey", lw=12, alpha=1)
            ax[indx_ax + 4].errorbar(selection_time.Zh_dBZ.data[0], 175, xerr=0.02, ecolor="gold", lw=17)

            ### Profiles
            ax[indx_ax+4].plot(ds_cat_corr_time["Z_radome_corrected"][0:75], ds_cat_corr_time.height[0:75], color="k", linewidth=3, label="Corrected")
            profile_height = np.insert(ds_cat_corr_time.height, 0, 150)
            simulation_profile = selection_time.Zh_dBZ.data[0] - ((profile_height - ds_cat_corr_time.height.data[0]) * (selection_time.Ai.data[0]/1000))
            ax[indx_ax+4].plot(simulation_profile[2:75], profile_height[2:75], "--", color="green",linewidth=2, label="Simulated")
            ### Confidence intervals
            Ze_low, Ze_high = selection_time.Zh_dBZ.data[0] - 2*selection_time.Zh_dBZ.data[1], selection_time.Zh_dBZ.data[0] + 2*selection_time.Zh_dBZ.data[1]
            Ai_low, Ai_high = selection_time.Ai.data[0]     - 2*selection_time.Ai.data[1],     selection_time.Ai.data[0]     + 2*selection_time.Ai.data[1]
            simulation_profile_low = Ze_low - ((profile_height - ds_cat_corr_time.height.data[0]) * (Ai_low / 1000))
            ax[indx_ax+4].plot(simulation_profile_low[2:75], profile_height[2:75], "--", color="blue", linewidth=2, label="SD -2\u03C3")
            simulation_profile_high = Ze_high - ((profile_height - ds_cat_corr_time.height.data[0]) * (Ai_high / 1000))
            ax[indx_ax+4].plot(simulation_profile_high[2:75], profile_height[2:75], "--", color="red", linewidth=2, label="SD +2\u03C3")

            ax[indx_ax+4].plot([xlimits[indx_ax][0], xlimits[indx_ax][1]], [melting_layer, melting_layer], "--", color="purple", linewidth=3, label="Melting layer")
            ax[indx_ax+4].scatter(disdr_time.Zh_dBZ.data, [75], color="deepskyblue", label="Disdrometer", s=100)
            ax[indx_ax+4].scatter(ds_cat_corr_time["Z_radome_corrected"][0], ds_cat_corr_time.height[0], color="gold", label="Radar", s=100, zorder=10)

        for i in [0, 1, 4, 5, 6, 7]:
            if i in [0,1]:
                ax[i].xaxis.set_major_formatter(mdates.DateFormatter("%H"))
                ax[i].xaxis.set_major_locator(mdates.HourLocator(interval=2))
            elif i in [5,6,7]:
                ax[i].set(xticks=np.arange(xlimits[i-4][0], xlimits[i-4][1]+1,1), xticklabels=np.arange(xlimits[i-4][0], xlimits[i-4][1]+1,1),
                          xlabel="Reflectivity (dBZ)", xlim=(xlimits[i-4][0], xlimits[i-4][1]), ylim=(0, 2),
                          yticks=[0, 500, 1000, 1500, 2000], yticklabels=["","","","",""], ylabel="")
            elif i in [4]:
                ax[i].set(xticks=np.arange(xlimits[i - 4][0], xlimits[i - 4][1] + 1, 1), xticklabels=np.arange(xlimits[i - 4][0], xlimits[i - 4][1] + 1, 1),
                          xlabel="Reflectivity (dBZ)", xlim=(xlimits[i - 4][0], xlimits[i - 4][1]), ylim=(0, 2),
                          yticks=[0, 500, 1000, 1500, 2000], yticklabels=[0, 0.5, 1.0, 1.5, 2.0], ylabel="Height (km)")

            ax[i].grid()
            ax[i].set_title(title_labels[i], fontsize=19, loc="left")
            ax[i].xaxis.label.set_fontsize(16)
            ax[i].yaxis.label.set_fontsize(16)
            for item in ax[i].get_xticklabels() + ax[i].get_yticklabels():
                item.set_fontsize(14)

        ax[0].set_xticklabels("")
        ax[1].set_xlabel("Time (UTC)", fontsize=16)
        ax[7].legend(loc=1)

        # Left, Bottom, Width, Height
        ax[0].set_position([.05, .785, .85, .155])
        ax[1].set_position([.05, .58, .85, .155])
        ax[2].set_position([.92, .785, .0075, .155])
        ax[3].set_position([.92, .58, .0075, .155])
        ax[4].set_position([.0875, .09, .15, .4])
        ax[5].set_position([.3125, .09, .15, .4])
        ax[6].set_position([.5375, .09, .15, .4])
        ax[7].set_position([.7625, .09, .15, .4])

        plt.savefig("figures/profiles.png", dpi=400)
        plt.show()

    
    def plot_dsd(self, time):
        disdr_time     = self.ds_disdr.sel(time=time, method="nearest")
        selection_time = self.ds_selection.sel(time=time, method="nearest")

        # Simulation
        sel_numbers = selection_time.intrinsic_selection[np.where(selection_time.intrinsic_selection>0)[0]].astype("int64")
        simulations = self.ds_sim.sel(intrinsic=sel_numbers)
        radar_scatter = radar_variables(self.DS.pytmatrix_ltable, self.DS.scatter_limit)
        radar_scatter.wavelength = "W"
        ds_radar_variables = radar_scatter.prep_scatter(simulations, "intrinsic")

        D0, mu, Nw = simulations.D0.values, simulations.mu.values, simulations.Nw.values
        D0, mu, Nw = (np.repeat(D0[:, np.newaxis], self.DS.D_parsi.size, axis=1), np.repeat(mu[:, np.newaxis], self.DS.D_parsi.size, axis=1),
                      np.repeat(Nw[:, np.newaxis], self.DS.D_parsi.size, axis=1))
        f_mu = (6 / (3.67**4)) * (((3.67+mu)**(mu+4)) / (scipy.special.gamma(mu+4)))
        ND_simulations = np.log10(Nw * f_mu * ((self.DS.D_parsi / D0) ** mu) * np.exp( -((3.67 + mu) * (self.DS.D_parsi / D0))))

        f_mu = (6 / (3.67 ** 4)) * (((3.67 + disdr_time.mu.data) ** (disdr_time.mu.data + 4)) / (scipy.special.gamma(disdr_time.mu.data + 4)))
        ND_disdr = np.log10(disdr_time.Nw.data * f_mu * ((self.DS.D_parsi / disdr_time.D0.data) ** disdr_time.mu.data) *
                            np.exp(-((3.67 + disdr_time.mu.data) * (self.DS.D_parsi / disdr_time.D0.data))))

        radar_variables_med = radar_scatter.prep_scatter(simulations.median(dim="intrinsic")[["D0", "mu", "Nw"]].expand_dims(dim="time", axis=0), "time")
        f_mu = (6 / (3.67 ** 4)) * (((3.67 + radar_variables_med.mu.data) ** (radar_variables_med.mu.data + 4)) / (scipy.special.gamma(radar_variables_med.mu.data + 4)))
        ND_med = np.log10(radar_variables_med.Nw.data* f_mu * ((self.DS.D_parsi / radar_variables_med.D0.data) ** radar_variables_med.mu.data) *
                          np.exp(-((3.67 + radar_variables_med.mu.data) * (self.DS.D_parsi / radar_variables_med.D0.data))))

        boxprops = dict(linewidth=2, color='k')
        whiskerprops = dict(linewidth=2, color='k')
        flierprops = dict(marker='d', markerfacecolor='none', markersize=8, markeredgecolor='k')
        medianprops = dict(linestyle='-', linewidth=2, color='blue')

        fig, ax = plt.subplots(6,1,figsize=(16,8))

        plot_disdr = np.where(disdr_time.n_concentration_filtered>0, np.log10(disdr_time.n_concentration_filtered), np.nan)
        ax[0].plot(self.DS.D_parsi, plot_disdr, "x-", color="#e41a1c", linewidth=3, label="Disdrometer observation", zorder=10)
        ax[0].plot(self.DS.D_parsi, ND_disdr, "x-", color="lime", linewidth=3, label="Disdrometer fit", zorder=9)
        ax[0].plot(self.DS.D_parsi, ND_med, "x-", color="blue", linewidth=3, label="Intrinsic ensemble median", zorder=9)

        for k in range(0, self.DS.D_parsi.shape[0]):
            box = ax[0].boxplot(ND_simulations[:,k], positions=[self.DS.D_parsi[k]], widths=.1, boxprops=boxprops,
                             flierprops=flierprops, medianprops=medianprops, whiskerprops=whiskerprops)
            for cap in zip(box["caps"]):
                cap[0].set(linewidth=2)

        ax[0].set(xlabel=("Diameter (mm)"), ylabel=("$log_{10}$(N(D)) ($log_{10}$(mm⁻¹ m⁻³))"))

        ax[0].set_title("Example drop size distribution", fontsize=26)
        ax[0].text(0.02, 4.1, "(a)", fontsize=18)
        ax[0].set(xlim=(0,3), ylim=(-1,4))
        ax[0].set_xticks(np.arange(0,3.1,.5), labels=np.arange(0,3.1,.5))
        ax[0].xaxis.label.set_fontsize(18)
        ax[0].yaxis.label.set_fontsize(18)
        for item in ax[0].get_xticklabels() + ax[0].get_yticklabels():
            item.set_fontsize(16)

        ### Histograms
        variables = ["Zh_dBZ", "R", "D0", "mu", "Nw"]
        title_number = ["(b)", "(c)", "(d)", "(e)", "(f)"]
        var_name = ["Zh (dBZ)", "R (mm $hr^{-1}$)", "$D_{0}$ (mm)", "$\mu$ (-)", "$N_{w}$ ($log_{10}$(mm⁻¹ m⁻³))"]

        count_max = 0
        for indx_ax in range(1,6):
            if variables[indx_ax-1] == "Nw":
                plot_hist = np.log10(ds_radar_variables[variables[indx_ax-1]])
            else:
                plot_hist = ds_radar_variables[variables[indx_ax-1]]

            histo = ax[indx_ax].hist(plot_hist, bins=10, color="k", alpha=.5)
            ax[indx_ax].set_xticks(np.round(np.linspace(histo[1][0], histo[1][-1], 3), 2),
                                   labels=np.round(np.linspace(histo[1][0], histo[1][-1], 3), 2))
            if np.max(histo[0]) > count_max:
                count_max = np.max(histo[0])

        for indx_ax in range(1, 6):
            if variables[indx_ax-1] == "Nw":
                plot_disdr  = np.log10(disdr_time[variables[indx_ax-1]])
                plot_med    = np.log10(radar_variables_med[variables[indx_ax-1]])
            else:
                plot_disdr  = disdr_time[variables[indx_ax-1]]
                plot_med    = radar_variables_med[variables[indx_ax-1]]
            ax[indx_ax].plot([plot_disdr, plot_disdr], [0, (np.ceil(count_max / 10) * 10)], color="lime", lw=3)
            ax[indx_ax].plot([plot_med, plot_med],     [0, (np.ceil(count_max / 10) * 10)], color="blue", lw=3)
            ax[indx_ax].set_title(title_number[indx_ax-1], loc="left", fontsize=18)

            for item in ax[indx_ax].get_xticklabels() + ax[indx_ax].get_yticklabels():
                item.set_fontsize(16)
            ax[indx_ax].set_xlabel(var_name[indx_ax-1], fontsize=16)
            if title_number[indx_ax-1] in ["(b)", "(d)", "(f)"]:
                ax[indx_ax].set_yticks(np.linspace(0, (np.ceil(count_max / 10) * 10), 4))
                ax[indx_ax].set_ylabel("Simulations (#)", fontsize=16)
            else:
                ax[indx_ax].set_yticks(np.linspace(0, (np.ceil(count_max / 10) * 10), 4))
                ax[indx_ax].set_yticklabels([" " for x in np.linspace(0, (np.ceil(count_max / 10) * 10), 4)])
            ax[indx_ax].set_ylim(0, np.ceil(count_max / 10) * 10)
            ax[indx_ax].grid()

        ax[0].grid()
        ax[0].legend(loc=1, fontsize=18)
        ax[0].text(5.1, -.6, "Ensemble size:\n         " + str(simulations.intrinsic.size), fontsize=18)

        # Left, Bottom, Width, Height
        ax[0].set_position([.06, .1, .45, .8])
        ax[1].set_position([.56, .7, .2, .2])
        ax[2].set_position([.79, .7, .2, .2])
        ax[3].set_position([.56, .4, .2, .2])
        ax[4].set_position([.79, .4, .2, .2])
        ax[5].set_position([.56, .1, .2, .2])

        plt.savefig("figures/example_dsd.png", dpi=400)
        plt.show()

### End
