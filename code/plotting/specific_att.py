# -*- coding: utf-8 -*-
"""
Created on Thu Oct 19 11:25:08 2023

@author: bernd
"""

### Load modules and files
import scipy
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pyart

#####! Plot specific attenuation correction and status !#####
def plot_Ai(ds_categorize, ds_disdr, ds_selection, date):
    ### Radar variables
    ds_categorize   = ds_categorize.sel(time=ds_selection.time, method="nearest").isel(height=slice(2,370)).shift(time=1)
    radar_range = np.repeat((ds_categorize.height.data - ds_categorize.altitude.data)[np.newaxis, :], ds_categorize.time.size, axis=0)
    mask_ml         = np.where((ds_categorize.target_classification > 0) & (ds_categorize.target_classification < 4), True, False)
    ### Selection variables
    select_refl_med = np.where(10**(ds_selection.Zh_dBZ.data[:, 0]/10) > 0, ds_selection.Zh_dBZ.data[:, 0], np.nan)
    select_refl_std = np.where(ds_selection.Zh_dBZ.data[:, 1] == 0, np.nan, ds_selection.Zh_dBZ.data[:, 1])
    sp_att_med      = np.repeat(ds_selection.Ai.data[:, 0][:, np.newaxis], ds_categorize.height.size, axis=1)
    sp_att_std      = np.repeat(ds_selection.Ai.data[:, 1][:, np.newaxis], ds_categorize.height.size, axis=1)

    sp_att_med_zeros = np.where(sp_att_med > 0, sp_att_med, 0)
    ds_categorize["Z_Ai_corrected"] = (("time", "height"), ds_categorize.Z_uncorrected.data + (radar_range * (sp_att_med_zeros / 1000)))
    ds_categorize["radome_correction"]  = ("time", select_refl_med - ds_categorize.Z_Ai_corrected.data[:, 0])
    rad_corr_sel = ds_categorize.radome_correction.isel(time=slice(1600, 1688)).data
    radome_correction_zeros = np.where(np.absolute(ds_categorize["radome_correction"])>0, ds_categorize["radome_correction"], 0)
    ds_categorize["Z_radome_corrected"] = (("time", "height"), ds_categorize.Z_Ai_corrected.data +
                                           np.repeat(radome_correction_zeros[:, np.newaxis], ds_categorize.height.size, axis=1))

    ### Reflectivity profile based on specific attenuation
    disdr_range             = radar_range - np.repeat(radar_range[:,0][:, np.newaxis], ds_categorize.height.size, axis=1)
    select_refl_height      = np.repeat(select_refl_med[:, np.newaxis], ds_categorize.height.size, axis=1)
    select_refl_profile     = select_refl_height - (disdr_range * (sp_att_med/1000))
    select_refl_height_low  = select_refl_height - np.repeat((2 * select_refl_std)[:, np.newaxis], ds_categorize.height.size, axis=1)
    select_refl_prof_low    = select_refl_height_low - (disdr_range * ((sp_att_med - (2 * sp_att_std)) / 1000))
    select_refl_height_high = select_refl_height + np.repeat((2 * select_refl_std)[:, np.newaxis], ds_categorize.height.size, axis=1)
    select_refl_prof_high   = select_refl_height_high - (disdr_range * ((sp_att_med + (2 * sp_att_std)) / 1000))

    ### Store results methods
    refl_diff_ml    = np.empty(ds_selection.time.size)
    refl_diff_ml[:] = np.nan
    percentage      = np.empty(ds_selection.time.size)
    percentage[:]   = np.nan

    # Only radome correction
    method_radome       = select_refl_med - ds_categorize.Z_uncorrected.data[:, 0]
    method_radome_zeros = np.where(np.absolute(method_radome) > 0, method_radome, 0)
    method_Z_radome     = ds_categorize.Z_uncorrected.data + np.repeat(method_radome_zeros[:, np.newaxis], ds_categorize.height.size, axis=1)

    for indx_time in range(ds_selection.time.size):
        if np.absolute(select_refl_med[indx_time]) > 0:
            indx_ml = np.max(np.where(mask_ml[indx_time] == True)[0])
            ### Difference below ML
            refl_diff_ml[indx_time] = np.absolute(method_Z_radome.data[indx_time, indx_ml] - select_refl_profile[indx_time, indx_ml])
            ### Percentage of profile within 2 std
            low_lim  = method_Z_radome[indx_time, :indx_ml + 1] - select_refl_prof_low[indx_time, :indx_ml + 1]
            high_lim = method_Z_radome[indx_time, :indx_ml + 1] - select_refl_prof_high[indx_time, :indx_ml + 1]
            percentage[indx_time] = np.around((np.where((low_lim > 0) & (high_lim < 0))[0].shape[0] / (indx_ml+1)) * 100, 2)

    ds_selection["refl_diff_ml"] = ("time", refl_diff_ml)
    ds_selection["percentage"]   = ("time", percentage)

    data_iwc = xr.open_dataset("data/220526/20220526_hyytiala_iwc-Z-T-method.nc").sel(time=slice(date[0], date[1])).resample(time="1Min").max()
    data_iwc_adj = (data_iwc.iwc_retrieval_status.values.copy())

    for indx_time in range(data_iwc.time.size):
        # if percentage[indx_time] >= 75:
        #     data_iwc_adj[indx_time] = np.where(data_iwc_adj[indx_time] == 5, 10, data_iwc_adj[indx_time])
        if refl_diff_ml[indx_time] <= 1: #1
            data_iwc_adj[indx_time] = np.where(data_iwc_adj[indx_time] == 5, 10, data_iwc_adj[indx_time])

    target_class = ds_categorize.target_classification.copy()
    data_iwc_adj[np.where(target_class == 6)] = 8
    data_iwc_adj[np.where(((target_class == 3) | (target_class == 7)))] = 9

    for i in np.where(data_iwc_adj == 9)[0]:
        if np.where(data_iwc_adj[i] == 7)[0].size >0:
            data_iwc_adj[i, np.where(data_iwc_adj[i] == 9)[0][0]:np.where(data_iwc_adj[i] == 7)[0][-1]] = 9

    data_iwc = data_iwc.assign(iwc_retrieval_status_upd=(["time", "height"], data_iwc_adj))

    ### Plot ice water content retrieval status
    cmap = mpl.colors.ListedColormap(["white", "green", "orange", "lime", "yellow", "lightslategrey", "paleturquoise", "darkolivegreen"])
    bounds, ticks = [0, 1, 2, 3, 4, 5, 6, 7, 8], [.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(3, 1, figsize=(16, 8))

    data_iwc.iwc_retrieval_status.T.plot(ax=ax[0], cmap=cmap, norm=norm, add_colorbar=False)

    cmap = mpl.colors.ListedColormap(["white", "green", "orange", "lime", "yellow", "lightslategrey", "paleturquoise", "darkolivegreen", "beige", "#f781bf", "darkblue"])
    bounds, ticks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5]
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)
    p = data_iwc.iwc_retrieval_status_upd.T.plot(ax=ax[1], cmap=cmap, norm=norm, add_colorbar=False)

    ax[0].set(title="(a) Ice water content retrieval status", ylabel="Height (km)", xticklabels=[], ylim=(0, 12),
              xlabel="", yticks=[0, 2000, 4000, 6000, 8000, 10000, 12000], yticklabels=[0, 2, 4, 6, 8, 10, 12])
    ax[1].set(title="(b) Potential correction by disdrometer", ylabel="Height (km)", ylim=(0, 12),
              xlabel="Hour (UTC)", yticks=[0, 2000, 4000, 6000, 8000, 10000, 12000], yticklabels=[0, 2, 4, 6, 8, 10, 12])

    cbar = fig.colorbar(p, cax=ax[2], norm=norm, boundaries=bounds, orientation="horizontal")
    cbar.set_ticks(ticks=ticks, labels=["No ice present", "Reliable", "Uncorrected", "Corrected", "Ice from lidar",
                           "Ice above rain", "Clear above rain", "Positive temp.", "Melting layer", "Clouds", "Disdrometer"], size=12)

    for i in range(0, 2):
        ax[i].grid()
        ax[i].title.set_fontsize(18)
        ax[i].xaxis.label.set_fontsize(14)
        ax[i].yaxis.label.set_fontsize(14)
        ax[i].xaxis.set_major_locator(mdates.HourLocator(interval=2))
        ax[i].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        for item in ax[i].get_xticklabels() + ax[i].get_yticklabels():
            item.set_fontsize(12)

    ax[0].set_xticklabels("")
    # Left, Bottom, Width, Height
    ax[0].set_position([.06, .60, .88, .30])
    ax[1].set_position([.06, .24, .88, .30])
    ax[2].set_position([.03, .08, .94, .05])

    plt.savefig("figures/status.png", dpi=400)
    plt.show()

    ### Plot specific attenuation correction
    fig, ax = plt.subplots(6, 1, figsize=(18, 10))
    no_fit = np.where(ds_selection["flag"] == 2)[0]
    for i in range(2, 3):
        for indx_fit in no_fit:
            ax[i].fill_between(ds_selection.isel(time=[indx_fit]).time.data, -100, 100, color="magenta", alpha=.3)

    #### Axes 0: Radar reflectivity
    ds_categorize.Z_uncorrected.T.plot(ax=ax[0], cmap="pyart_HomeyerRainbow", vmin=-30, vmax=25, add_colorbar=False)

    ##### Axes 1: Corrected radar reflectivity
    ds_categorize.Z_radome_corrected.T.plot(ax=ax[1], cmap="pyart_HomeyerRainbow", vmin=-30, vmax=25, add_colorbar=False)

    ##### Axes 2: Ai
    ### Disdrometer
    yplot = np.where(ds_disdr.Ai == 0, np.nan, ds_disdr.Ai)
    hndl7 = ax[2].plot(ds_disdr.time, yplot, "-", color="cyan", label="Disdrometer", lw=2)
    ### Simulation
    yplot = ds_selection["Ai"].copy().to_numpy()
    yplot_median = np.where(yplot[:, 0] == 0, np.nan, yplot[:, 0])
    yplot_std = np.where(yplot[:, 1] == 0, np.nan, yplot[:, 1])
    hndl1 = ax[2].plot(ds_selection.time, yplot_median, '-', color='k', label="Ensemble median", lw=1.5)
    hndl2 = ax[2].fill_between(ds_selection.time, (yplot_median - yplot_std), (yplot_median + yplot_std), alpha=.9, color='gray', label="Ensemble SD")
    ax[2].fill_between(ds_selection.time, (yplot_median - (2 * yplot_std)), (yplot_median + (2 * yplot_std)), alpha=.3, color='gray')

    ### Radome correction
    ax_extra3 = ax[2].twinx()
    yplot = ds_categorize.radome_correction.rolling(time=5, center=True).mean().data
    hndl4 = ax_extra3.plot(ds_categorize.time, yplot, color="#ff7f00", label="Radome correction", lw=2)

    ##### Axes 3: Methods
    yplot = ds_selection.percentage.rolling(time=5, center=True).mean().data
    hndl5 = ax[3].plot(ds_selection.time, yplot, color="#377eb8", label="Profile", lw=2)
    ax_extra4 = ax[3].twinx()
    yplot = ds_selection.refl_diff_ml.rolling(time=5, center=True).mean().data
    hndl6 = ax_extra4.plot(ds_selection.time, yplot, color="#e41a1c", label="Reflectivity difference below melting layer", lw=2)

    # Lay-out
    ax[0].set(ylabel="Height (km)", xticklabels=[], ylim=(0, 12), xlabel="", xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])),
              yticks=[0, 2000, 4000, 6000, 8000, 10000, 12000], yticklabels=[0, 2, 4, 6, 8, 10, 12])
    ax[1].set(ylabel="Height (km)", xticklabels=[], ylim=(0, 12), xlabel="", xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])),
              yticks=[0, 2000, 4000, 6000, 8000, 10000, 12000], yticklabels=[0, 2, 4, 6, 8, 10, 12])
    ax[2].set(ylabel="Specific att. \n($dB$ $km^{-1}$)", xticklabels=[], ylim=(0, 4), xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])))
    ax_extra3.set(ylabel="Radome correction \n(dB)", xticklabels=[], ylim=(-4, 4), xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])), yticks=[-4, -2, 0, 2, 4])
    ax[3].set(ylabel="Percentage (%)", xlabel="Hour (UTC)", xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])), ylim=(0, 105), yticks=[0, 20, 40, 60, 80, 100])
    ax_extra4.set(ylabel="Difference ML\n(dB)", ylim=(0, 5.25), yticks=[0, 1, 2, 3, 4, 5], xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])))

    ax_extra3.yaxis.label.set_color("#ff7f00")
    ax[3].yaxis.label.set_color("#377eb8")
    ax_extra4.yaxis.label.set_color("#e41a1c")

    ax_extra3.title.set_fontsize(19)
    ax_extra3.xaxis.label.set_fontsize(16)
    ax_extra3.yaxis.label.set_fontsize(16)
    for item in ax_extra3.get_xticklabels() + ax_extra3.get_yticklabels():
        item.set_fontsize(14)

    ax_extra4.title.set_fontsize(19)
    ax_extra4.xaxis.label.set_fontsize(16)
    ax_extra4.yaxis.label.set_fontsize(16)
    for item in ax_extra4.get_xticklabels() + ax_extra4.get_yticklabels():
        item.set_fontsize(14)

    # Top
    cmap = "pyart_HomeyerRainbow"
    norm = mpl.colors.Normalize(vmin=-30, vmax=25)

    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax[4], orientation='vertical')
    cbar.set_label(label='Z (dBZ)', size=14)
    cbar.set_ticks(np.arange(-30, 21, 10), labels=np.arange(-30, 21, 10), size=12)
    # Middle
    cmap = "pyart_HomeyerRainbow"
    norm = mpl.colors.Normalize(vmin=-30, vmax=25)

    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax[5], orientation='vertical')
    cbar.set_label(label='Z corrected (dBZ)', size=14)
    cbar.set_ticks(np.arange(-30, 21, 10), labels=np.arange(-30, 21, 10), size=12)

    title_labels = ["(a) Radar reflectivity factor", "(b) Corrected radar reflectivity factor", "(c) Simulated specific attenuation", "(d) Attenuation correction methods"]
    for i in range(0, 4):
        ax[i].grid()
        ax[i].set_title(title_labels[i], fontsize=19, loc="left")
        ax[i].xaxis.label.set_fontsize(16)
        ax[i].yaxis.label.set_fontsize(16)
        ax[i].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax[i].xaxis.set_major_locator(mdates.HourLocator(interval=2))
        for item in ax[i].get_xticklabels() + ax[i].get_yticklabels():
            item.set_fontsize(14)

    ax[0].set_xticklabels("")
    ax[1].set_xticklabels("")
    ax[2].set_xticklabels("")
    leg1 = ax[2].legend(handles=hndl4 + hndl7 + hndl1 + [hndl2], labels=[l.get_label() for l in hndl4 + hndl7 + hndl1 + [hndl2]], ncols=4,
                        bbox_to_anchor=(.54, 1.1), loc="center left", fontsize=11, columnspacing=1)
    leg2 = ax[3].legend(handles=hndl5 + hndl6, labels=[l.get_label() for l in hndl5 + hndl6], ncols=4, bbox_to_anchor=(.68, 1.1), loc="center left", fontsize=11, columnspacing=1)

    for legendary in [leg1, leg2]:
        for line in legendary.get_lines():
            line.set_linewidth(4.0)

    # Left, Bottom, Width, Height
    ax[0].set_position([.06, .75, .88, .19])
    ax[1].set_position([.06, .52, .88, .19])
    ax[2].set_position([.06, .29, .88, .19])
    ax[3].set_position([.06, .06, .88, .19])
    ax[4].set_position([.95, .75, .0075, .19])
    ax[5].set_position([.95, .52, .0075, .19])

    ax[2].set_zorder(ax[2].get_zorder() + 1)
    ax[2].set_frame_on(False)

    plt.savefig("figures/methods.png", dpi=400)
    plt.show()

### End
