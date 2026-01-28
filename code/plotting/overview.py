# -*- coding: utf-8 -*-
"""
Created on Thu Oct 19 11:25:08 2023

@author: bernd
"""
import numpy as np
import pandas as pd
import xarray as xr
import datetime as dt
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pyart

#####! Plot overview of event !#####
def plot_overview(ds_categorize, ds_pluvio, ds_disdr, ds_selection, date):
    ### Correct Pluvio timeseries
    ds_pluvio = ds_pluvio.sel(time=slice(date[0], date[1] + dt.timedelta(minutes=5))).shift(time=-5)
    ds_pluvio = ds_pluvio.sel(time=slice(date[0], date[1]))

    fig, ax = plt.subplots(5, 1, figsize=(18, 10))
    no_fit = np.where(ds_selection["flag"] == 2)[0]
    for i in range(1, 3):
        for indx_fit in no_fit:
            ax[i].fill_between(ds_selection.isel(time=[indx_fit]).time.data, -100, 100, color="magenta", alpha=.3)

    ##### Axes 0: Radar reflectivity
    ds_categorize.Z_uncorrected.T.plot(ax=ax[0], cmap="pyart_HomeyerRainbow", vmin=-30, vmax=25, add_colorbar=False)

    ##### Axes 1: Reflectivity
    ### Disdrometer
    yplot = np.where(ds_disdr.Zh_dBZ==0, np.nan, ds_disdr.Zh_dBZ)
    ax[1].plot(ds_disdr.time, yplot, "-", color="cyan", label="Disdrometer", lw=1.5)
    ### Radar
    time_shift = time_lag([ds_categorize.sel(time=ds_disdr.time, method="nearest").Z[:, 2], yplot])
    ax[1].plot(ds_categorize.time, ds_categorize.Z_uncorrected[:, 2].shift(time=time_shift), color="#ff7f00", label="Radar", lw=1.5)
    ### Simulation
    yplot           = ds_selection["Zh_dBZ"].copy().to_numpy()
    yplot_median_Zh = np.where(yplot[:,0]==0, np.nan, yplot[:,0])
    yplot_std_Zh    = np.where(yplot[:,1]==0, np.nan, yplot[:,1])

    ax[1].plot(ds_selection.time, yplot_median_Zh, '-', color='k', label="Ensemble median", lw=1.5)
    ax[1].fill_between(ds_selection.time, (yplot_median_Zh - yplot_std_Zh), (yplot_median_Zh + yplot_std_Zh), alpha=.9, color='gray', label="Ensemble SD")
    ax[1].fill_between(ds_selection.time, (yplot_median_Zh - (2 * yplot_std_Zh)), (yplot_median_Zh + (2 * yplot_std_Zh)), alpha=.3, color='gray')

    ##### Axes 2: Disdrometer rainfall or acc. precip.
    ### Rainfall rate
    ### Pluvio
    hndl4 = ax[2].plot(ds_pluvio.time, ds_pluvio.bucket_accu_NRT, '-',color="#4daf4a", label="Pluvio", lw=1.5)
    ### Disdrometer
    yplot = np.where(ds_disdr.R == 0, np.nan, ds_disdr.R)
    hndl1 = ax[2].plot(ds_disdr.time, yplot, "-", color="cyan", label="Disdrometer", lw=1.5)
    ### Simulation
    yplot = ds_selection["R"].copy().to_numpy()
    yplot_median = np.where(yplot[:, 0] == 0, np.nan, yplot[:, 0])
    yplot_std = np.where(yplot[:, 1] == 0, np.nan, yplot[:, 1])
    hndl2 = ax[2].plot(ds_selection.time, yplot_median, '-', color='black', label="Ensemble median", lw=1.5)
    hndl3 = ax[2].fill_between(ds_selection.time, (yplot_median - yplot_std), (yplot_median + yplot_std), alpha=.9, color='gray', label="Ensemble SD")
    ax[2].fill_between(ds_selection.time, (yplot_median - (2 * yplot_std)), (yplot_median + (2 * yplot_std)), alpha=.3, color='gray')

    ### Accumulated precipitation
    ax_extra4 = ax[2].twinx()
    ### Simulation
    yplot        = ds_selection["Acc_precip"].copy().to_numpy()
    yplot_mean = np.where(yplot[:, 2] == 0, np.nan, yplot[:, 2])
    # yplot_std    = np.where(yplot[:, 1] == 0, np.nan, yplot[:, 1])
    ax_extra4.plot(ds_selection.time, yplot_mean, color='k', lw=1.5)  # label="Ensemble median")
    ax_extra4.fill_between(ds_selection.time, (yplot_mean - yplot[:, 1]), (yplot_mean + yplot[:, 1]), alpha=.75, color='red')
    ax_extra4.fill_between(ds_selection.time, (yplot_mean - (2 * yplot[:, 1])), (yplot_mean + (2 * yplot[:, 1])), alpha=.25, color='red')
    ### Pluvio
    ax_extra4.plot(ds_pluvio.time, np.nancumsum(ds_pluvio.bucket_accu_NRT)/60, "--", color="#4daf4a", lw=1.5)
    ### Disdrometer
    yplot = np.nancumsum(np.where(ds_disdr.R == 0, np.nan, ds_disdr.R) / 60)
    ax_extra4.plot(ds_disdr.time, yplot, "--", color="cyan", label="Disdrometer", lw=1.5)

    ### Inset axes (Reflectivity)
    axinset = ax[1].inset_axes([.2, .11, .35, .35], xlim=(dt.datetime(2022, 5, 26, 9, 00), dt.datetime(2022, 5, 26, 10, 30)), ylim=(15, 19))
    ### Disdrometer
    yplot = np.where(ds_disdr.Zh_dBZ == 0, np.nan, ds_disdr.Zh_dBZ)
    axinset.plot(ds_disdr.time, yplot, "-", color="cyan", label="Disdrometer", lw=1.5)
    ### Radar
    time_shift = time_lag([ds_categorize.sel(time=ds_disdr.time, method="nearest").Z[:, 2], yplot])
    axinset.plot(ds_categorize.time, ds_categorize.Z_uncorrected[:, 2].shift(time=time_shift), color="#ff7f00", label="Radar", lw=1.5)  # (153m)
    ### Simulation
    axinset.plot(ds_selection.time, yplot_median_Zh, '-', color='k', label="Ensemble median", lw=1.5)
    axinset.fill_between(ds_selection.time, (yplot_median_Zh - yplot_std_Zh), (yplot_median_Zh + yplot_std_Zh), alpha=.9, color='gray', label="Ensemble SD")
    axinset.fill_between(ds_selection.time, (yplot_median_Zh - (2 * yplot_std_Zh)), (yplot_median_Zh + (2 * yplot_std_Zh)), alpha=.3, color='gray')

    axinset.grid()
    axinset.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axinset.xaxis.set_major_locator(mdates.MinuteLocator(interval=30))

    for item in axinset.get_xticklabels() + axinset.get_yticklabels():
        item.set_fontsize(12)
    ax[1].indicate_inset_zoom(axinset, edgecolor="black", linewidth=2) #"""

    ax[0].set(ylabel="Height (km)", xticklabels=[], ylim=(0, 12), xlabel="", xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])),
              yticks=[0, 2000, 4000, 6000, 8000, 10000, 12000], yticklabels=[0, 2, 4, 6, 8, 10, 12])
    ax[1].set(ylabel="Zh (dBZ)", xticklabels=[], xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])), ylim=(-5, 30)) # 25, 30
    ax[2].set(ylabel="Rainfall rate \n($mm$ $hr^{-1}$)", xlabel="Hour (UTC)", xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])), ylim=(0, 8)) # 3,8

    ax_extra4.set(ylabel="Accumulated precipitation \n(mm)", xlim=(pd.to_datetime(date[0]), pd.to_datetime(date[1])),
                  yticks=[0, 2.5, 5, 7.5, 10, 12.5, 15], yticklabels=[0, 2.5, 5, 7.5, 10, 12.5, 15], ylim=(0, 15))

    cmap = "pyart_HomeyerRainbow"
    norm = mpl.colors.Normalize(vmin=-30, vmax=25)

    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax[3], orientation='vertical')
    cbar.set_label(label='Zh (dBZ)', size=16)
    cbar.set_ticks(np.arange(-30, 21, 10), labels=np.arange(-30, 21, 10), size=14)

    title_labels = ["(a) Radar reflectivity factor", "(b) Radar reflectivity factor at $3^{rd}$ range gate", "(c) Rainfall rate and accumulated precipitation"]

    for i in range(0, 3):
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
    ax_extra4.xaxis.label.set_fontsize(16)
    ax_extra4.yaxis.label.set_fontsize(16)
    for item in ax_extra4.get_xticklabels() + ax_extra4.get_yticklabels():
        item.set_fontsize(14)

    order = [1, 0, 2, 3]
    handles, labels = ax[1].get_legend_handles_labels()
    leg4 = ax[1].legend([handles[idx] for idx in order], [labels[idx] for idx in order], bbox_to_anchor=(.54, 1.08), loc="center left", ncols=4, fontsize=13, columnspacing=1)
    leg5 = ax[2].legend(handles=hndl4 + hndl1 + hndl2 + [hndl3], labels=[l.get_label() for l in hndl4 + hndl1 + hndl2 + [hndl3]],
                        ncols=4, bbox_to_anchor=(.54, 1.1), loc="center left", fontsize=13, columnspacing=1)

    for legendary in [leg4, leg5]:
        for line in legendary.get_lines():
            line.set_linewidth(4.0)

    # Add the patch to the Axes
    rect = mpl.patches.Rectangle((0, 0), 10, 10, facecolor='red')
    ax[4].add_patch(rect)
    ax[4].set_axis_off()

    # Left, Bottom, Width, Height
    ax[0].set_position([.06, .68, .88, .26])
    ax[1].set_position([.06, .37, .88, .26])
    ax[2].set_position([.06, .06, .88, .26])
    ax[3].set_position([.95, .68, .0075, .26])
    ax[4].set_position([.852, .34, .01, .0142])

    total_acc = np.nancumsum(ds_pluvio.bucket_accu_NRT)[-1]/60
    ax[2].text(dt.datetime(2022, 5, 26, 17, 00), 2.68, "Total precipitation: " + str(np.round(total_acc, decimals=1)) + " mm", fontsize="15",
               bbox=dict(facecolor="white", edgecolor="#999999"))

    plt.savefig("figures/overview.png", dpi=400)
    plt.show()

def time_lag(data_lag):
    time_shift = 0
    data_corr_max = 0

    for i in np.arange(-10, 10):
        radar_shift = data_lag[0].shift(time=i)
        disdr_shift = data_lag[1][~np.isnan(radar_shift.values)]
        radar_shift = radar_shift[~np.isnan(radar_shift.values)]
        radar_shift = radar_shift[~np.isnan(disdr_shift)]
        disdr_shift = disdr_shift[~np.isnan(disdr_shift)]

        data_corr = np.corrcoef(radar_shift, disdr_shift)
        if data_corr[0, 1] > data_corr_max:
            data_corr_max = data_corr[0, 1]
            time_shift = i
    return time_shift

### End
