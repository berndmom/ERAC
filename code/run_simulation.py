# -*- coding: utf-8 -*-

import numpy as np
import xarray as xr

from simulation.DSD_simulations import Simulate
from simulation.DSD_simulation_distributions import Distribution
from simulation.select_sims import select_simulations

### Parsivel class mid-values (D) and class width (dD)
D = np.array([0.062,0.187,0.312,0.437,0.562,0.687,0.812,0.937,1.062,1.187,1.375,1.625,1.875,2.125,2.375,2.750,3.25,3.75,4.250,4.750,5.5,6.5,7.5,8.5,9.5,11,13,15,17,19,21.5,24.5])
dD = np.array([0.125,0.125,0.125,0.125,0.125,0.125,0.125,0.125,0.125,0.125,0.250,0.250,0.250,0.250,0.250,0.50,0.50,0.50,0.50,0.50,1.0,1.0,1.0,1.0,1.0,2.0,2.0,2.0,2.0,2.0,3.0,3.0])

### Distribution parameters for (loc = mean, scale = std)
# D0 - Normal
a_D0, loc_D0, scale_D0 = 9.63 /2, 0.71 - .2, 0.40 *2
# 9.633021993397392, 0.7145015220232251, 0.3955680152189961 # /w limit D0
# 2.155410159636529, 0.6502770668763813, 0.4257858020333797 # /wo limit D0
# mu - Normal
a_mu, loc_mu, scale_mu = 14.51, -0.74, 10.33 *2
# 14.512885312078286, -0.7435274960484182, 10.333553749455739 /w limit D0
# 15.870939637384344, -0.7496576081469465, 11.437760077737627 /wo limit D0
# Nw - Uniform
loc_Nw, scale_Nw = 2, 3

### Call class
simulate = Simulate(psd_D=D, psd_dD=dD)		# set classes
# Set distributions for D0, mu and Nw
simulate.D0_distribution = Distribution(distribution='normal', a=a_D0, loc=loc_D0, scale=scale_D0)
simulate.mu_distribution = Distribution(distribution='normal', a=a_mu, loc=loc_mu, scale=scale_mu)
simulate.Nw_distribution = Distribution(distribution='uniform', loc=loc_Nw, scale=scale_Nw)

simulate.intrinsic_number = 10**5		# change number of simulation
simulate.diameter_threshold = .4		# set threshold for minimum observed diameter.

### Show how distribution would look like
# simulate.mu_distribution.plot_distributions(-2, 60)
### Run simulation
# data_sim = simulate.simulation()
# print(data_sim)
### Write to .nc file (netcdf)
# path_save_simulations = "data/sim_dsd/simulated_dsd_10e4.nc"
# simulate.write2netcdf(path_save_simulations)

# Select intrinsic dsd's based on disdrometer observations
# path_to_made_simulations = ["Data/sim_dsd/simulated_DSD_10e6_1.nc", "Data/sim_dsd/simulated_DSD_10e6_2.nc", "Data/sim_dsd/simulated_DSD_10e6_3.nc", "Data/sim_dsd/simulated_DSD_10e6_4.nc"] #["simulated_DSD_10e3.nc"]
path2simulations = "data/sim_dsd/"
path2disdr = "data/220526_disdr_evap_dsd.nc"
# path2disdr = "data/230729_disdr_evap_dsd.nc"

# ds_disdr = xr.open_dataset(path2disdr)
# import matplotlib.pyplot as plt
# fig, ax = plt.subplots(figsize=(16,8))
# ds_disdr.Zh_dBZ.plot(ax=ax)
# plt.show()
# print(a)

# Select simulation based on observed drop size distribution
selection = select_simulations(path2simulations, path2disdr, next_day=False) # True for two days
selected_simulations = selection()
print(a)


### Quick overview
# ds_sims = xr.open_dataset("data/selected_simulations_new.nc")
ds_sims = xr.open_dataset("data/220526_selected_simulations.nc").sel(time=slice("2022-05-26 11:00:00", "2022-05-26 11:59:59"))
# ds_sims = xr.open_dataset("data/230729/230729_selected_simulations.nc")

# print(ds_sims)
print(ds_disdr)
binny = []
for ind_time in range(0,ds_disdr.time.size):
    binny += [np.where(ds_disdr.n_concentration_filtered.isel(time=ind_time)>0)[0].size]

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(16,8))
plt.plot(ds_disdr.time, binny)
plt.show()
print(a)

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(16,8))
# ds_sims.Zh_dBZ[:,0].plot(ax=ax, color="blue")
# ds_disdr.Zh_dBZ.plot(ax=ax, color="red")
# plt.plot(ds_sims.time, ds_disdr.Zh_dBZ.data - ds_sims.Zh_dBZ[:,0], color='blue')
# plt.plot(ds_sims.time, ds_disdr.Zh_dBZ.data - ds_sims.Zh_dBZ[:,2], color='red')
ds_sims.D0[:,0].plot(ax=ax, color='blue')
ds_disdr.D0.plot(ax=ax, color='red')
plt.show()


print(a)
storing = []
for i in range(ds_sims.time.size):
    rt = ds_sims.isel(time=i).intrinsic_selection.to_numpy()
    storing += [np.where(rt>0)[0].size]
print(ds_sims)
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(16,8))
# plt.plot(ds_sims.time, storing)
# plt.plot(ds_sims.time, ds_sims.R.data[:,1])
# plt.plot(ds_sims.time, ds_sims.Acc_precip.data[:,1])
plt.plot(ds_sims.time, ds_sims.Acc_precip.data[:,0], "k")
plt.plot(ds_sims.time, ds_sims.Acc_precip.data[:,0]-ds_sims.Acc_precip.data[:,1], "blue")
plt.plot(ds_sims.time, ds_sims.Acc_precip.data[:,0]+ds_sims.Acc_precip.data[:,1], "red")
plt.show()

### End
