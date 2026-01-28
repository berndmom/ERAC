# -*- coding: utf-8 -*-
import numpy as np
import xarray as xr
from scipy import special
from scipy.integrate import trapz

class Simulate(object):
    """ Drop size distributions (DSDs) simulation
    
    Class for simulating the drop size distributions of rain observed by a disdrometer. The simulation
    consists of two parts, the first part picks true DSDs based on the DSD-parameters D0, mu and Nw 
    according to the climatology. The second part creates a subset of simulatons that can be observed 
    DSD's measurements by a disdrometer.  
    
    First, the class should be initialized. Any attributes (see below) can be passed as keyword 
    arguments to the constructor. For the simulation to work, five arguments need to be set. These are:
    the diameter classes (psd_D), the width of each class (psd_dD) and the three random distributions 
    for the DSD parameters (D0_distribution, mu_distribution, Nw_distribution)
    
    Attributes:
        intrinsic_number:	Total number of true values to simulate.
        simulation_number:		Total number of measured values to simulate.
        psd_D: 			An array of the drop diameter classes (bins) in mm. Should be the 
        			   middle of each class. E.g. the classes measurement by an instrument.
        psd_dD: 		An array of the width of the drop diameter classes in mm.         
        diameter_threshold:	Minimum observed drop diameter.
        time_interval:		Time interval between each measurement (s).
        sampling_area:		The area in which the droplets are counted in (m²). 
        			   E.g. the sampling area of the instrument where the measurement are 
        			   taken from.  
	drop_limit:		The minimum number drops that need to be present to make an DSD (#).        			
        dsd_length: 		The length of consecutive classes in a drop size distribution.
	dsd_gap:		The number of vacant classes to be present in between a seperate 
				   class and the consecutive class for the seperate class to be removed.
        D0_limit: 		Minimum limit for the median volume diameter (D0) values to be used
				   in the simulation (mm).
        mu_limit: 		Minimum limit for the parameter of gamma drop size distribution (mu) 
       			 	   values to be used in the simulation (-)     
        Zh_limit: 		Maximum and minimum limit for the reflectivity (Zh) values to be used 
     			   	   in the simulation (dBZ)            
        R_limit: 		Maximum and minimum limit for the rain rate (R) values to be used in 
     			   	   the simulation (mm hr⁻¹).       

        D0_distribution:	Set to a callable object to retrieve D0 values from a chosen random 
        			   distribution.
        mu_distribution:	Set to a callable object to retrieve mu values from a chosen random
        			   distribution.
        Nw_distribution:	Set to a callable object to retrieve Nw values from a chosen random
        			   distribution.
    """
    
    _attr_list = set(["intrinsic_number", "simulation_number", "diameter_threshold", "time_interval",
    		      "sampling_area", "drop_limit", "dsd_length", "dsd_gap", "D0_limit", "mu_limit", 
    		      "Zh_limit", "R_limit", "psd_D", "psd_dD", "D0_distribution", "mu_distribution", 
    		      "Nw_distribution"])
    
    def __init__(self, **kwargs):
        self.intrinsic_number = 1000	
        self.simulation_number = 10	
        self.time_interval = 60
        self.sampling_area = (27*10**-3) * (180*10**-3)
        self.drop_limit = 100
        self.diameter_threshold = 0.1
        self.dsd_length = 5
        self.dsd_gap = 2
        self.D0_limit = 0.1  
        self.mu_limit = -1  
        self.Zh_limit = [-20, 55]
        self.R_limit = [0.001, 300]
        self.psd_D = None 
        self.psd_dD = None 

        self.D0_distribution = None
        self.mu_distribution = None
        self.Nw_distribution = None
        
        for attr in self._attr_list:
            if attr in kwargs:
                self.__dict__[attr] = kwargs[attr] 
            
    def simulation(self):
        """Simulation of the "True" drop size distributions by picking random values for D0, mu, Nw (triplet). 
           Each triplet is checked whether the combination is reasonable based on the reflecitivity (Zh) and 
           the rain rate (R).        
        """

        if (self.D0_distribution is None) or (self.mu_distribution is None) or (self.Nw_distribution is None):
            return print('Set distributions for D0, mu and Nw')
        elif (self.psd_D is None) or (self.psd_dD is None):
            return print('Set an array for the diameter and diameter width')
        else:
            self.create_ds()

            self.check_intrinsic = 0
            # Count the number of realizations made
            while self.check_intrinsic != self.intrinsic_number:
                # Pick a triplet of the set random distribution
                self.D0 = self.D0_distribution()
                self.mu = self.mu_distribution()
                self.Nw = 10**self.Nw_distribution()

                # Check for reasonable combinations
                if self.D0>self.D0_limit and self.mu>self.mu_limit:
                    f_mu    = (6/(3.67**4)) * ((3.67+self.mu)**(self.mu+4)) / (special.gamma(self.mu+4))
                    N0      = self.Nw * f_mu * self.D0**(-self.mu)
                    L       = (3.67 + self.mu) / self.D0
                    ND      = N0 * (self.psd_D**self.mu) * np.exp(-L * self.psd_D)
                    # Dm      = trapz(self.psd_D**4 * ND, self.psd_D, self.psd_dD) / trapz(self.psd_D**3 * ND, self.psd_D, self.psd_dD)
                    
                    Rinp = (3.78*0.6*np.pi*10**-3) * trapz(self.psd_D**3.67 * ND, self.psd_D, self.psd_dD)
                    Zh = 10*np.log10(trapz(ND * self.psd_D**6, self.psd_D, self.psd_dD))
                    
                    if (Zh>self.Zh_limit[0]) and (Zh<=self.Zh_limit[1]) and (Rinp>self.R_limit[0]) and (Rinp<self.R_limit[1]):
                        self.simulate_subset(N0, L)

                        if self.check_simulation == self.simulation_number:
                            variables_values = [self.D0, self.mu, self.Nw, self.C]
                            for indx_key, key in enumerate(["D0", "mu", "Nw", "n_intrinsic_particles"]):
                                self.ds_simulation[key][self.check_intrinsic] = variables_values[indx_key]

                            self.check_intrinsic+=1
        return self.ds_simulation
                        
    def simulate_subset(self, N0, L):
        """ Simulation of the subset.
        Simulation is based on a two-step procedure
        1. Calculate number of observed raindrops. Pick the number from a 
           Poison distribution given expected number drop concentration, Nt and 
           the sampling volume Vs.
        2. Pick raindrop diameters from a gamma pdf, note this a pdf and 
           not a DSD, defined by mu and L. We assume that the sampling volume is 
           the same for all raindrops. This is not true, but should not make 
           a large difference
        """

        bins = np.insert(self.psd_D+(self.psd_dD/2), 0, 0)
               
        # Calculate the total number concentration m⁻³ * m*s⁻¹ (Nt)
        Ntv = 3.78  * N0 * (L**(-(self.mu+1.67))) * special.gamma(self.mu+1.67) 

        # Calculate the observed number of drops for a given sampling volume 
        self.C = np.round(Ntv * self.time_interval * self.sampling_area)

        self.check_simulation = 0
        check_infinity = 0
        check_subset = True
        if self.C > self.drop_limit:
            # Count the number of realizations made
            while check_subset:
                # Generating total drop count
                Ct = np.random.poisson(lam=self.C)

                # Picking random diameters for Ct raindrops
                n           = np.random.gamma(self.mu + 1.67, 1 / L, (Ct))
                nc          = self.histc(n, bins)				# bin the sampled number of drops for given diameters
                psd_D_trun  = self.psd_D[self.psd_D>self.diameter_threshold]	# psd_D truncated based on set threshold
                psd_dD_trun = self.psd_dD[self.psd_D>self.diameter_threshold]	# psd_dD truncated based on set threshold
                nc_thres    = nc[self.psd_D>self.diameter_threshold]
                nc_thres, check_gap = self.filter_gaps(nc_thres)

                # Filter based on the number of drops and the gaps
                if np.sum(nc_thres) > self.drop_limit and check_gap:
                    Vs = 3.78 * (psd_D_trun**0.67) * self.time_interval * self.sampling_area * psd_dD_trun
                    ND_meas = nc_thres / Vs					# measured DSD after the left side truncation
                    # Calculate the moments of the observed DSD
                    M3 = trapz(ND_meas * (psd_D_trun**3), psd_D_trun, psd_dD_trun)
                    M4 = trapz(ND_meas * (psd_D_trun**4), psd_D_trun, psd_dD_trun)
                    # Calculate the measured drop parameters
                    Dm_meas      = M4 / M3
                    sigma_meas   = np.sqrt(trapz((psd_D_trun-Dm_meas)**2 * ((psd_D_trun**3) * ND_meas), psd_D_trun, psd_dD_trun) / M3)
                    mu_meas      = (Dm_meas**2 / sigma_meas**2) - 4
                    D0_meas      = ((3.67 + mu_meas) / (4 + mu_meas)) * Dm_meas
                    Nw_meas      = ((3.67)**4 / 6) * (M3 / D0_meas**4)

                    variables_values = [D0_meas, mu_meas, Nw_meas, np.sum(nc_thres)]
                    for indx_key, key in enumerate(["D0_sim", "mu_sim", "Nw_sim", "n_simulated_particles"]):
                        self.ds_simulation[key][self.check_intrinsic, self.check_simulation] = variables_values[indx_key]

                    self.check_simulation += 1
                check_infinity += 1

                if self.check_simulation == self.simulation_number:
                    check_subset = False
                elif (check_infinity == 1000) and (self.check_simulation == 0):
                    check_subset = False

    def histc(self, x, bins):
        """Histocounts function in python to replace histc function in matlab
        """
        map_to_bins = np.digitize(x, bins)	# Get indices of the bins to which each value in input array belongs
        res = np.zeros(bins.shape[0]-1)
        for el in map_to_bins:
            if el != 0 or el > 32:
                res[el-1] += 1	# Increment appropriate bin
        return res
    
    def filter_gaps(self, data):       
        """Filter the gaps in the DSD for the simulated subset 
        """

        indx_values = np.where(data > 0)[0]

        if indx_values.shape[0] >= self.dsd_length:
            ### Check continuity
            count_continuity = 0
            continuity_range = []

            for count, indx_streak in enumerate(np.diff(indx_values)):
                if count_continuity == 4:
                    continue
                elif indx_streak == 1:
                    continuity_diff = indx_values[count + 1] - indx_values[count]
                    if continuity_diff == 1:
                        count_continuity += 1
                        continuity_range += [count, count + 1]
                elif count_continuity < 4:
                    count_continuity = 0
                    continuity_range = []

            if count_continuity >= 4:
                ### Check gap
                check_gap = True
                continuity_left = indx_values[:continuity_range[0]][::-1]
                continuity_right = indx_values[continuity_range[-1] + 1:]

                for j in continuity_left:
                    if (indx_values[continuity_range[0]] - j) > self.dsd_gap:
                        data[:indx_values[continuity_range[0]]] = 0
                    else:
                        continuity_range[0] = continuity_range[0] - 1

                for j in continuity_right:
                    if j - (indx_values[continuity_range[-1]]) > self.dsd_gap:
                        data[indx_values[continuity_range[-1]] + 1:] = 0
                    else:
                        continuity_range[-1] = continuity_range[-1] + 1

            else:
                check_gap = False
        else:
            check_gap = False
        return data, check_gap
    
    def write2netcdf(self, path):
        """Write the simulated data to netcdf file
        """

        self.ds_simulation.to_netcdf(path)
                
    def create_ds(self):
        """Create a data dictionary to store the data
        """
        dict2xr = {"intrinsic":  {"dims": "intrinsic", "data": np.arange(0, self.intrinsic_number), "attrs": {"units": "#"}},
                   "simulation": {"dims": "simulation", "data": np.arange(0, self.simulation_number), "attrs": {"units": "#"}},

                   "n_intrinsic_particles": {"dims": "intrinsic", "data": np.empty(self.intrinsic_number), "attrs": {"units": "#", "long_name": "Number of intrinsic droplets"}},
                   "n_simulated_particles": {"dims": ("intrinsic", "simulation"), "data": np.empty((self.intrinsic_number, self.simulation_number)),
                                             "attrs": {"units": "#", "long_name": "Number of simulated droplets"}},

                   "D0": {"dims": "intrinsic", "data": np.empty(self.intrinsic_number), "attrs": {"units": "mm", "long_name": "Median volume diameter"}},
                   "mu": {"dims": "intrinsic", "data": np.empty(self.intrinsic_number), "attrs": {"units": "-", "long_name": "Parameter of gamma DSD"}},
                   "Nw": {"dims": "intrinsic", "data": np.empty(self.intrinsic_number), "attrs": {"units": "1/(mm*mm3)", "long_name": "intercept parameter of gamma DSD"}},

                   "D0_sim": {"dims": ("intrinsic", "simulation"), "data": np.empty((self.intrinsic_number, self.simulation_number)),
                              "attrs": {"units": "mm", "long_name": "Median volume diameter"}},
                   "mu_sim": {"dims": ("intrinsic", "simulation"), "data": np.empty((self.intrinsic_number, self.simulation_number)),
                              "attrs": {"units": "-", "long_name": "Parameter of gamma DSD"}},
                   "Nw_sim": {"dims": ("intrinsic", "simulation"), "data": np.empty((self.intrinsic_number, self.simulation_number)),
                              "attrs": {"units": "1/(mm*mm3)", "long_name": "intercept parameter of gamma DSD"}},
                   }
        self.ds_simulation = xr.Dataset.from_dict(dict2xr)

### End
