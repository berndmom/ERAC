# -*- coding: utf-8 -*-
"""
Created on Wed Oct 18 10:58:01 2023

@author: bernd
"""
### Load packages
import glob
import numpy as np

### These are all settings that can differ for each location.
# Parsivel filter settings
disdr = {"synop":   [51, 63],
         "num_par": 100,
         "truncation" : 0.4,            #mm
         "border":  False,
         "area":    [30*10**-3, 180*10**-3],
         "time_interval": 60,
         "length":  5,
         "gap":     2,  #3
         }

pytmatrix_ltable = glob.glob("data/pytmatrix_ltable/*.txt")[0]

### Drop size distribution parameter limits (default = [.1, -1, 100])
scatter_limit = [.1, -1, 100]   # D0, mu, Nw

### Weather station
## station height relative to radar field
hill = 26

## header names: 220526
weather_station = {"rel_hum_SMEAR":   ["HYY_META.RH168",  "HYY_META.RHTd",   "HYY_META.RH672", "HYY_META.RH1250"],
                   "temp_SMEAR":      ["HYY_META.Tmm168", "HYY_META.Tmm672", "HYY_META.T1250"],
                   "var_names":   {"RH168": "RH428", "RHTd": "RH610",  "RH672": "RH932", "RH1250": "RH151",
                                   "Tmm168": "T428", "Tmm672": "T932", "T1250": "T151"},
                   "altitude":  np.array([1.5, 16.8+hill, 35.0+hill, 67.2+hill, 125+hill]),
                   }

### Radar settings
radar = {"delta":   .568,
         "beam":    (.56*np.pi)/180,
         "width":   .5,
         "phi":     0,        # Parallel movement
         "theta":   (.0*np.pi)/180,
         }

D_parsi  = np.array([0.062,0.187,0.312,0.437,0.562,0.687,0.812,0.937,1.062,1.187,1.375,1.625,1.875,2.125,2.375,2.750,3.25,3.75,4.250,4.750,5.5,6.5,7.5,8.5,9.5,11, 13, 15, 17, 19, 21.5,24.5])
dD_parsi = np.array([0.125,0.125,0.125,0.125,0.125,0.125,0.125,0.125,0.125,0.125,0.250,0.250,0.250,0.250,0.250,0.50, 0.50,0.50,0.50, 0.50, 1.0,1.0,1.0,1.0,1.0,2.0,2.0,2.0,2.0,2.0,3.0, 3.0])

### End

