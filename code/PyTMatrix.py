# -*- coding: utf-8 -*-
"""
Created on Thu Jul 13 14:05:48 2023

@author: bernd
"""

import numpy as np
import xarray as xr
import scipy.integrate as integrate
from pytmatrix.tmatrix import Scatterer
from pytmatrix.psd import GammaPSD, PSDIntegrator
from pytmatrix import orientation, radar, refractive, tmatrix_aux, scatter

class radar_variables(object):
    """PyTMatrix + mean Doppler velocity calculations
    
    Attributes:
    	file: 		File path to the stored look-up table.
    	indx:		Number of times to run the scatterer for new triplets.
    	D0:		Input D0.
    	mu:		Input mu.
    	Nw:		Input Nw.
    	limits:		Filter the D0, mu and Nw based on minimum limits.
    	wavelength:	The wavelength used in the scatterer. E.g. 'W', 'C', 'Ka', ...
    	geometry:	The geometry used in the scatterer. E.g. 'horizontal' or 'vertical'.
    			Horizontal geometry: reflectivity in dB and dBZ (Zh/Zh_dBZ), mean Doppler velocity (mdv),
    			rainfall rate (R) and specific attenuation (Ai). 
    			Vertical geometry: reflectivity in dB and dBZ (Zh/Zh_dBZ), mean Doppler velocity (mdv),
    			(Zdr) and specific reflectivity (Kdp)
    """
    
    def __init__(self, file, limits=[.1, -1, 100]):
        self.file = file
        self.dsd_limits = limits
        self.wavelength = "W"
        self.geometry = "vertical"        
                
    def prep_scatter(self, data, indx_name):
        self.data = data.where((data.D0 >= self.dsd_limits[0]) & (data.mu >= self.dsd_limits[1]) & (data.Nw >= self.dsd_limits[2]), drop=True)

        if self.geometry == 'horiz' or self.geometry == 'horizontal':
            self.parameters = ["Zh", "R", "Zdr", "Kdp"]
        elif self.geometry == 'vert' or self.geometry == 'vertical':
            self.parameters = ["Zh", "mdv", "R", "Ai"]

        for var_name in self.parameters:
            self.data[var_name] = ([indx_name], np.zeros(self.data[indx_name].size))

        if self.wavelength == 'W' or self.wavelength == 'w':
            tmatrix_wl = tmatrix_aux.wl_W
        elif self.wavelength == 'C' or self.wavelength == 'c':
            tmatrix_wl = tmatrix_aux.wl_C
        else:
            return print('No wavelength given')
            
        if self.geometry == 'horiz' or self.geometry == 'horizontal':
            tmatrix_geom_back = tmatrix_aux.geom_horiz_back,
            tmatrix_geom_forw = tmatrix_aux.geom_horiz_forw,
        elif self.geometry == 'vert' or self.geometry == 'vertical':
            tmatrix_geom_back = tmatrix_aux.geom_vert_back,
            tmatrix_geom_forw = tmatrix_aux.geom_vert_forw,
        else:
            return print('No geometry given')   
            
        print('Wavelength: ' , self.wavelength, '; Geometry: ', self.geometry)#, '\n File: ', self.file)

        for self.indx_time in range(self.data[indx_name].size):
            self.calc_scatter(tmatrix_wl, tmatrix_geom_back, tmatrix_geom_forw, self.data[["D0", "mu", "Nw"]].to_array()[:, self.indx_time])
        
        self.data["Zh_dBZ"] = ([indx_name], 10 * np.log10(self.data["Zh"].data/1))
        if "Zdr" in list(self.data.keys()):
            self.data["Zdr_dB"] = ([indx_name], 10 * np.log10(self.data["Zdr"].data/1))

        print('Finished scatterer')
        return self.data
                
    def calc_scatter(self, tmatrix_wl, tmatrix_geom_back, tmatrix_geom_forw, dsd_param):
        """ Scatterer class in pytmatrix
	    For more information refer to pytmatrix
        """

        scatterer = Scatterer(
            wavelength=tmatrix_wl, m=refractive.m_w_10C[tmatrix_wl]
        )
        scatterer.psd_integrator = PSDIntegrator()
        scatterer.psd_integrator.axis_ratio_func = (
            lambda D: 1.0 / tmatrix_aux.dsr_thurai_2007(D)
        )
        scatterer.psd_integrator.D_max = (
            2.5 * dsd_param[0].data
        )  # maximum diameter used for DSD integration
    
        # defining raindrop orientations 0 elevation angle and 7 deg std of the canting angle distributions
        scatterer.or_pdf = orientation.gaussian_pdf(7.0)
        scatterer.orient = orientation.orient_averaged_fixed
    
        scatterer.psd_integrator.geometries = (
            tmatrix_geom_back,
            tmatrix_geom_forw,
        )
        
        # Use look up table or calculate the initial look up table
        scatterer.psd_integrator.load_scatter_table(fn=self.file)
        
        # here you input the DSD parameters
        scatterer.psd = GammaPSD(D0=dsd_param[0].data, Nw=dsd_param[2].data, mu=dsd_param[1].data)

        # defining the scattering geometry, for reflectivity computation it should be backscattering          
        if self.geometry == 'horiz' or self.geometry == 'horizontal':
            scatterer.set_geometry(tmatrix_geom_back[0])
            self.data["Zh"][self.indx_time] = radar.refl(scatterer)
            self.data["zdr"][self.indx_time] = radar.Zdr(scatterer)
            scatterer.set_geometry(tmatrix_geom_forw[0])
            self.data["kdp"][self.indx_time] = radar.Kdp(scatterer)
        elif self.geometry == 'vert' or self.geometry == 'vertical':
            scatterer.set_geometry(tmatrix_geom_back[0])              
            self.data["mdv"][self.indx_time] = self.radar_mdv(scatterer, True, 90)
            self.data["Zh"][self.indx_time] = radar.refl(scatterer)
            scatterer.set_geometry(tmatrix_geom_forw[0])
            self.data["Ai"][self.indx_time] = radar.Ai(scatterer)

        def func(d):
            v = np.abs(9.65-10.3*np.exp(-0.6*d))
            int_part = d**3 * v * scatterer.psd(d) 
            return int_part
    
        int_rain = integrate.quad(func, 0, scatterer.psd_integrator.D_max)
        self.data["R"][self.indx_time] = 0.6 * np.pi * 10**-3 * int_rain[0]

    def radar_mdv(self, scatterer_mdv, h_pol, el):
        """Mean Doppler velocity
	   Added mean Doppler velocity calculations using the pytmatrix Scatterer. 
        """

        Z_mdv = {}
        Z_table = scatterer_mdv.psd_integrator.__dict__['_Z_table'] 
        psd_D = scatterer_mdv.psd_integrator.__dict__['_psd_D']
        psd_w = scatterer_mdv.psd(psd_D)
        geometry = scatterer_mdv.get_geometry()
        V_atlas = np.abs(9.65-10.3*np.exp(-0.6*psd_D))
        
        for geom in scatterer_mdv.psd_integrator.__dict__['geometries']:
            Z_geom = Z_table[geom]
            if h_pol:
                D_xsect = 2 * np.pi * (Z_geom[0,0,:] - Z_geom[0,1,:] - Z_geom[1,0,:] + Z_geom[1,1,:]) # radar xsect
            else:
                D_xsect = 2 * np.pi * (Z_geom[0,0,:] + Z_geom[0,1,:] + Z_geom[1,0,:] + Z_geom[1,1,:]) # radar xsect

            Z_mdv[geom] = -(integrate.trapz(V_atlas * np.sin(el * np.pi / 180.) * D_xsect * psd_w, psd_D) / integrate.trapz(D_xsect * psd_w, psd_D))       
        return Z_mdv[geometry]

### End
