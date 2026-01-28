# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt

from scipy import stats

class Distributions(object): 
    """Scipy stats distributions used in the simulation model to pick D0, mu and Nw for climatology. 
       Add here additional statistical method to pick random variates from.
    """
    def __init__(self, a, loc, scale):
        self.a = float(a)
        self.loc = float(loc)
        self.scale = float(scale)
        
    def Uniform(self):
        return stats.uniform.rvs(loc=self.loc, scale=self.scale)
    
    def Normal(self):
        return stats.skewnorm.rvs(a=self.a, loc=self.loc, scale=self.scale)
    
    def Gamma(self):
        return stats.gamma.rvs(a=self.a, loc=self.loc, scale=self.scale)
    
class Distribution(Distributions):
    """Get random variates for the DSD parameters from statistical methods
    
    Attributes:    	
    	loc:	Shift the distribution
    	a:	    Shape parameter of the gamma function.
    	scale:	Scale parameter of the gamma distribution.
    	width:	Define the width of the distribution.
    """
   
    def __init__(self, distribution="uniform", a=1, loc=0, scale=1, width=1):
        self.a = float(a)
        self.loc = float(loc)
        self.scale = float(scale)
        self.distr = distribution
        
        Distributions(self.a, self.loc, self.scale)
    
    def __call__(self):
        return self.generate()
    
    def generate(self):
        """Generating random variates for the random distributions
        """
        if self.distr == "uniform":
            return Distributions.Uniform(self)
        elif self.distr == "normal":
            return Distributions.Normal(self)
        elif self.distr == "gamma":
            return Distributions.Gamma(self)
        else:
            return print("Chosen distribution not present in module")
        
    def plot_distributions(self, xaxis_min, xaxis_max):
        """Plot the distributions
        """
        xaxis_arr = np.arange(xaxis_min, xaxis_max, 0.01)

        if self.distr == "uniform":
            to_plot_pdf = stats.uniform.pdf(xaxis_arr, loc=self.loc, scale=self.scale)
            to_plot_cdf = stats.uniform.cdf(xaxis_arr, loc=self.loc, scale=self.scale)
        elif self.distr == "normal":
            to_plot_pdf = stats.skewnorm.pdf(xaxis_arr, a=self.a, loc=self.loc, scale=self.scale)
            to_plot_cdf = stats.skewnorm.cdf(xaxis_arr, a=self.a, loc=self.loc, scale=self.scale)
        elif self.distr == "gamma":
            to_plot = Distributions.Gamma(self)
        else:
            return print("Chosen distribution not present in module")
        
        fig, ax = plt.subplots(figsize=(16,8))
        plt.title(self.distr, fontsize=20)
        plt.plot(xaxis_arr, to_plot_pdf)
        plt.plot(xaxis_arr, to_plot_cdf)
        # ax.hist(to_plot, density=True, bins=100, histtype='stepfilled', alpha=0.2)
        ax.grid()
        plt.show()

### End
