# -*- coding: utf-8 -*-
"""
Created on Thu Oct  5 10:25:04 2023

@author: bernd
"""

# Load SMEAR II
import requests
import pandas as pd
from io import StringIO
from datetime import datetime, timedelta

class SMEARII(object): 
    def __init__(self, var, date):
        self.variable = var
        self.date = date
    
        self.default_api_location = "https://smear-backend-avaa-smear-prod.2.rahtiapp.fi/search/timeseries/csv"  #"https://smear-backend.rahtiapp.fi/search/timeseries/csv"
        self.default_pandas_options = {}
    
    def __call__(self):
        data = self.get_smearII()
        return data

    def get_from_smartsmear(self, arguments): 
        api_location=self.default_api_location
        options=self.default_pandas_options
        
        response = requests.get(api_location, params=arguments)
    
        if response.status_code != 200:
            raise ValueError("Error code from API, status:", response.status_code, "response text:", response.text)
    
        return pd.read_csv(StringIO(response.text), **options)
    
    def convert_time(self, frame):
        
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame[["Year" ,"Month", "Day", "Hour", "Minute", "Second"]]))
        frame.index.name = "time"
        frame.drop(["Year" ,"Month", "Day", "Hour", "Minute", "Second"], axis="columns", inplace=True)
    
    def converted_from_smartsmear(self, arguments, remove_tables=False):
        api_location=self.default_api_location
        options=self.default_pandas_options
    
        frame = self.get_from_smartsmear(arguments)#, api_location=api_location, options=options)
    
        self.convert_time(frame)
    
        if remove_tables:
            #removes the first part separated by "." , in theory there could be more but probably not in practice
            frame.columns = [".".join(x[1:]) for x in frame.columns.str.split(".")]
        return frame
    
    def get_smearII(self):
        for yy in range(self.date[0].year, self.date[1].year+1, 1):
            start   = (self.date[0] - timedelta(hours=3)).strftime('%Y-%m-%dT%H:%M:%S')
            end     = (self.date[1] + timedelta(hours=3)).strftime('%Y-%m-%dT%H:%M:%S')

            arguments = {
                "tablevariable":[self.variable],
                "quality":"ANY",
                #"from":"1997-01-01T00:00:00",
                #"to":"1997-12-21T23:59:00",
                "from":start,
                "to":end,
                "aggregation":"ARITHMETIC",
                "interval":1
            }
             
            #If you want a dataframe with time index:   
            df=self.converted_from_smartsmear(arguments, remove_tables=True)   
            #If you want it to be like the returned csv:    
            # df=get_from_smartsmear(arguments)
        return df

### End
