#!/mnt/data1/Tonga/python/anaconda3/bin/python
###
#Purpose:  This code is designed to read and navigate GOES-R/Himawari Netcdf4s
#Author: Jason M. Apke 
#Date: 9/11/2017
#Inputs:  a GOES-R netcdf file full path (string), 
#   cal- calibration preference string, RAW, BRIT, TEMP, or REF
#   nav- True/False navigate the file (default False)
#Requires: netcdf4, math, numpy libraries
#Outputs: An object containing the following:
#   data- nx x ny 2d numpy array with the calibrated image values
#   lat - nx x ny 2d latitude array (if nav == 1), else 0
#   lon - nx x ny 2d longitude array (if nav == 1), else 0
#   x/y - nx x ny 2d array of i/j values for navigation
#   x/y offset- offset value for converting x/y to mirror scan angles (in radians)
#   x/yscale- scale value for converting x/y to mirror scan angles
#   tvs - Time value string from satellite file (center scan time), in YYYYmmdd-HHMMSS format
#   timestart - Time value string from satellite file (start scan time), in YYYYmmdd-HHMMSS format
#   timeend - Time value string from satellite file (end scan time), in YYYYmmdd-HHMMSS format
#   pph - (navigation variable) point-perspective height
#   req - (navigation variable) semi-major axis (radius of earth at the equator)
#   rpol- (navigation variable) semi-minor axis (radius of earth at the pole)
#   lam0- (navigation variable) longitude of the satellite
#   H   - (navigation variable) satellite distance from Earth's center (pph+req)

from math import *
import netCDF4
import numpy as np
import datetime
import matplotlib.pyplot as plt
class geoObject(object):
    def __init__(self, yscale= -1.4e-05,yoffset=0.151865, xscale =1.4e-05, xoffset=-0.151865,lam0=((-75-137.)/2)):
        self.yscale = yscale
        self.xscale = xscale
        self.yoffset = yoffset
        self.xoffset = xoffset
        self.lam0 = radians(lam0)
        self.req = 6378137.
        self.rpol = 6356752.31414
        self.pph = 35786023.
        self.H = self.req+self.pph
    def define_array(self,ss=[0,1000,0,1000]):
        #update the xoffsets
        #new x and y time...
        ny = int(ss[3])+1-int(ss[2])
        nx = int(ss[1])+1-int(ss[0])
        self.y,self.x = np.meshgrid(np.arange(0,ny),np.arange(0,nx))
        #print("Updated offsets", int(ss[0])*self.yscale,self.yoffset, int(ss[2])*self.xscale,self.xoffset)
        self.yoffset = int(ss[2])*self.yscale+self.yoffset
        self.xoffset = int(ss[0])*self.xscale+self.xoffset
        #print("Updated offsets",self.yoffset,self.xoffset)
        self.y = np.transpose(self.y*self.yscale+self.yoffset)
        self.x = np.transpose(self.x*self.xscale+self.xoffset) #ready to navigate!
        self.xmin = self.x.min()*self.pph
        self.xmax = self.x.max()*self.pph
        self.ymin = self.y.min()*self.pph
        self.ymax = self.y.max()*self.pph
        #print("please work.. ", (self.y[0,0]-self.yoffset)/self.yscale,ss[0])
        #sys.exit()

class jma_goesread(object):
    def __init__(self,path,cal="RAW",nav=False,plx=0.,doss=False,ss=[0,2000,0,2000]):
        #check capitals
        if cal == "Raw" or cal=="raw":
            cal = "RAW"
        if cal == "Brit" or cal=="brit":
            cal = "BRIT"
        if cal == "Temp" or cal=="temp":
            cal = "TEMP"
        if cal == "Ref" or cal=="ref":
            cal = "REF"
        if cal != "RAW" and cal != "BRIT" and cal != "TEMP" and cal != "REF":
            print("Cal incorrectly set, use raw, brit, temp or ref, setting to raw")
            cal = "RAW"

        #path = '/mnt/grb/goes16/2018/2018_07_28_209/abi/L1b/RadM1/OR_ABI-L1b-RadM1-M3C02_G16_s20182092100279_e20182092100337_c20182092100369.nc'
        nc = netCDF4.Dataset(path)
        print(path)
        data = np.squeeze(nc.variables['Rad'][:])
        #plt.imshow(data)
        #plt.show()
        #sys.exit()
        x2 = np.squeeze(nc.variables['x'][:])
        y2 = np.squeeze(nc.variables['y'][:])
        xmin = x2[0]
        xmax = x2[len(x2)-1]
        ymax = y2[0]
        ymin = y2[len(y2)-1]
        xscale=nc.variables['x'].scale_factor
        xoffset=nc.variables['x'].add_offset
        yscale=nc.variables['y'].scale_factor
        yoffset=nc.variables['y'].add_offset
        x,y = np.meshgrid(x2,y2)
        x_us = (x-xoffset)/xscale
        y_us = (y-yoffset)/yscale

        if(doss):
            #plt.imshow(data)
            #plt.show()
            #sys.exit()
            data = data[ss[0]:ss[1],ss[2]:ss[3]]
            xoffset = x[ss[0],ss[2]]
            yoffset = y[ss[0],ss[2]]
            x = x[ss[0]:ss[1],ss[2]:ss[3]]
            y = y[ss[0]:ss[1],ss[2]:ss[3]]
            x_us = (x-xoffset)/xscale
            y_us = (y-yoffset)/yscale
            #adjust the x and y offset
        band_wavelength = nc.variables['band_wavelength'][:]
        band_id = nc.variables['band_id'][:]
        
        longname= nc.variables['goes_imager_projection'].long_name
        req= nc.variables['goes_imager_projection'].semi_major_axis
        rpol= nc.variables['goes_imager_projection'].semi_minor_axis
        pph= nc.variables['goes_imager_projection'].perspective_point_height
        lam0= nc.variables['goes_imager_projection'].longitude_of_projection_origin
        sts = nc.time_coverage_start
        ste = nc.time_coverage_end
        if cal != "RAW":
            fk1= nc.variables['planck_fk1'][:]
            fk2= nc.variables['planck_fk2'][:]
            bc1= nc.variables['planck_bc1'][:]
            bc2= nc.variables['planck_bc2'][:]
            kap1= nc.variables['kappa0'][:]
        time_var = nc.variables['t']
        dtime = netCDF4.num2date(time_var[:],time_var.units)
        tvs = dtime.strftime('%Y%m%d-%H%M%S')
        tvs_start = datetime.datetime.strptime(sts[:-len('.8Z')],'%Y-%m-%dT%H:%M:%S')
        tvs_end = datetime.datetime.strptime(ste[:-len('.8Z')],'%Y-%m-%dT%H:%M:%S')
        lam0= radians(lam0)
        nc.close()
        H = pph+req
        
        if cal=="RAW":
            self.data=data
        if cal=="REF":
            self.data=kap1*data
        if cal=="TEMP":
            datacal = (fk2/(np.log((fk1/data)+1.))-bc1)/bc2
            self.data=datacal
        if cal=="BRIT":
            datacal = (fk2/(np.log((fk1/data)+1.))-bc1)/bc2
            datacal2 = fk1/(exp(fk2/(bc1+(bc2*datacal)))-1)
            self.data=datacal2

        #self.data= data #datacal
        self.x = x
        self.xscale = xscale
        self.xoffset = xoffset
        self.y = y
        self.x_us = x_us
        self.y_us = y_us
        self.yscale = yscale
        self.yoffset = yoffset
        self.tvs=tvs
        self.timestart=tvs_start
        self.timeend=tvs_end
        self.pph=pph
        self.req=req
        self.rpol=rpol
        self.lam0=lam0
        self.H = H
        self.band_wavelength = band_wavelength[0]
        self.band_id = band_id[0]
        #image bounds
        self.xmin = pph*xmin
        self.xmax = pph*xmax
        self.ymin = pph*ymin
        self.ymax = pph*ymax
        if(nav):
            print("Navigating file...")
            self.jma_goesnav(parallax_height=plx) #fills lat/lon, separated so it can be run on subsets if needed
            print("...Done navigating")

    #Purpose: to navigate goes pixels, fills lat/lon from goes data objects, not recommended for large images
    #Input: geo- a GOESData object
    def jma_goesnav(self, parallax_height=0.):
        a = (np.sin(self.x))**2.+((np.cos(self.x))**2.)*((np.cos(self.y))**2.+((self.req+parallax_height)**2.)/((self.rpol+parallax_height)**2.)*(np.sin(self.y))**2.)
        b = -2.* self.H*np.cos(self.x)*np.cos(self.y)
        c = self.H**2. - (self.req+parallax_height)**2.
        rs = (-b - (b**2. - 4.*a*c)**(0.5))/(2.*a)
        sx = rs*np.cos(self.x)*np.cos(self.y)
        sy = -rs*np.sin(self.x)
        sz = rs*np.cos(self.x)*np.sin(self.y)
        lat = np.arctan(((self.req+parallax_height)**2.)/((self.rpol+parallax_height)**2.)*(sz/((self.H-sx)**2. +sy**2.)**0.5))
        lon = self.lam0 - np.arctan(sy/(self.H-sx))
        self.lat = np.degrees(lat)
        self.lon = np.degrees(lon)

