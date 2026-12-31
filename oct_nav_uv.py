from math import *
import numpy as np
import time
from jma_array_binterp import *

#from haversine_distance import *
#GOES Projection functions, with parallax correction capability
def geo_ij2xy(iarr,jarr, x1,y1,dx,dy):
    x = iarr*dx+x1
    y = jarr*dy+y1
    return x,y
def geo_xy2ij(x,y,x1,y1,dx,dy):
    i = (x-x1)/dx
    j = (y-y1)/dy
    return i,j
def geo_ob_from_lonlat(arr,lon,lat,geo,parallax_height=0.):
    j,i=geo_lonlat2xy(lon,lat,geo,parallax_height=parallax_height,doij=True)
    print('obsloc',i,j)
    return jma_array_nn(arr,i,j)
#below is the same as geo navigation...
#geo is an object with H- point perspective height + Req, Req and Rpol- Radius of the earth at equator/pole, and lam0- longitude of the satellite
def geo_xy2lonlat(x,y,geo,parallax_height=0.):
    a = (np.sin(x))**2.+((np.cos(x))**2.)*((np.cos(y))**2.+((geo.req+parallax_height)**2.)/((geo.rpol+parallax_height)**2.)*(np.sin(y))**2.)
    b = -2.* geo.H*np.cos(x)*np.cos(y)
    c = geo.H**2. - (geo.req+parallax_height)**2.
    rs = (-b - (b**2. - 4.*a*c)**(0.5))/(2.*a)
    sx = rs*np.cos(x)*np.cos(y)
    sy = -rs*np.sin(x)
    sz = rs*np.cos(x)*np.sin(y)
    lat = np.arctan(((geo.req+parallax_height)**2.)/((geo.rpol+parallax_height)**2.)*(sz/((geo.H-sx)**2. +sy**2.)**0.5))
    lon = geo.lam0 - np.arctan(sy/(geo.H-sx))
    lat = np.degrees(lat)
    lon = np.degrees(lon)
    return lon, lat
#below is equivalent to jma_lonlat2xy...
def geo_lonlat2xy(lon,lat,geo,parallax_height=0.,domask=False,doij=False):
    lon = np.radians(lon) #note lat and lon is in degrees
    lat = np.radians(lat)
    rpol =geo.rpol+parallax_height
    req = geo.req+parallax_height
    thtc = np.arctan(((rpol*rpol)/(req*req))*np.tan(lat))
    evall = np.sqrt((req*req-rpol*rpol)/(req*req))
    rc = rpol/np.sqrt(1.-(evall*evall)*np.cos(thtc)**2.)

    sx = geo.H - rc*np.cos(thtc)*np.cos(lon-geo.lam0)
    sy = -rc*np.cos(thtc)*np.sin(lon-geo.lam0)
    sz = rc*np.sin(thtc)
    if(domask):
        cond1er = (geo.H*(geo.H-sx) < sy*sy+((req*req)/(rpol*rpol))*(sz*sz))
        #mask if needed
        sx[cond1er] = np.ma.masked

    #check for cond1, mask if needed, commented out for now
    #cond1er = (H*(H-sx) < sy*sy+((req*req)/(rpol*rpol))*(sz*sz))
    #mask if needed
    #sx[cond1er] = ma.masked
    x1v = np.arcsin(-sy/(np.sqrt(sx*sx+sy*sy+sz*sz)))
    y1v = np.arctan(sz/sx)
    if(doij):
        x1v = (x1v-geo.xoffset)/geo.xscale
        y1v = (y1v-geo.yoffset)/geo.yscale

    #xv = [x1v,y1v]
    return x1v,y1v
def mtg_xy2lonlat(x,y,geo,parallax_height=0.):
    req = geo.req+parallax_height
    rpol = geo.rpol+parallax_height
    s4 = (req**2)/(rpol**2)
    s5 = ((geo.H**2) - (req**2))
    sd = np.sqrt(((geo.H*np.cos(x)*np.cos(y))**2)-((np.cos(y)**2)+(s4*np.sin(y)**2))*s5)
    sn = (geo.H*np.cos(x)*np.cos(y)-sd)/((np.cos(y)**2)+s4*(np.sin(y)**2))
    s1 = geo.H - sn*np.cos(x)*np.cos(y)
    s2 = -sn*np.sin(x)*np.cos(y)
    s3 = sn*np.sin(y)
    sxy = np.sqrt((s1**2)+(s2**2))
    lon = (np.arctan(s2/s1)+geo.lam0)
    lat = np.arctan(s4*(s3/sxy))
    lon = np.degrees(lon)
    lat = np.degrees(lat)
    return lon,lat

def mtg_lonlat2xy(lon,lat,geo,parallax_height=0.,domask=True,ij=False,doround=True):
    req = geo.req+parallax_height
    rpol = geo.rpol+parallax_height
    lon = np.radians(lon)
    lat = np.arctan((rpol**2./req**2.)*np.tan(np.radians(lat))) #convert to geocentric
    e2 = (req*req-rpol*rpol)/(req*req)
    rc = rpol/np.sqrt(1.-e2*np.cos(lat)**2.)
    r1 = geo.H-rc*np.cos(lat)*np.cos(lon-np.radians(geo.lam0))
    r2 = rc*np.cos(lat)*np.sin(lon-np.radians(geo.lam0))
    r3 = rc*np.sin(lat)
    x = -np.atan(r2/r1)
    y = np.asin(r3/np.sqrt(r1*r1+r2*r2+r3*r3))
    if(ij):
        val1 = (y-geo.yoffset)/geo.yscale
        val2 = (x-geo.xoffset)/geo.xscale
        if(doround):
            val1 = np.round(val1).astype(int)
            val2 = np.round(val2).astype(int)
        return val1,val2
    else:


        #return x1v,y1v
        return x,y
#Proxyvis projection functions...
def pv_lonlat2xy(lon,lat, lat0,lon0, lat_ts=0. , R=6371000.):
    dt = np.dtype('d')
    x = R*(np.radians(lon,dtype=dt)-lon0)*np.cos(lat_ts,dtype=dt) # np.radians(lon)*np.cos(lat_ts)
    y = R*(np.radians(lat,dtype=dt)-lat0) #lat - lat1
    return x, y
def pv_xy2ij(x,y,x1,y1,dx=500.,dy=500.):
    i = (x-x1)/dx
    j = (y-y1)/dy
    return i, j
def pv_ij2xy(i,j,x1,y1,dx=500.,dy=500.):
    x=i*dx+x1
    y=j*dy+y1
    return x, y
#This is the one we need!
def pv_xy2lonlat(x,y,lat0,lon0,lat_ts=0.,R=6371000.):
    #dt = np.dtype('d')
    #lon = (x/(R*np.cos(lat_ts,dtype=dt)))+lon0
    lon = (x/(R*np.cos(lat_ts)))+lon0
    lat = (y/R) +lat0
    #lon = np.degrees(lon,dtype=dt)
    #lat = np.degrees(lat,dtype=dt)
    lon = np.degrees(lon)
    lat = np.degrees(lat)
    return lon, lat




def oct_nav_uv(u_raw, v_raw,geo,geo2, dt,projection='GOES',ir=False,retmask=False):
    #define i and j arrays
    sx, sy = u_raw.shape
    iarr, jarr = np.meshgrid(np.arange(0,sx),np.arange(0,sy))

    #add u and v raw to the arrays
    #note, this changes based on projection
    if(projection=='GOES'):
        xarr, yarr = geo_ij2xy(iarr, jarr, geo.xoffset, geo.yoffset,dx=geo.xscale, dy=geo.yscale)
        lon1, lat1 = geo_xy2lonlat(xarr,yarr,geo)
        iarr = iarr+u_raw
        jarr = jarr+v_raw

        #convert to proxyvis x/y, using nav from the second file
        xarr2, yarr2 = geo_ij2xy(iarr, jarr, geo.xoffset, geo.yoffset,dx=geo.xscale, dy=geo.yscale)
        #convert x and y to lat and lon
        lon2, lat2 = geo_xy2lonlat(xarr2,yarr2,geo)
        #compute the zonal haversine distance
        t1 = time.time()
        #this computation is computationally more efficient than haversine...
        coslat = np.cos(np.radians(lat1))
        R = 6371000. 
        dx = R * coslat * (np.radians(lon2)-np.radians(lon1))
        dy = R * (np.radians(lat2)-np.radians(lat1))
        #dx = haversine_distance(lon1,lat1,lon2,lat1)
        #compute the meridional haversine distance
        #dy = haversine_distance(lon1,lat1,lon1,lat2)
        #check on sub-point distance thresholds
        xVal = iarr*geo.xscale+geo.xoffset
        yVal = jarr*geo.yscale+geo.yoffset
        sds = xVal*xVal + yVal*yVal
        cond1 = sds > 0.0217 #past this is where navigation starts to go bad
        dx[cond1] = 0. #zero-out limb-pixels for navigation
        dy[cond1] = 0. #zero-out limb-pixels for navigation
        retmaskval=cond1
    elif(projection=='MTG'):
        if(ir):
            xarr, yarr = geo_ij2xy(iarr, jarr, geo.irxoffset, geo.iryoffset,dx=geo.irxscale, dy=geo.iryscale)
        else:
            xarr, yarr = geo_ij2xy(iarr, jarr, geo.xoffset, geo.yoffset,dx=geo.xscale, dy=geo.yscale)
        lon1, lat1 = mtg_xy2lonlat(xarr,yarr,geo)
        iarr2 = np.copy(iarr)+u_raw
        jarr2 = np.copy(jarr)+v_raw

        if(ir):

            xarr2, yarr2 = geo_ij2xy(iarr2, jarr2, geo.irxoffset, geo.iryoffset,dx=geo.irxscale, dy=geo.iryscale)
        else:
            xarr2, yarr2 = geo_ij2xy(iarr2, jarr2, geo.xoffset, geo.yoffset,dx=geo.xscale, dy=geo.yscale)
        lon2, lat2 = mtg_xy2lonlat(xarr2,yarr2,geo)
	    #compute the zonal haversine distance
        coslat = np.cos(np.radians(lat1))
        R = 6371000. 
        if(ir):
            xVal = iarr*geo.irxscale+geo.irxoffset
            yVal = jarr*geo.iryscale+geo.iryoffset
        else:
            xVal = iarr*geo.xscale+geo.xoffset
            yVal = jarr*geo.yscale+geo.yoffset
        sds = xVal*xVal + yVal*yVal
        dx = R * coslat * (np.radians(lon2)-np.radians(lon1))
        dy = R * (np.radians(lat2)-np.radians(lat1))
        cond1 = sds > 0.0185 #past this is where navigation starts to go bad
        ##cond1 = sds > 0.0217 #past this is where navigation starts to go bad
        dx[cond1] = 0. #zero-out limb-pixels for navigation
        dy[cond1] = 0. #zero-out limb-pixels for navigation

        retmaskval=cond1
        #dx = haversine_distance(lon1,lat1,lon2,lat1)
        ##compute the meridional haversine distance
        #dy = haversine_distance(lon1,lat1,lon1,lat2)

    elif(projection=='PROXYVIS'):
        #a projection that follows a moving TC centered grid
        xarr, yarr = pv_ij2xy(iarr, jarr, geo.x1, geo.y1,dx=geo.dx, dy=geo.dy)
        lon1, lat1 = pv_xy2lonlat(xarr,yarr,geo.lat0,geo.lon0, lat_ts=geo.lat_ts,R=geo.R)
        iarr = iarr+u_raw
        jarr = jarr+v_raw

        #convert to proxyvis x/y, using nav from the second file
        xarr2, yarr2 = pv_ij2xy(iarr, jarr, geo2.x1, geo2.y1,dx=geo2.dx, dy=geo2.dy)
        #convert x and y to lat and lon
        lon2, lat2 = pv_xy2lonlat(xarr2,yarr2,geo2.lat0,geo2.lon0, lat_ts=geo2.lat_ts,R=geo2.R)
        coslat = np.cos(np.radians(lat1))
        R = 6371000. 
        dx = R * coslat * (np.radians(lon2)-np.radians(lon1))
        dy = R * (np.radians(lat2)-np.radians(lat1))
	    #compute the zonal haversine distance
        #dx = haversine_distance(lon1,lat1,lon2,lat1,earthrad=geo2.R)
        #compute the meridional haversine distance
        #dy = haversine_distance(lon1,lat1,lon1,lat2,earthrad=geo2.R)
    else:
        print("WARNING: Projection not properly set, use GOES or PROXYVIS, returning raw")
        return u_raw,v_raw
    
    #cond1 = (lon2-lon1) < 0
    #cond2 = (lat2-lat1) < 0
    #dx[cond1] = -1.*dx[cond1]
    #dy[cond2] = -1.*dy[cond2]
    
    #now return the velocities
    if(retmask):
        return dx/dt, dy/dt,lon1,lat1,retmaskval
    else:
        return dx/dt, dy/dt,lon1,lat1

