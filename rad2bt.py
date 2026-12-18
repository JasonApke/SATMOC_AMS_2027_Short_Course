
import numpy as np



def rad2bt(rad_um, wl_um):
    """
    rad_um : radiance in W m^-2 sr^-1 um^-1
    wl_um  : wavelength in microns (if you have wavenumber in cm^-1, use wl_um = 1e4 / wn)
    returns brightness temperature in K
    """
    C1 = 1.191042e-16   # 2hc^2   [W m^2 sr^-1]
    C2 = 1.4387769e-2   # hc/k    [m K]
    lam = wl_um * 1e-6      # um -> m
    rad = rad_um * 1e6      # per um -> per m
    return C2 / (lam * np.log1p(C1 / (lam**5 * rad)))
def rad2bt_wn(rad, wn):
    """rad in mW m^-2 sr^-1 (cm^-1)^-1, wn in cm^-1"""
    c1 = 1.191042e-5    # mW m^-2 sr^-1 cm^4
    c2 = 1.4387769      # K cm
    return c2 * wn / np.log1p(c1 * wn**3 / rad)
def rad2bt_si(rad, wn):
    """rad in W m^-2 sr^-1 (m^-1)^-1, wn in m^-1 -> BT in K"""
    c1 = 1.191042e-16   # W m^2 sr^-1
    c2 = 1.4387769e-2   # m K
    return c2 * wn / np.log1p(c1 * wn**3 / rad)
