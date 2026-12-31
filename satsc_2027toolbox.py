import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from jma_goesread import *
from oct_nav_uv import *
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter, minimum_filter, gaussian_filter
from scipy.ndimage import label as ndlabel
from scipy.optimize import brentq

C1 = 1.191042e8      # 2hc^2, W µm^4 m-2 sr-1
C2 = 1.4387752e4     # hc/k, µm K
SIGMA = 5.670374e-8  # Stefan-Boltzmann constant, W m-2 K-4
# ---- Settings (instructors: edit these) ----------------------------------
DATA_DIR = Path("data")
CASE_FILES = {
    "fire": DATA_DIR / "fire_case.npz",
    "convection": DATA_DIR / "convection_case.npz",   # daytime, for the 3.8 µm reflectance part
    "fog": DATA_DIR / "fog_case.npz", #"fog_case.npz",                 # night-time
    "ocean": DATA_DIR / "ocean_case.npz", #"ocean_case.npz",             # clear and nearly uniform, for the noise part
}
VIIRS_CSV = DATA_DIR / "fire_case.npz" #"viirs_fires.csv"   # optional: FIRMS VIIRS 375 m active fires for the fire case

WL38, WL105 = 3.8, 10.5   # central wavelengths (µm) for the monochromatic Planck function
SUBSAT_LON = 0.0          # MTG-I1 sub-satellite longitude (degrees east)

def planck(T, wl):
    """Spectral radiance B(T), W m-2 sr-1 µm-1, at wavelength wl (µm)."""
    T = np.asarray(T, dtype=float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return C1 / (wl**5 * np.expm1(C2 / (wl * T)))


def inv_planck(L, wl):
    """Brightness temperature (K) from spectral radiance (W m-2 sr-1 µm-1)."""
    L = np.asarray(L, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return C2 / (wl * np.log1p(C1 / (wl**5 * L)))


# Top-of-atmosphere solar spectral irradiance at 3.8 µm (Sun as a 5778 K blackbody), W m-2 µm-1
E0_38 = np.pi * planck(5778.0, WL38) * (6.957e5 / 1.496e8) ** 2


def block_mean(x, f=2):
    """Average f x f blocks (ignoring NaNs). Trailing rows and columns that don't fill a block are dropped."""
    x = np.asarray(x, dtype=float)
    ny, nx = (x.shape[0] // f) * f, (x.shape[1] // f) * f
    blocks = x[:ny, :nx].reshape(ny // f, f, nx // f, f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(blocks, axis=(1, 3))


def degrade_bt(bt, wl, f=2, average="radiance"):
    """Simulate a coarser sensor: average f x f pixels in radiance (physical) or in BT (for comparison)."""
    if average == "radiance":
        return inv_planck(block_mean(planck(bt, wl), f), wl)
    return block_mean(bt, f)


def upsample(x, f=2):
    """Repeat each pixel f x f times, so a coarse image can be differenced with a fine one."""
    return np.repeat(np.repeat(x, f, axis=0), f, axis=1)

R_EARTH = 6371.0   # km
R_GEO = 42164.0    # km, geostationary orbit radius


def _gc_dist_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat = p2 - p1
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def pixel_size_km(lat, lon):
    """Approximate ground size of each pixel (east-west, north-south), from the spacing to its neighbours."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    dx = np.full(lat.shape, np.nan)
    dy = np.full(lat.shape, np.nan)
    dx[:, :-1] = _gc_dist_km(lat[:, :-1], lon[:, :-1], lat[:, 1:], lon[:, 1:])
    dx[:, -1] = dx[:, -2]
    dy[:-1, :] = _gc_dist_km(lat[:-1, :], lon[:-1, :], lat[1:, :], lon[1:, :])
    dy[-1, :] = dy[-2, :]
    return dx, dy

def latlon2pixelarea(lat,lon,lowres=False):
    #define the geo object
    if(lowres):
        geo = geoObject(yscale=-5.6E-5,xscale=5.6E-5,lam0=-75.2)
    else:
        geo = geoObject(yscale=-2.8E-5,xscale=2.8E-5,lam0=-75.2)
    #nav functions here give you nearest x and y location
    i,j = geo_lonlat2xy(lon,lat,geo,doij=True)
    i1 = int(i)
    i2 = i1+1
    j1 = int(j)
    j2 = j1+1
    x1,y1 = geo_ij2xy(i1,j1,x1=geo.xoffset,y1=geo.yoffset,dx=geo.xscale,dy=geo.yscale)
    x2,y2 = geo_ij2xy(i2,j2,x1=geo.xoffset,y1=geo.yoffset,dx=geo.xscale,dy=geo.yscale)
    lonx1,latx1 = geo_xy2lonlat(x1,y1,geo)
    lonx2,latx2 = geo_xy2lonlat(x2,y1,geo)
    dx = _gc_dist_km(latx2, lonx2, latx1, lonx1)
    lonx1,latx1 = geo_xy2lonlat(x1,y1,geo)
    lonx2,latx2 = geo_xy2lonlat(x1,y2,geo)
    dy = _gc_dist_km(latx2, lonx2, latx1, lonx1)
    return dx,dy

def geo_vza(lat, lon, subsat_lon=SUBSAT_LON):
    """View zenith angle (degrees) from a geostationary satellite over the equator at subsat_lon."""
    cosg = np.cos(np.radians(lat)) * np.cos(np.radians(np.asarray(lon) - subsat_lon))
    g = np.arccos(np.clip(cosg, -1, 1))
    d = np.sqrt(R_EARTH**2 + R_GEO**2 - 2 * R_EARTH * R_GEO * cosg)
    return np.degrees(np.arcsin(np.clip(R_GEO * np.sin(g) / d, -1, 1)))


def parse_time(s):
    t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def solar_zenith(lat, lon, when):
    """Approximate solar zenith angle (degrees), NOAA formulation. `when` is a UTC datetime."""
    doy = when.timetuple().tm_yday
    hour = when.hour + when.minute / 60 + when.second / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    tst = hour * 60 + eqt + 4 * np.asarray(lon, dtype=float)   # true solar time, minutes
    ha = np.radians(tst / 4 - 180)
    la = np.radians(np.asarray(lat, dtype=float))
    cosz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return np.degrees(np.arccos(np.clip(cosz, -1, 1)))
def make_synthetic_case(kind, n=160, seed=1):
    """Small demo scene, used only when no data file is found.

    Built on a 250 m 'truth' grid, then averaged in radiance to 1 km and 2 km, with illustrative
    instrument noise added (0.2 K at 1 km, 0.1 K at 2 km).
    """
    rng = np.random.default_rng(seed)
    sub = 4                                   # 250 m truth pixels per 1 km pixel
    N = n * sub
    yy, xx = np.mgrid[0:N, 0:N] * 0.25        # km on the truth grid
    c = N * 0.125                             # centre of the domain, km

    def field(sigma):
        a = gaussian_filter(rng.standard_normal((N, N)), sigma)
        return (a - a.mean()) / a.std()

    lat0, lon0, time = {
        "fire": (40.0, -5.0, "2025-08-15T12:00:00Z"),
        "convection": (45.0, 10.0, "2025-07-10T14:00:00Z"),
        "fog": (45.3, 8.5, "2025-11-20T03:00:00Z"),
        "ocean": (38.0, -20.0, "2025-08-15T12:00:00Z"),
    }.get(kind, (40.0, 0.0, "2025-08-15T12:00:00Z"))
    mu = max(float(np.cos(np.radians(solar_zenith(lat0, lon0, parse_time(time))))), 0.0)

    if kind == "fire":
        t105 = 300 + 3 * field(40)
        t38 = t105 + 4 + field(20)            # daytime: 3.8 µm warmer from reflected sunlight
        L38, L105 = planck(t38, WL38), planck(t105, WL105)
        nf = 60
        iy, ix = rng.integers(0, N, nf), rng.integers(0, N, nf)
        frac = 10 ** rng.uniform(-2.5, 0, nf)  # burning fraction of a 250 m truth pixel
        tf = rng.uniform(700, 1100, nf)
        for y, x, p, T in zip(iy, ix, frac, tf):
            L38[y, x] = (1 - p) * L38[y, x] + p * planck(T, WL38)
            L105[y, x] = (1 - p) * L105[y, x] + p * planck(T, WL105)
    elif kind == "convection":
        anvil = np.exp(-(np.hypot(yy - c, xx - c) / 55.0) ** 6)
        t105 = 292 - 72 * anvil + 1.5 * field(30) * anvil
        refl = 0.03 * anvil
        # (offset y km, offset x km, depth K, width km): a mix of large and small overshooting tops
        for dy_, dx_, depth, sig in [(-15, -10, 14, 2.5), (10, 18, 12, 1.2), (20, -20, 9, 0.8), (-5, 25, 16, 2.0)]:
            d2 = (yy - c - dy_) ** 2 + (xx - c - dx_) ** 2
            t105 = t105 - depth * np.exp(-d2 / (2 * sig**2))
            refl = refl + 0.12 * np.exp(-d2 / (2 * (3 * sig) ** 2))   # small ice near strong updrafts
        L105 = planck(t105, WL105)
        L38 = planck(t105 + 6 * (1 - anvil), WL38) + refl * E0_38 * mu / np.pi
    elif kind == "fog":
        basin = field(25) < -0.7
        channels = (np.abs(np.sin(2 * np.pi * (xx + 5 * np.sin(yy / 15)) / 18)) < 0.25) & (xx > c)
        fogmask = basin | channels            # a broad basin plus narrow (~1.5 km) valleys
        t105 = np.where(fogmask, 272.0, 268.0 + 2 * field(30))
        t38 = t105 - np.where(fogmask, 3.5, 0.7)
        L38, L105 = planck(t38, WL38), planck(t105, WL105)
    else:                                     # "ocean": clear, nearly uniform sea surface
        t105 = 291 + 0.02 * xx + 0.3 * field(60)
        t38 = t105 + 1.5
        L38, L105 = planck(t38, WL38), planck(t105, WL105)

    nedt1, nedt2 = 0.20, 0.10
    bt38 = inv_planck(block_mean(L38, sub), WL38) + nedt1 * rng.standard_normal((n, n))
    bt105 = inv_planck(block_mean(L105, sub), WL105) + nedt1 * rng.standard_normal((n, n))
    bt38_2 = inv_planck(block_mean(L38, 2 * sub), WL38) + nedt2 * rng.standard_normal((n // 2, n // 2))
    bt105_2 = inv_planck(block_mean(L105, 2 * sub), WL105) + nedt2 * rng.standard_normal((n // 2, n // 2))

    vza0 = float(geo_vza(lat0, lon0))
    i, j = np.mgrid[0:n, 0:n] + 0.5
    lat = lat0 - i * (1.0 / np.cos(np.radians(vza0))) / 111.2   # pixels stretch N-S away from nadir
    lon = lon0 + j / (111.2 * np.cos(np.radians(lat0)))
    return dict(bt38=bt38, bt105=bt105, lat=lat, lon=lon, bt38_2km=bt38_2, bt105_2km=bt105_2,
                lat_2km=block_mean(lat, 2), lon_2km=block_mean(lon, 2), time=time)
REQUIRED = ("bt38", "bt105", "lat", "lon")


def finish_case(case, name, source):
    missing = [k for k in REQUIRED if k not in case]
    if missing:
        raise KeyError(f"Case '{name}' is missing required arrays: {missing}")
    out = {k: (str(v) if k == "time" else np.asarray(v, dtype=float)) for k, v in case.items()}
    if "vza" not in out:
        out["vza"] = geo_vza(out["lat"], out["lon"])
    if "sza" not in out and "time" in out:
        out["sza"] = solar_zenith(out["lat"], out["lon"], parse_time(out["time"]))
    dx, dy = pixel_size_km(out["lat"], out["lon"])
    out["area_km2"] = dx * dy
    out["name"], out["source"] = name, source
    extra = [k for k in ("bt38_2km", "bt105_2km", "sza", "time") if k in out]
    print(f"[{name}] {source}; 1 km grid {out['bt38'].shape}; also has: {', '.join(extra) or 'nothing else'}")
    return out


def load_case(name):
    """Load a case from its .npz file, or fall back to a synthetic demo scene."""
    path = CASE_FILES.get(name)
    if path is not None and Path(path).exists():
        with np.load(path, allow_pickle=False) as z:
            case = {k: z[k] for k in z.files}
        return finish_case(case, name, f"loaded from {path}")
    print(f"WARNING: no data file for '{name}', so this part uses a SYNTHETIC demo scene.")
    return finish_case(make_synthetic_case(name), name, "synthetic demo scene")


def case_from_arrays(name, **arrays):
    """Build a case directly from numpy arrays already in memory."""
    return finish_case(dict(arrays), name, "arrays passed in")


def make_versions(case):
    """The same scene at 1 km, degraded to 2 km, and (if supplied) native 2 km."""
    sza = case.get("sza")
    v = {"1 km": dict(bt38=case["bt38"], bt105=case["bt105"], res=1.0, area=case["area_km2"],
                      lat=case["lat"], lon=case["lon"], sza=sza)}
    deg = dict(bt38=degrade_bt(case["bt38"], WL38), bt105=degrade_bt(case["bt105"], WL105), res=2.0,
               area=block_mean(case["area_km2"], 2) * 4,
               lat=block_mean(case["lat"], 2), lon=block_mean(case["lon"], 2),
               sza=None if sza is None else block_mean(sza, 2))
    v["2 km degraded"] = deg
    if "bt38_2km" in case and "bt105_2km" in case:
        ny = min(case["bt38_2km"].shape[0], deg["bt38"].shape[0])
        nx = min(case["bt38_2km"].shape[1], deg["bt38"].shape[1])

        def crop(a):
            return None if a is None else a[:ny, :nx]

        if "lat_2km" in case and "lon_2km" in case:
            lat2, lon2 = crop(case["lat_2km"]), crop(case["lon_2km"])
            dx, dy = pixel_size_km(lat2, lon2)
            area2 = dx * dy
        else:
            lat2, lon2, area2 = crop(deg["lat"]), crop(deg["lon"]), crop(deg["area"])
        v["2 km native"] = dict(bt38=crop(case["bt38_2km"]), bt105=crop(case["bt105_2km"]), res=2.0,
                                area=area2, lat=lat2, lon=lon2, sza=crop(deg["sza"]))
    return v


def show(ax, img, title, res_km=1.0, cmap="inferno", vmin=None, vmax=None, label="K"):
    """Plot an image on axes in nominal km, so 1 km and 2 km images line up."""
    ny, nx = img.shape
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
                   extent=[0, nx * res_km, ny * res_km, 0])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("km (nominal)", fontsize=8)
    plt.colorbar(im, ax=ax, shrink=0.8, label=label)
    return im