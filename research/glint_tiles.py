"""Shared helpers of the 55KDV glint texture scripts (glint_time_extrapolation.py, glint_b8a_*.py,
glint_coherence_by_strip.py).

- `read_band`: an L1C band from its jp2 on the subset of slope_stats, in TOA reflectance with the radiometric offset
  and quantification value of MTD_MSIL1C.xml: rho = (DN + RADIO_ADD_OFFSET) / QUANTIFICATION_VALUE (offset -1000 since
  processing baseline 04.00, so also in the 2023 reprocessing N0500 of the 2016 scenes; 0 when absent); DN 0 (no data)
  gives NaN. Option to average a 10 m band 2 x 2 to the 20 m grid.
- `load_water`: the GRS default run (off.nc) and its water mask (finite Rrs(865)).
- `selection`: the pixels of the texture fits: water, no land within 300 m (the high-pass box), away from the
  detector boundaries (direction jumps of B12 dilated by 3 boxes across track), and an image margin.
- `detector_strips`: labels of the detector strips between the B8A direction jumps.
- `tiles`, `hann`, `radial_freq`: square tiles fully inside the selection, 2-D Hann window, radial frequency.

Import after slope_stats (which parses the scene from sys.argv).
"""
import glob
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation, label, uniform_filter

import slope_stats as ss

BOX = 15          # 300 m high-pass box at 20 m
M = 3 * BOX       # image margin of the selection


def _band_name(physical):
    """'B1' -> 'B01', 'B8A' -> 'B8A' (jp2 file suffix)."""
    return physical if physical.endswith('A') or len(physical) == 3 else f'B0{physical[1:]}'


@lru_cache(maxsize=None)
def radiometry(safe=None):
    """{band: (offset, quantification)} from MTD_MSIL1C.xml."""
    root = ET.parse(glob.glob(f'{safe or ss.SAFE}/MTD_MSIL1C.xml')[0]).getroot()
    quant = float(next(e.text for e in root.iter() if e.tag.endswith('QUANTIFICATION_VALUE')))
    names = {e.get('bandId'): _band_name(e.get('physicalBand')) for e in root.iter()
             if e.tag.endswith('Spectral_Information')}
    offsets = {e.get('band_id'): float(e.text) for e in root.iter() if e.tag.endswith('RADIO_ADD_OFFSET')}
    return {names[k]: (offsets.get(k, 0.), quant) for k in names}


def read_band(band, to20=False):
    """TOA reflectance of `band` ('B02', 'B8A', ...) on the slope_stats subset (10 m bands at 10 m unless to20)."""
    import rasterio
    from rasterio.windows import from_bounds
    f = glob.glob(f'{ss.SAFE}/GRANULE/*/IMG_DATA/*_{band}.jp2')[0]
    with rasterio.open(f) as src:
        win = from_bounds(*ss.SUBSET[0], transform=src.transform)
        dn = src.read(1, window=win).astype(float)
        res = src.res[0]
    off, quant = radiometry()[band]
    a = np.where(dn > 0, (dn + off) / quant, np.nan)
    if to20 and abs(res - 10.) < 1e-6:
        a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
    return a


def load_water():
    off = xr.open_dataset(ss.OUT / 'off.nc')
    return off, np.isfinite(off.Rrs.sel(wl=865).values)


def selection(prod, water, margin=M, box=BOX):
    """Water, no land within 300 m, away from the detector boundaries (B12 direction jumps), image margin."""
    dj = ss.direction_jumps(prod, 2190) > 0.005
    near = uniform_filter(np.pad(dj, ((0, 0), (0, 1))).astype(float), (1, 3 * box)) > 0
    ok = water & ~near
    ok &= uniform_filter(water.astype(float), 2 * box + 1) > 0.999
    ok[:, :margin] = ok[:, -margin:] = False
    ok[:margin] = ok[-margin:] = False
    return ok


def detector_strips(prod, shape, wl=865):
    """Labels (1..n) of the detector strips between the direction jumps of `wl`; 0 on the boundaries."""
    dj = ss.direction_jumps(prod, wl) > 0.005
    dj = np.pad(dj, ((0, 0), (0, shape[1] - dj.shape[1])))
    return label(~binary_dilation(dj, iterations=3))[0]


def tiles(ok, n, margin=M):
    """(row, col) of the n x n tiles fully inside `ok`, on a regular grid from the margin."""
    return [(i, j) for i in range(margin, ok.shape[0] - n - margin, n) for j in range(margin, ok.shape[1] - n - margin, n)
            if ok[i:i + n, j:j + n].all()]


def hann(n):
    return np.hanning(n)[:, None] * np.hanning(n)[None, :]


def radial_freq(n):
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing='ij')
    return np.hypot(fx, fy)
