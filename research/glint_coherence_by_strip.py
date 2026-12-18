"""Per-tile B8A-B12 and B11-B12 glint coherence at 100-400 m, within each detector strip.

glint_b8a_aliasing_test.py found the per-tile B8A-B12 coherence rising with the distance to land and falling with the
GRS Rrs(865); rrs865_water_type_check.py then showed that Rrs(865) follows the detector parity (strips 2 and 4 +5.4e-4,
strips 1 and 3 -1.7/-3.0e-4 sr-1) and the coast lies in strip 2: confounded. Here the tiles (256 and 128 px, fully on
water, no land within 300 m, away from the detector boundaries) are assigned to their strip; strip means, then Spearman
correlations within each strip (and pooled after removing the strip means) with the distance to land, Rrs(865), the
glint level (B12) and the GRS aot550.

    ~/.local/bin/runjob -m 10G -n coh_strip -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/glint_coherence_by_strip.py 55KDV_20161115'
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.windows import from_bounds
from scipy.ndimage import binary_dilation, distance_transform_edt, label, uniform_filter
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402

BOX = 15
M = 3 * BOX
BANDS = ('B8A', 'B11', 'B12')


def read(band):
    f = glob.glob(f'{ss.SAFE}/GRANULE/*/IMG_DATA/*_{band}.jp2')[0]
    with rasterio.open(f) as src:
        win = from_bounds(*ss.SUBSET[0], transform=src.transform)
        return src.read(1, window=win).astype(float) / 1e4


raw = {b: read(b) for b in BANDS}
l1c = ss.load_l1c(band_idx=[8, 12])
off = xr.open_dataset(ss.OUT / 'off.nc')
water = np.isfinite(off.Rrs.sel(wl=865).values)
dj12 = ss.direction_jumps(l1c.prod, 2190) > 0.005
near = uniform_filter(np.pad(dj12, ((0, 0), (0, 1))).astype(float), (1, 3 * BOX)) > 0
ok = water & ~near
ok &= uniform_filter(water.astype(float), 2 * BOX + 1) > 0.999
ok[:, :M] = ok[:, -M:] = False
ok[:M] = ok[-M:] = False
dj = ss.direction_jumps(l1c.prod, 865) > 0.005
dj = np.pad(dj, ((0, 0), (0, water.shape[1] - dj.shape[1])))
strip, nstrip = label(~binary_dilation(dj, iterations=3))
del l1c
rrs865 = off.Rrs.sel(wl=865).values
aot = off.aot550.values
dland = distance_transform_edt(water) * 0.02


def coh(Fa, Fb, band):
    return float(np.abs((Fa * np.conj(Fb))[band].sum()) ** 2
                 / ((np.abs(Fa) ** 2)[band].sum() * (np.abs(Fb) ** 2)[band].sum()))


def tiles_table(N):
    han = np.hanning(N)[:, None] * np.hanning(N)[None, :]
    fy, fx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing='ij')
    fr = np.hypot(fx, fy)
    band = (fr >= 0.05) & (fr < 0.2)
    rows = []
    for i in range(M, ok.shape[0] - N - M, N):
        for j in range(M, ok.shape[1] - N - M, N):
            sl = (slice(i, i + N), slice(j, j + N))
            if not ok[sl].all():
                continue
            st = np.unique(strip[sl])
            if len(st) != 1 or st[0] == 0:
                continue
            F = {b: np.fft.fft2((raw[b][sl] - raw[b][sl].mean()) * han) for b in BANDS}
            rows.append(dict(strip=int(st[0]), row=i, col=j, coh_8A_12=coh(F['B8A'], F['B12'], band),
                             coh_11_12=coh(F['B11'], F['B12'], band), dland=np.median(dland[sl]),
                             rrs865=np.nanmedian(rrs865[sl]), b12=np.median(raw['B12'][sl]), aot=np.nanmedian(aot[sl])))
    return pd.DataFrame(rows)


def partial(x, y, z):
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1])


VARS = (('dland', 'distance to land'), ('rrs865', 'Rrs(865)'), ('b12', 'B12 level (glint)'), ('aot', 'GRS aot550'))
for N in (256, 128):
    t = tiles_table(N)
    print(f'\n===== tiles of {N} px: {len(t)} (strips {sorted(t.strip.unique())})')
    g = t.groupby('strip')
    print(g.agg(n=('coh_8A_12', 'size'), coh_8A_12=('coh_8A_12', 'median'), coh_11_12=('coh_11_12', 'median'),
                rrs865=('rrs865', 'median'), b12=('b12', 'median'), dland=('dland', 'median'),
                aot=('aot', 'median')).to_string(float_format=lambda v: f'{v:.4g}'))
    for c in ('coh_8A_12', 'coh_11_12'):
        print(f'  {c}: Spearman rho (p), within each strip with >= 8 tiles; pooled = strip means removed; '
              f'partial = glint (B12) removed')
        for k, name in VARS:
            parts = []
            for s, gg in g:
                if len(gg) >= 8:
                    r, p = spearmanr(gg[c], gg[k])
                    parts.append(f'strip {s} {r:+.2f} ({p:.2f})')
            dt = t.copy()
            dt[c] = dt[c] - dt.groupby('strip')[c].transform('mean')
            dt[k] = dt[k] - dt.groupby('strip')[k].transform('mean')
            r, p = spearmanr(dt[c], dt[k])
            b12d = t['b12'] - t.groupby('strip')['b12'].transform('mean')
            pr = '' if k == 'b12' else f', partial {partial(dt[c], dt[k], b12d):+.2f}'
            print(f'    {name:<18s} ' + '; '.join(parts) + f' | pooled {r:+.2f} ({p:.3f}){pr}')
    t.to_csv(ss.OUT / f'coherence_by_strip_{N}.csv', index=False)
print('saved', ss.OUT / 'coherence_by_strip_*.csv')
