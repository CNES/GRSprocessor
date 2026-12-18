"""Can B11 + B12 predict the swell glint texture of an earlier band (time extrapolation of the glint pattern)?

The bands of one detector see the sea at different times (ESA offsets from B02: B03 0.53 s, B04 1.01 s, B8A 2.06 s,
B11 1.47 s, B12 2.09 s; coxmunk notebook sentinel2_swell_glint, section 8). For a pattern moving by a small fraction of
its wavelength, g(t) ~ g11 + (t - t11) (g12 - g11) / (t12 - t11): a linear combination of B11 and B12.
Test: high-pass TOA texture of B02/B03/B04/B8A regressed on the B11 texture alone, then on B11 and B12;
explained variance and coefficients compared with the time extrapolation.

    ~/.local/bin/runjob -m 8G -n glint_time -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver \\
        ~/anaconda3/envs/py12/bin/python -u research/glint_time_extrapolation.py 55KDV_20161115'
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402

T = {490: 0., 560: 0.527, 665: 1.005, 865: 2.055, 1610: 1.468, 2190: 2.085}   # s after B02 (ESA table, Binet et al. 2022 Table 2)
BOX = 15                  # 300 m high-pass box (swell)

l1c = ss.load_l1c(band_idx=[1, 2, 3, 8, 11, 12])
prod = l1c.prod
toa = {int(w): prod.bands.sel(wl=w, method='nearest').values.astype(float) for w in T}
off = __import__('xarray').open_dataset(ss.OUT / 'off.nc')
water = np.isfinite(off.Rrs.sel(wl=865).values)
# one detector strip far from the boundaries: B12 direction jumps (any band) excluded with a margin
dj = ss.direction_jumps(prod, 2190) > 0.005
near = uniform_filter(np.pad(dj, ((0, 0), (0, 1))).astype(float), (1, 3 * BOX)) > 0
ok = water & ~near
ok &= uniform_filter(water.astype(float), 2 * BOX + 1) > 0.999   # no land within 300 m (high-pass box)
ok[:, :BOX] = ok[:, -BOX:] = False
ok[:BOX] = ok[-BOX:] = False


def hp(a):
    a = np.where(np.isfinite(a), a, np.nanmedian(a))
    return a - uniform_filter(a, BOX)


h = {w: hp(a)[ok] for w, a in toa.items()}
print(f'{ss.SCENE}: {ok.sum()} water pixels away from the detector boundaries, high-pass {BOX * 20} m')
print('B11-B12 texture correlation', round(float(np.corrcoef(h[1610], h[2190])[0, 1]), 3))
for w in (490, 560, 665, 865):
    y = h[w]
    b1 = np.dot(y, h[1610]) / np.dot(h[1610], h[1610])
    r1 = 1 - np.var(y - b1 * h[1610]) / np.var(y)
    X = np.c_[h[1610], h[2190]]
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - np.var(y - X @ c) / np.var(y)
    # time extrapolation: y ~ s (g11 + f (g12 - g11)), f = (t - t11)/(t12 - t11) -> c11 = s (1 - f), c12 = s f
    f_exp = (T[w] - T[1610]) / (T[2190] - T[1610])
    f_fit = c[1] / (c[0] + c[1])
    print(f'B{w}: texture std {np.std(y):.2e}; B11 only R2 {r1:.2f}; B11+B12 R2 {r2:.2f} '
          f'(c11 {c[0]:+.3f}, c12 {c[1]:+.3f}; fitted f {f_fit:+.2f}, time extrapolation f {f_exp:+.2f})')
