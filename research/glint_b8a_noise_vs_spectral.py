"""Why is the fitted B12 weight of the B8A glint texture (f 0.59) below the time interpolation (f 0.95)?

Follows glint_time_extrapolation.py (same pixels, same 300 m high-pass). Model: g8A ~ c11 g11 + c12 g12, f = c12 / (c11 + c12).
Three causes, tested separately and together:
  noise        errors in the regressors (B12 the noisiest) bias c12 down. Textures smoothed over s px (noise bias drops,
               f should rise); extra white noise at the expected level added to B11 and B12 (the f shift estimates the
               bias of the real noise). Instrumental variables (neighbour rings) were tried: weak instruments (the
               rings at 2-3 px explain only 9-16 % of the 20 m texture), unusable.
  spectral     a B12/B11 glint amplitude ratio r (Fresnel, gas transmittance, aerosol) changes c12 for the same f:
               f_true = f' r / (f' r + 1 - f'). Textures divided by the local glint level (low-pass minus dark floor);
               brightest texture outliers (foam) excluded.
  shift        sub-pixel misregistration of B11/B12 to B8A decorrelates the texture: x and y gradients of g11 and g12
               added as regressors (implied shift = gradient coefficient / band coefficient, in px).

    ~/.local/bin/runjob -m 10G -n glint_b8a -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/glint_b8a_noise_vs_spectral.py 55KDV_20161115'
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402

T = {865: 2.055, 1610: 1.468, 2190: 2.085}   # s after B02 (Binet et al. 2022 Table 2)
F_TIME = (T[865] - T[1610]) / (T[2190] - T[1610])
BOX = 15

l1c = ss.load_l1c(band_idx=[8, 11, 12])
prod = l1c.prod
toa = {}
for w in T:
    a = prod.bands.sel(wl=w, method='nearest').values.astype(float)
    toa[w] = np.where(np.isfinite(a), a, np.nanmedian(a))
off = xr.open_dataset(ss.OUT / 'off.nc')
water = np.isfinite(off.Rrs.sel(wl=865).values)
dj = ss.direction_jumps(prod, 2190) > 0.005
near = uniform_filter(np.pad(dj, ((0, 0), (0, 1))).astype(float), (1, 3 * BOX)) > 0
M = 3 * BOX
ok = water & ~near
ok &= uniform_filter(water.astype(float), 2 * BOX + 1) > 0.999   # no land within 300 m (high-pass box)
ok[:, :M] = ok[:, -M:] = False
ok[:M] = ok[-M:] = False

lp = {w: uniform_filter(a, BOX) for w, a in toa.items()}
hp = {w: toa[w] - lp[w] for w in T}
floor = {w: np.percentile(lp[w][ok], 0.5) for w in T}
glint = {w: np.maximum(lp[w] - floor[w], 1e-4) for w in T}

# spectral gain: low-pass glint of B12 against B11 over the water (ratio of the glint above the dark floor)
r_lp = float(np.median(glint[2190][ok] / glint[1610][ok]))
bright = ok & (glint[1610] > np.percentile(glint[1610][ok], 50))
r_bright = float(np.median(glint[2190][bright] / glint[1610][bright]))
r_hp = float(np.std(hp[2190][ok]) / np.std(hp[1610][ok]))
print(f'{ss.SCENE}: {ok.sum()} pixels; time interpolation f {F_TIME:.3f}')
print(f'glint floors (0.5 % low-pass) B8A {floor[865]:.4f} B11 {floor[1610]:.4f} B12 {floor[2190]:.4f}')
print(f'B12/B11 glint ratio: low-pass median {r_lp:.3f} (brighter half {r_bright:.3f}); texture std ratio {r_hp:.3f}')


def fit(y, X):
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    r2 = 1 - np.var(y - X @ c) / np.var(y)
    return c, r2


def report(tag, c, r2, r=1.):
    f = c[1] / (c[0] + c[1])
    fr = f * r / (f * r + 1 - f) if r != 1. else f
    extra = '' if len(c) == 2 else '  shifts (px) B11 x {:+.2f} y {:+.2f}, B12 x {:+.2f} y {:+.2f}'.format(
        c[2] / c[0], c[3] / c[0], c[4] / c[1], c[5] / c[1])
    print(f'  {tag:<44s} c11 {c[0]:+.3f} c12 {c[1]:+.3f}  f {f:+.3f}' + (f' (gain-corrected {fr:+.3f})' if r != 1. else '')
          + f'  R2 {r2:.3f}' + extra)
    return f


def design(g, sel, grad=False):
    X = [g[1610][sel], g[2190][sel]]
    if grad:
        for w in (1610, 2190):
            gy, gx = np.gradient(g[w])
            X += [gx[sel], gy[sel]]
    return np.column_stack(X)


rng = np.random.default_rng(0)
variants = {'raw texture': hp,
            'texture / local glint level': {w: hp[w] / glint[w] for w in T}}
for name, g in variants.items():
    print(f'\n== {name}')
    r = r_lp if name == 'raw texture' else 1.
    y = g[865][ok]
    report('OLS', *fit(y, design(g, ok)), r=r)
    for s in (2, 3, 5):
        gs = {w: uniform_filter(a, s) for w, a in g.items()}
        report(f'OLS, smoothed {s} px', *fit(gs[865][ok], design(gs, ok)), r=r)
    report('OLS + gradients (misregistration)', *fit(y, design(g, ok, True)), r=r)
    b = np.dot(y, g[1610][ok]) / np.dot(g[1610][ok], g[1610][ok])
    res = g[865] - b * g[1610]
    for q in (99.5, 99.):
        sel = ok & (res < np.percentile(res[ok], q)) & (g[865] < np.percentile(g[865][ok], q))
        report(f'OLS + gradients, top {100 - q:.1f} % cut (foam)', *fit(g[865][sel], design(g, sel, True)), r=r)
    # noise sensitivity: extra white noise on B11 and B12 at sigma = k x the expected noise (5e-4 in reflectance,
    # SNR 100 at Lref; relative to the local glint level for the normalized variant). The bias grows ~ with the noise
    # variance, so the shift for k = 1 estimates the bias the real noise already causes.
    for k in (1., 2.):
        X = design(g, ok)
        sig = 5e-4 * k / (glint[1610][ok] if r == 1. else 1.), 5e-4 * k / (glint[2190][ok] if r == 1. else 1.)
        Xn = X + np.column_stack([rng.standard_normal(len(y)) * sig[0], rng.standard_normal(len(y)) * sig[1]])
        report(f'OLS, + noise {k:.0f} x 5e-4 on B11 and B12', *fit(y, Xn), r=r)
    # stratified by glint level (quartiles of the B11 low-pass glint)
    qs = np.percentile(glint[1610][ok], [0, 25, 50, 75, 100])
    for i in range(4):
        sel = ok & (glint[1610] >= qs[i]) & (glint[1610] <= qs[i + 1])
        rq = float(np.median(glint[2190][sel] / glint[1610][sel]))
        report(f'OLS, B11 glint {qs[i]:.3f}-{qs[i + 1]:.3f} (r {rq:.2f})', *fit(g[865][sel], design(g, sel)),
               r=rq if r != 1. else 1.)

# upper bound of the B12 noise: the part of the 20 m B12 texture not explained by B8A and B11
a = hp[2190][ok]
X = np.column_stack([hp[865][ok], hp[1610][ok]])
pr = X @ np.linalg.lstsq(X, a, rcond=None)[0]
print(f'\nB12 texture std {np.std(a):.2e}; unexplained by B8A + B11: {1 - np.var(pr) / np.var(a):.2f} of the variance '
      f'(std {np.std(a - pr):.2e}; noise + time decorrelation + spectral)')
