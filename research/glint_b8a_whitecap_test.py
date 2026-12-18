"""Is the B8A glint texture that B12 does not explain in the brightest glint quartile whitecaps (foam)?

Follows glint_b8a_noise_vs_spectral.py: in the brightest quartile of the B11 glint level, B8A follows B11, not B12
(fitted f 0.01-0.15 against 0.95 from the timing). B8A and B12 see the sea 0.03 s apart, so the glint part of the B8A
texture is k g12 with k the glint ratio B8A/B12 (median in the quartile of the low-pass above the dark floor). The residual
    e8 = g8A - k g12
holds what B8A sees and B12 does not. Its spectral signature is the regression slope of each band's texture on e8:
B02, B03, B04 and B11 do not enter e8, so their slopes are free of its construction.
Expected signatures (texture per unit of B8A texture, TOA reflectance):
    foam       B02-B04 ~1.5 (Frouin et al. 1996: foam reflectance -40 % at 850 nm and -85 % at 1650 nm relative to
               440 nm), B11 ~0.25, B12 lower still; at the surface (no parallax); sub-pixel patches (fine scale);
               positive skew (bright, sparse)
    thin cloud B02-B04 ~1, B11 ~0.6-0.9 (water cloud); height > 0.5 km: B02-B8A parallax of ~1 px per km
    haze       B02-B04 > 1, B11 ~0.3-0.5; smooth (large scale)
    B8A noise  slopes ~0, symmetric
Dierssen 2019 Eq. 7 (foam spectrum from water absorption) is not used: as printed (p. 7) it increases with absorption.

    ~/.local/bin/runjob -m 12G -n glint_wc -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/glint_b8a_whitecap_test.py 55KDV_20161115'
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402
from scipy.stats import skew  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402

WL = (490, 560, 665, 865, 1610, 2190)
BOX = 15
M = 3 * BOX

l1c = ss.load_l1c(band_idx=[1, 2, 3, 8, 11, 12])
prod = l1c.prod
toa = {}
for w in WL:
    a = prod.bands.sel(wl=w, method='nearest').values.astype(float)
    toa[w] = np.where(np.isfinite(a), a, np.nanmedian(a))
off = xr.open_dataset(ss.OUT / 'off.nc')
water = np.isfinite(off.Rrs.sel(wl=865).values)
dj = ss.direction_jumps(prod, 2190) > 0.005
near = uniform_filter(np.pad(dj, ((0, 0), (0, 1))).astype(float), (1, 3 * BOX)) > 0
ok = water & ~near
ok &= uniform_filter(water.astype(float), 2 * BOX + 1) > 0.999   # no land within 300 m (high-pass box)
ok[:, :M] = ok[:, -M:] = False
ok[:M] = ok[-M:] = False

lp = {w: uniform_filter(a, BOX) for w, a in toa.items()}
g = {w: toa[w] - lp[w] for w in WL}
floor = {w: np.percentile(lp[w][ok], 0.5) for w in WL}
glint = {w: np.maximum(lp[w] - floor[w], 1e-4) for w in WL}
qs = np.percentile(glint[1610][ok], [0, 25, 50, 75, 100])
quart = [ok & (glint[1610] >= qs[i]) & (glint[1610] <= qs[i + 1]) for i in range(4)]
# extreme texture pixels (boats, saturation, cloud edges) out: beyond 10 robust std in B8A, B11 or B12
ext = np.zeros(ok.shape, bool)
for w in (865, 1610, 2190):
    mad = 1.4826 * np.median(np.abs(g[w][ok]))
    ext |= np.abs(g[w]) > 10 * mad
print(f'{ss.SCENE}: {ok.sum()} pixels; B11 glint quartile limits {np.round(qs, 4)}; '
      f'{(ok & ext).sum()} extreme texture pixels excluded')
quart = [sel & ~ext for sel in quart]


def slope(b, e, sel):
    x = e[sel]
    return float(np.dot(b[sel] - b[sel].mean(), x - x.mean()) / np.dot(x - x.mean(), x - x.mean()))


def xcorr_peak(a, b, sel, lag=4):
    """Lag (dy, dx in px, sub-pixel by parabola) maximizing corr(a(y, x), b(y + dy, x + dx)) over sel."""
    am = np.where(sel, a - a[sel].mean(), 0.)
    best = np.zeros((2 * lag + 1, 2 * lag + 1))
    for i, dy in enumerate(range(-lag, lag + 1)):
        for j, dx in enumerate(range(-lag, lag + 1)):
            bs = np.roll(b, (-dy, -dx), (0, 1))
            best[i, j] = np.corrcoef(am[sel], bs[sel])[0, 1]
    i, j = np.unravel_index(np.argmax(best), best.shape)

    def par(m1, m0, p1):
        d = m1 - 2 * m0 + p1
        return 0. if d == 0 else 0.5 * (m1 - p1) / d
    di = par(*best[i - 1:i + 2, j]) if 0 < i < 2 * lag else 0.
    dj_ = par(*best[i, j - 1:j + 2]) if 0 < j < 2 * lag else 0.
    return i - lag + di, j - lag + dj_, float(best[i, j])


rows = []
for q, sel in enumerate(quart, 1):
    # glint ratios B8A/B12 and B11/B12 constant in the quartile (median of the local low-pass ratio)
    k = float(np.median(glint[865][sel] / glint[2190][sel]))
    k11 = float(np.median(glint[1610][sel] / glint[2190][sel]))
    e8 = g[865] - k * g[2190]
    e11 = g[1610] - k11 * g[2190]      # B11 texture not explained by B12 (0.62 s apart + spectral)
    ev = e8[sel]
    fine = e8 - uniform_filter(e8, 3)
    sl = {w: slope(g[w], e8, sel) for w in (490, 560, 665, 1610)}
    sl_smooth = {w: slope(uniform_filter(g[w], 5), uniform_filter(e8, 5), sel) for w in (490, 665, 1610)}
    top = sel & (e8 > np.percentile(ev, 99))
    bot = sel & (e8 < np.percentile(ev, 1))
    comp = {w: (g[w][top].mean() - g[w][bot].mean()) / (g[865][top].mean() - g[865][bot].mean()) for w in WL}
    dy02, dx02, c02 = xcorr_peak(e8, g[490], sel)
    dy11, dx11, c11 = xcorr_peak(e8, g[1610], sel)
    # visible slopes at the best lag of each band to e8 (integer px; misregistration and motion)
    sl_lag = {}
    for w in (490, 560, 665):
        dy, dx, _ = xcorr_peak(e8, g[w], sel, lag=2)
        sl_lag[w] = (slope(np.roll(g[w], (-int(round(dy)), -int(round(dx))), (0, 1)), e8, sel), int(round(dy)), int(round(dx)))
    r = dict(q=q, glint11=float(np.median(glint[1610][sel])), k=k,
             e8_var_share=float(np.var(ev) / np.var(g[865][sel])), e8_skew=float(skew(ev)),
             e8_std=float(np.std(ev)), fine_share=float(np.var(fine[sel]) / np.var(ev)),
             corr_e8_e11=float(np.corrcoef(ev, e11[sel])[0, 1]),
             **{f's{w}': v for w, v in sl.items()}, **{f's{w}_5px': v for w, v in sl_smooth.items()},
             **{f'top_bot_{w}': v for w, v in comp.items()},
             lag02=(dy02, dx02, c02), lag11=(dy11, dx11, c11))
    rows.append(r)
    print(f'\nQ{q}: B11 glint {r["glint11"]:.4f}, k(B8A/B12) {k:.2f}, k(B11/B12) {k11:.2f}; e8 std {r["e8_std"]:.2e} '
          f'= {r["e8_var_share"]:.2f} of the B8A texture variance; skew {r["e8_skew"]:+.2f}; '
          f'share below 60 m {r["fine_share"]:.2f}; corr(e8, B11 not explained by B12) {r["corr_e8_e11"]:+.2f}')
    print('  slope of the band texture on e8 (20 m): ' + '  '.join(f'B{w} {v:+.2f}' for w, v in sl.items()))
    print('  visible at the best lag (dy, dx):  ' + '  '.join(f'B{w} {v[0]:+.2f} ({v[1]:+d}, {v[2]:+d})' for w, v in sl_lag.items()))
    print('  same, 100 m smoothing:             ' + '  '.join(f'B{w} {v:+.2f}' for w, v in sl_smooth.items()))
    print('  top-bottom 1 % e8 composite / B8A: ' + '  '.join(f'B{w} {v:+.2f}' for w, v in comp.items()))
    print(f'  lag of the best correlation (dy, dx px; corr): B02 vs e8 ({dy02:+.2f}, {dx02:+.2f}; {c02:.2f}), '
          f'B11 vs e8 ({dy11:+.2f}, {dx11:+.2f}; {c11:.2f})')

# reference lag of the B02-B8A texture where the glint is dim (surface; L1C misregistration), for the parallax
dy0, dx0, c0 = xcorr_peak(g[865], g[490], quart[0])
print(f'\nreference B02 vs B8A texture lag, Q1: ({dy0:+.2f}, {dx0:+.2f}; corr {c0:.2f})')

# map
fig, ax = plt.subplots(1, 3, figsize=(18, 6.5))
rgb = np.dstack([toa[w] for w in (665, 560, 490)])
ax[0].imshow(np.clip(rgb / np.percentile(rgb, 99.5), 0, 1))
ax[0].set_title(f'{ss.SCENE} RGB')
qmap = np.full(ok.shape, np.nan)
for q, sel in enumerate(quart, 1):
    qmap[sel] = q
im = ax[1].imshow(qmap, cmap='viridis', interpolation='nearest')
plt.colorbar(im, ax=ax[1], shrink=0.7)
ax[1].set_title('B11 glint quartile')
kq = float(np.median(glint[865][ok] / glint[2190][ok]))
e8 = g[865] - kq * g[2190]
estd = np.sqrt(uniform_filter(np.where(ok & ~ext, e8, 0.) ** 2, 32) / np.maximum(uniform_filter((ok & ~ext).astype(float), 32), 1e-3))
estd[~ok] = np.nan
im = ax[2].imshow(estd, vmin=0, vmax=np.nanpercentile(estd, 99), cmap='magma')
plt.colorbar(im, ax=ax[2], shrink=0.7)
ax[2].set_title('std of e8 = B8A texture not explained by B12 (640 m)')
for a in ax:
    a.set_xticks([]), a.set_yticks([])
out = ss.OUT / 'b8a_whitecap_test.png'
fig.tight_layout()
fig.savefig(out, dpi=90)
print('saved', out)

# alternative to foam: sharpness (MTF) difference between the VNIR (B8A) and SWIR (B11, B12) detectors. B8A blurred by a
# Gaussian of sigma s (px) until its texture matches B12 best; then the B11 + B12 fit of the blurred B8A per quartile.
# Also the radially averaged power spectrum ratios B12/B11 and B8A/B12 (sharpness, at the same glint).
from scipy.ndimage import gaussian_filter  # noqa: E402
print('\nMTF test: e8 variance share and fitted f with B8A blurred by a Gaussian of sigma s px')
for s in (0., 0.3, 0.5, 0.7, 0.9):
    gb = g[865] if s == 0 else gaussian_filter(toa[865], s) - uniform_filter(gaussian_filter(toa[865], s), BOX)
    out = []
    for q, sel in enumerate(quart, 1):
        kk = float(np.median(glint[865][sel] / glint[2190][sel]))
        e = gb[sel] - kk * g[2190][sel]
        X = np.c_[g[1610][sel], g[2190][sel]]
        c, *_ = np.linalg.lstsq(X, gb[sel], rcond=None)
        out.append(f'Q{q} e8 {np.var(e) / np.var(gb[sel]):.2f} f {c[1] / (c[0] + c[1]):+.2f}')
    print(f'  s {s:.1f}: ' + '; '.join(out))


def psd(a, sel, n=256):
    """Mean 2-D power spectrum over n x n tiles fully inside sel, radially binned (cycles per px)."""
    acc, cnt = 0., 0
    for i in range(M, a.shape[0] - n - M, n):
        for j in range(M, a.shape[1] - n - M, n):
            if sel[i:i + n, j:j + n].all():
                t = a[i:i + n, j:j + n]
                acc = acc + np.abs(np.fft.fft2((t - t.mean()) * np.hanning(n)[:, None] * np.hanning(n)))**2
                cnt += 1
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing='ij')
    fr = np.hypot(fx, fy)
    bins = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
    return cnt, [float(np.mean(acc[(fr >= lo) & (fr < hi)])) for lo, hi in zip(bins[:-1], bins[1:])], bins


okx = ok & ~ext
cnt, p8, bins = psd(toa[865], okx)
_, p11, _ = psd(toa[1610], okx)
_, p12, _ = psd(toa[2190], okx)
_, p4, _ = psd(toa[665], okx)
print(f'\npower spectrum ratios ({cnt} tiles of 256 px fully on water), by spatial frequency (cycles/px):')
for i in range(len(p8)):
    print(f'  {bins[i]:.2f}-{bins[i + 1]:.2f}: B12/B11 {p12[i] / p11[i]:.3f}  B8A/B12 {p8[i] / p12[i]:.3f}  '
          f'B8A/B11 {p8[i] / p11[i]:.3f}  B04/B8A {p4[i] / p8[i]:.3f}')

# the extreme texture pixels: whitecap candidates (sparse, bright). Overall fitted f with and without them, then their
# spectral signature (texture of each band / B8A texture, B02-B04 at the 0-1 px offset of the best lag) and clustering.
from scipy.ndimage import label  # noqa: E402
print('\nextreme texture pixels (> 10 robust std in B8A, B11 or B12):')
for tag, sel in (('all', ok), ('without extremes', ok & ~ext)):
    X = np.c_[g[1610][sel], g[2190][sel]]
    c, *_ = np.linalg.lstsq(X, g[865][sel], rcond=None)
    print(f'  fitted f, {tag}: {c[1] / (c[0] + c[1]):+.3f} (c11 {c[0]:+.3f}, c12 {c[1]:+.3f})')
for q, sel in enumerate([ok & (glint[1610] >= qs[i]) & (glint[1610] <= qs[i + 1]) for i in range(4)], 1):
    print(f'  Q{q}: {(sel & ext).sum()} extreme pixels ({(sel & ext).sum() / sel.sum() * 1e3:.2f} per mil)')
lab, nlab = label(ok & ext, structure=np.ones((3, 3)))
sizes = np.bincount(lab.ravel())[1:]
print(f'  {nlab} clusters; size median {np.median(sizes):.0f} px, 90th percentile {np.percentile(sizes, 90):.0f}, '
      f'max {sizes.max()}')
for sign, name in ((1, 'positive B8A'), (-1, 'negative B8A')):
    s8 = ok & ext & (sign * g[865] > 0)
    vals = {w: float(np.mean(g[w][s8])) for w in WL}
    lagged = {w: float(np.mean(np.roll(g[w], (0, -1), (0, 1))[s8])) for w in (490, 560, 665)}
    print(f'  {name} ({s8.sum()} px): mean texture B8A {vals[865]:+.4f}; ratios to B8A: '
          + '  '.join(f'B{w} {vals[w] / vals[865]:+.2f}' for w in WL if w != 865)
          + '; visible shifted 1 px in x: ' + '  '.join(f'B{w} {v / vals[865]:+.2f}' for w, v in lagged.items()))
big = np.argsort(sizes)[::-1][:5] + 1
for b in big:
    yy, xx = np.nonzero(lab == b)
    vals = {w: float(np.mean(g[w][lab == b])) for w in WL}
    print(f'  cluster {b}: {sizes[b - 1]} px at row {yy.mean():.0f}, col {xx.mean():.0f}; texture '
          + '  '.join(f'B{w} {v:+.4f}' for w, v in vals.items()))
