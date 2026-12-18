"""Is the B8A texture not coherent with B12 at 100-400 m an additive aerosol (haze) signal?

Follows glint_b8a_striping_test.py: the B8A-B12 coherence deficit at 100-400 m (0.90; 0.93 offshore) is not noise, MTF,
aliasing nor striping. Hypothesis: an additive signal seen by B8A and not by B12 (aerosol path reflectance structure).
Partial (conditioned) cross spectra, per frequency bin over the 44 water tiles: the part of each band coherent with
B12 (the glint, 0.03 s from B8A) removed,
    S_ab.12 = S_ab - S_a12 S_12b / S_12,12
then the partial coherence of B8A with X (B02, B03, B04, B11) and the amplitude ratio of the shared component
|S_X8A.12| / S_8A8A.12 (texture of X per unit of B8A texture, TOA reflectance).
Expected ratios to B8A of the shared non-glint component:
    haze (path reflectance ~ lambda^-alpha, alpha 1-1.5): B02 1.8-2.4, B03 1.5-1.9, B04 1.3-1.5, B11 0.4-0.5
    water-leaving (sediment): peak at B03-B04 (B04 / B8A ~5-10), B11 0
    foam: B02-B04 ~1.5, B11 ~0.25 (Frouin et al. 1996), but sub-pixel and positive skew (rejected earlier)
B02-B04 are 10 m bands, averaged 2 x 2 to the 20 m grid. Also per tile: the B8A power not coherent with B12 at
100-400 m against the GRS aot550 and its variability in the tile.

    ~/.local/bin/runjob -m 12G -n glint_haze -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/glint_b8a_haze_test.py 55KDV_20161115'
"""
import glob
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402

BOX = 15
M = 3 * BOX
N = 256
BANDS = ('B02', 'B03', 'B04', 'B8A', 'B11', 'B12')
OTHERS = ('B02', 'B03', 'B04', 'B11')


def read(band):
    f = glob.glob(f'{ss.SAFE}/GRANULE/*/IMG_DATA/*_{band}.jp2')[0]
    with rasterio.open(f) as src:
        win = from_bounds(*ss.SUBSET[0], transform=src.transform)
        a = src.read(1, window=win).astype(float) / 1e4
    if a.shape[0] == 4500:                       # 10 m band: 2 x 2 mean to 20 m
        a = a.reshape(2250, 2, 2700, 2).mean((1, 3))
    return a


raw = {b: read(b) for b in BANDS}
l1c = ss.load_l1c(band_idx=[12])
off = xr.open_dataset(ss.OUT / 'off.nc')
water = np.isfinite(off.Rrs.sel(wl=865).values)
dj = ss.direction_jumps(l1c.prod, 2190) > 0.005
near = uniform_filter(np.pad(dj, ((0, 0), (0, 1))).astype(float), (1, 3 * BOX)) > 0
ok = water & ~near
ok &= uniform_filter(water.astype(float), 2 * BOX + 1) > 0.999
ok[:, :M] = ok[:, -M:] = False
ok[:M] = ok[-M:] = False
del l1c
aot = off.aot550.values if 'aot550' in off else None
aot_lp = uniform_filter(np.nan_to_num(aot, nan=np.nanmedian(aot)), 15) if aot is not None else None

tiles = [(i, j) for i in range(M, ok.shape[0] - N - M, N) for j in range(M, ok.shape[1] - N - M, N)
         if ok[i:i + N, j:j + N].all()]
han = np.hanning(N)[:, None] * np.hanning(N)[None, :]
fy, fx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing='ij')
fr = np.hypot(fx, fy)
BINS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
band_100_400 = (fr >= 0.05) & (fr < 0.2)

S = {}
per_tile = []
for i, j in tiles:
    F = {}
    for b in BANDS:
        a = raw[b][i:i + N, j:j + N]
        F[b] = np.fft.fft2((a - a.mean()) * han)
    for a in BANDS:
        for b in BANDS:
            S[a, b] = S.get((a, b), 0.) + F[a] * np.conj(F[b])
    # per tile: B8A power not coherent with B12 at 100-400 m (cross spectra smoothed over the band)
    s88 = (np.abs(F['B8A']) ** 2)[band_100_400].sum()
    s1212 = (np.abs(F['B12']) ** 2)[band_100_400].sum()
    s812 = (F['B8A'] * np.conj(F['B12']))[band_100_400].sum()
    s88c = s88 - np.abs(s812) ** 2 / s1212
    sl = (slice(i, i + N), slice(j, j + N))
    per_tile.append((s88c / np.sum(han ** 2) / band_100_400.sum(), 1 - np.abs(s812) ** 2 / (s88 * s1212),
                     np.nanmedian(aot[sl]) if aot is not None else np.nan,
                     np.nanstd(aot_lp[sl]) if aot is not None else np.nan,
                     np.median(raw['B12'][sl]), np.median(raw['B02'][sl])))


def cond(a, b, c='B12'):
    return S[a, b] - S[a, c] * S[c, b] / S[c, c]


hdr = '  '.join(f'{20 / hi:.0f}-{20 / lo:.0f} m' for lo, hi in zip(BINS[:-1], BINS[1:]))
print(f'{ss.SCENE}: {len(tiles)} tiles of {N} px fully on water')
print(f'\n{"per radial bin":44s} {hdr}')
rings = [(fr >= lo) & (fr < hi) for lo, hi in zip(BINS[:-1], BINS[1:])]
s88c = cond('B8A', 'B8A').real
row = [float((s88c[m] / S['B8A', 'B8A'].real[m]).mean()) for m in rings]
print(f'  {"B8A power share not coherent with B12":42s} ' + '  '.join(f'{v:9.3f}' for v in row))
for x in OTHERS:
    sxc = cond(x, x).real
    sx8c = cond(x, 'B8A')
    pc = np.abs(sx8c) ** 2 / (sxc * s88c)
    ratio = np.abs(sx8c) / s88c
    print(f'  {"partial coherence B8A-" + x + " given B12":42s} ' + '  '.join(f'{pc[m].mean():9.3f}' for m in rings))
    print(f'  {"  shared amplitude " + x + " / B8A":42s} ' + '  '.join(f'{np.median(ratio[m]):9.2f}' for m in rings))
# for reference, the same without conditioning (plain coherence with B8A)
for x in OTHERS:
    c = np.abs(S[x, 'B8A']) ** 2 / (S[x, x].real * S['B8A', 'B8A'].real)
    print(f'  {"plain coherence B8A-" + x:42s} ' + '  '.join(f'{c[m].mean():9.3f}' for m in rings))

pt = np.array(per_tile)
print('\nper tile, 100-400 m: B8A power not coherent with B12 (variance per bin) and share, vs tile medians (Spearman)')
print(f'  incoherent power: median {np.median(pt[:, 0]):.2e}, range {pt[:, 0].min():.2e}-{pt[:, 0].max():.2e}; '
      f'share median {np.median(pt[:, 1]):.3f}')
for k, name in ((2, 'GRS aot550 median'), (3, 'GRS aot550 std (300 m)'), (4, 'B12 level (glint)'), (5, 'B02 level')):
    if np.all(np.isnan(pt[:, k])):
        continue
    for c, what in ((0, 'power'), (1, 'share')):
        r, p = spearmanr(pt[:, c], pt[:, k])
        print(f'  incoherent {what:<6s} vs {name:<24s} rho {r:+.2f} (p {p:.3f})')
