"""Can aliasing explain the B8A-B12 glint texture coherence loss at 40-200 m (0.81 at 100-200 m, 0.41 at 40-50 m)?

Follows glint_b8a_mtf_test.py (MTF ratio explains the B8A power excess, not the coherence loss). The 20 m bands alias
the glint texture between 20 and 40 m; the 10 m band B08 (842 nm) resolves it. Simulation from the L1C B08 at 10 m:
  - B08 filtered to the 20 m MTF of B8A and of B12 (Gaussian per axis on the in-flight values at Nyquist; transfer
    MTF_b(20 m) / MTF_B08(10 m) < 1 everywhere, so the B08 noise is not amplified);
  - sampled at 20 m with a sampling offset delta (in 20 m px, both axes) between the two simulated bands, then shifted
    back by delta (Fourier, which restores the in-band signal only: the aliased part of order m keeps a phase 2 pi m delta);
  - alias-free versions: ideal low-pass at the 20 m Nyquist before the sampling.
The coherence of the simulated pair is the coherence aliasing alone leaves (B08 noise and time are common to both
simulated bands); 'incoherent aliasing' (delta varying in the scene): |S(clean 8A, clean 12)|^2 / (S(8A) S(12)).
Compared with the measured B8A-B12 coherence (raw L1C jp2), same tiles.
MTF at Nyquist (S2A in flight, Gascon et al. 2017 Figs 41-42, p. 54): B08 ACT 0.235 ALT 0.23 (at the 10 m Nyquist),
B8A 0.33 / 0.30, B12 0.215 / 0.205.

    ~/.local/bin/runjob -m 14G -n glint_alias -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/glint_b8a_aliasing_test.py 55KDV_20161115'
"""
import glob
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402

MTF_N = {'B08': dict(act=0.235, alt=0.23), 'B8A': dict(act=0.33, alt=0.30), 'B12': dict(act=0.215, alt=0.205)}
BOX = 15
M = 3 * BOX
N = 256                         # tile at 20 m


def read(band):
    f = glob.glob(f'{ss.SAFE}/GRANULE/*/IMG_DATA/*_{band}.jp2')[0]
    with rasterio.open(f) as src:
        win = from_bounds(*ss.SUBSET[0], transform=src.transform)
        return src.read(1, window=win).astype(float) / 1e4


b08 = read('B08')
raw = {b: read(b) for b in ('B8A', 'B11', 'B12')}
print(f'{ss.SCENE}: B08 {b08.shape} at 10 m, B8A {raw["B8A"].shape} at 20 m')

# water mask and pixel selection as in the other scripts (20 m grid of the GRS run)
l1c = ss.load_l1c(band_idx=[12])
off = xr.open_dataset(ss.OUT / 'off.nc')
water = np.isfinite(off.Rrs.sel(wl=865).values)
assert water.shape == raw['B8A'].shape, (water.shape, raw['B8A'].shape)
dj = ss.direction_jumps(l1c.prod, 2190) > 0.005
near = uniform_filter(np.pad(dj, ((0, 0), (0, 1))).astype(float), (1, 3 * BOX)) > 0
ok = water & ~near
ok &= uniform_filter(water.astype(float), 2 * BOX + 1) > 0.999
ok[:, :M] = ok[:, -M:] = False
ok[:M] = ok[-M:] = False
del l1c


def gauss_mtf(f, mtf_n, f_nyq):
    return np.exp(np.log(mtf_n) * (np.abs(f) / f_nyq) ** 2)


# 10 m spectra; frequencies in cycles per 20 m px (10 m Nyquist = 1)
a10 = np.where(np.isfinite(b08) & (b08 > 0), b08, np.nanmedian(b08))
ny, nx = a10.shape
fy = np.fft.fftfreq(ny, d=0.5)[:, None]
fx = np.fft.rfftfreq(nx, d=0.5)[None, :]
F10 = np.fft.rfft2(a10)
mtf08 = gauss_mtf(fy, MTF_N['B08']['alt'], 1.) * gauss_mtf(fx, MTF_N['B08']['act'], 1.)
inband = (np.abs(fy) <= 0.5) & (np.abs(fx) <= 0.5)


def shift_fourier(a, dy, dx, d=1.):
    """Shift a by (dy, dx) of its own px (Fourier, periodic)."""
    ky = np.fft.fftfreq(a.shape[0])[:, None]
    kx = np.fft.rfftfreq(a.shape[1])[None, :]
    return np.fft.irfft2(np.fft.rfft2(a) * np.exp(-2j * np.pi * (ky * dy + kx * dx)), s=a.shape)


def simulate(band, delta, clean=False):
    h = gauss_mtf(fy, MTF_N[band]['alt'], 0.5) * gauss_mtf(fx, MTF_N[band]['act'], 0.5) / mtf08
    if clean:
        h = h * inband
    a = np.fft.irfft2(F10 * h, s=a10.shape)
    if delta:
        a = shift_fourier(a, -2 * delta, -2 * delta)      # sampling at +delta (20 m px) = shift of 2 delta at 10 m
    a20 = a[::2, ::2]
    return shift_fourier(a20, delta, delta) if delta else a20


tiles = [(i, j) for i in range(M, ok.shape[0] - N - M, N) for j in range(M, ok.shape[1] - N - M, N)
         if ok[i:i + N, j:j + N].all()]
han = np.hanning(N)[:, None] * np.hanning(N)[None, :]
kfy, kfx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing='ij')
fr = np.hypot(kfx, kfy)
BINS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]


def spectra(a, b):
    Saa = Sbb = Sab = 0.
    for i, j in tiles:
        ta, tb = a[i:i + N, j:j + N], b[i:i + N, j:j + N]
        A = np.fft.fft2((ta - ta.mean()) * han)
        B = np.fft.fft2((tb - tb.mean()) * han)
        Saa, Sbb, Sab = Saa + np.abs(A) ** 2, Sbb + np.abs(B) ** 2, Sab + A * np.conj(B)
    return Saa, Sbb, Sab


def coh_bins(Saa, Sbb, Sab):
    c = np.abs(Sab) ** 2 / (Saa * Sbb)
    return [float(c[(fr >= lo) & (fr < hi)].mean()) for lo, hi in zip(BINS[:-1], BINS[1:])]


print(f'{len(tiles)} tiles of {N} px (20 m) fully on water')
rows = {}
rows['measured B8A-B12 (L1C)'] = coh_bins(*spectra(raw['B8A'], raw['B12']))
for delta in (0., 0.25, 0.5):
    s8, s12 = simulate('B8A', 0.), simulate('B12', delta)
    rows[f'simulated, delta {delta:.2f} px'] = coh_bins(*spectra(s8, s12))
c8, c12 = simulate('B8A', 0., clean=True), simulate('B12', 0., clean=True)
S8, S12, _ = spectra(simulate('B8A', 0.), simulate('B12', 0.))
_, _, Sc = spectra(c8, c12)
c = np.abs(Sc) ** 2 / (S8 * S12)
rows['simulated, incoherent aliasing'] = [float(c[(fr >= lo) & (fr < hi)].mean()) for lo, hi in zip(BINS[:-1], BINS[1:])]
# aliased power share of each simulated band
for band in ('B8A', 'B12'):
    Sa, Sc_, _ = spectra(simulate(band, 0.), simulate(band, 0., clean=True))
    rows[f'aliased power share {band}'] = [float(1 - Sc_[(fr >= lo) & (fr < hi)].sum() / Sa[(fr >= lo) & (fr < hi)].sum())
                                           for lo, hi in zip(BINS[:-1], BINS[1:])]
# B08 power beyond the 20 m Nyquist: share of the B08 texture variance at 20-40 m (MTF of B08 removed)
P = np.abs(F10) ** 2
P[0, 0] = 0
fr10 = np.hypot(fy, fx)
share = P[(fr10 > 0.5) & (fr10 <= 1.)].sum() / P[(fr10 > 0.02) & (fr10 <= 1.)].sum()
Pc = P / mtf08 ** 2
share_c = Pc[(fr10 > 0.5) & (fr10 <= 1.)].sum() / Pc[(fr10 > 0.02) & (fr10 <= 1.)].sum()
print(f'B08 (whole subset): power at 20-40 m wavelength = {share:.2f} of the 20 m - 1 km texture power '
      f'({share_c:.2f} with the B08 MTF removed, noise amplified)')

print('\ncoherence per radial bin (wavelength):')
hdr = '  '.join(f'{1 / hi * 20:.0f}-{1 / lo * 20:.0f} m' for lo, hi in zip(BINS[:-1], BINS[1:]))
print(f'  {"":34s} {hdr}')
for k, v in rows.items():
    print(f'  {k:<34s} ' + '  '.join(f'{x:9.3f}' for x in v))

# per-tile coherence at 100-400 m against the water-leaving signal (sediment seen by B8A, not by B12), glint, land
from scipy.ndimage import distance_transform_edt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
rrs865 = off.Rrs.sel(wl=865).values
rrs665 = off.Rrs.sel(wl=665).values
dland = distance_transform_edt(water) * 0.02          # km
band = (fr >= 0.05) & (fr < 0.2)


def coh_tile(a, b, sl):
    A = np.fft.fft2((a[sl] - a[sl].mean()) * han)
    B = np.fft.fft2((b[sl] - b[sl].mean()) * han)
    return float(np.abs((A * np.conj(B))[band].sum()) ** 2 / ((np.abs(A) ** 2)[band].sum() * (np.abs(B) ** 2)[band].sum()))


tab = []
for i, j in tiles:
    sl = (slice(i, i + N), slice(j, j + N))
    tab.append((coh_tile(raw['B8A'], raw['B12'], sl), coh_tile(raw['B11'], raw['B12'], sl), np.nanmedian(rrs865[sl]),
                np.nanmedian(rrs665[sl]), np.median(raw['B12'][sl]), np.median(dland[sl]), i, j))
tab = np.array(tab)


def partial_spearman(x, y, z):
    """Spearman correlation of x and y with the rank of z regressed out of both."""
    from scipy.stats import rankdata
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1])


print('\nper tile (100-400 m): coherence vs tile medians; Spearman rank correlation (partial: B12 level, i.e. glint, removed)')
for c, pair in ((0, 'B8A-B12'), (1, 'B11-B12')):
    print(f'  coherence {pair}: median {np.median(tab[:, c]):.3f}, range {tab[:, c].min():.3f}-{tab[:, c].max():.3f}')
    for k, name in ((2, 'Rrs 865 (GRS off)'), (3, 'Rrs 665 (GRS off)'), (4, 'B12 level (glint)'), (5, 'distance to land')):
        r, p = spearmanr(tab[:, c], tab[:, k])
        pr = '' if k == 4 else f'; partial {partial_spearman(tab[:, c], tab[:, k], tab[:, 4]):+.2f}'
        print(f'    {name:<20s} rho {r:+.2f} (p {p:.3f}){pr}')
r, p = spearmanr(tab[:, 2], tab[:, 5])
print(f'  Rrs 865 vs distance to land: rho {r:+.2f} (p {p:.3f})')
order = np.argsort(tab[:, 0])
print('  lowest / highest B8A-B12 coherence tiles: coh 8A-12, coh 11-12, Rrs865, Rrs665, dland km, row, col')
for o in list(order[:4]) + list(order[-4:]):
    t = tab[o]
    print(f'   {t[0]:.3f}  {t[1]:.3f}  {t[2]:+.1e}  {t[3]:.1e}  {t[5]:5.1f}  {t[6]:.0f}  {t[7]:.0f}')
