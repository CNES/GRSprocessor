"""Is the glint texture not shared by B8A and B12 (100-400 m) in B8A or in B12?

Follows glint_b8a_haze_test.py: the B8A-B12 coherence deficit (0.90 at 200-400 m, 0.81 at 100-200 m) is not noise, MTF,
aliasing, striping nor haze, and coherence alone cannot tell which band holds the non-shared part. Model per frequency
bin: X_b = G + U_b, G the glint pattern (B8A and B12 0.03 s apart: same G), U_b specific to band b, independent between
bands. With s_b = P_G / (P_G + P_Ub) the glint share of band b:
    coh(8A, 12) = s_8A s_12        coh(w, 8A) / coh(w, 12) = s_8A / s_12   for any witness band w
(the witness time lag and MTF cancel in the ratio, as long as its own U_w is independent of U_8A and U_12).
Witnesses: VNIR on the B8A focal plane, B05 (0.79 s from B8A), B06 (0.53 s), B07 (0.27 s); SWIR on the B12 focal plane,
B11 (0.59 s). Same answer from all: band-specific signal; VNIR and SWIR witnesses disagreeing: a signal common to a
focal plane (it then biases the ratio towards the band of the witness's own plane).

    ~/.local/bin/runjob -m 12G -n glint_spec -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/glint_b8a_b12_specific.py 55KDV_20161115'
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

BOX = 15
M = 3 * BOX
N = 256
BANDS = ('B05', 'B06', 'B07', 'B8A', 'B11', 'B12')
WITNESS = ('B05', 'B06', 'B07', 'B11')
T = {'B05': 1.269, 'B06': 1.525, 'B07': 1.79, 'B8A': 2.055, 'B11': 1.468, 'B12': 2.085}


def read(band):
    f = glob.glob(f'{ss.SAFE}/GRANULE/*/IMG_DATA/*_{band}.jp2')[0]
    with rasterio.open(f) as src:
        win = from_bounds(*ss.SUBSET[0], transform=src.transform)
        return src.read(1, window=win).astype(float) / 1e4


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

tiles = [(i, j) for i in range(M, ok.shape[0] - N - M, N) for j in range(M, ok.shape[1] - N - M, N)
         if ok[i:i + N, j:j + N].all()]
han = np.hanning(N)[:, None] * np.hanning(N)[None, :]
fy, fx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing='ij')
fr = np.hypot(fx, fy)
BINS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
rings = [(fr >= lo) & (fr < hi) for lo, hi in zip(BINS[:-1], BINS[1:])]

S = {}
for i, j in tiles:
    F = {b: np.fft.fft2((raw[b][i:i + N, j:j + N] - raw[b][i:i + N, j:j + N].mean()) * han) for b in BANDS}
    for a in BANDS:
        for b in BANDS:
            S[a, b] = S.get((a, b), 0.) + F[a] * np.conj(F[b])


def coh(a, b):
    c = np.abs(S[a, b]) ** 2 / (S[a, a].real * S[b, b].real)
    return np.array([c[m].mean() for m in rings])


hdr = '  '.join(f'{20 / hi:.0f}-{20 / lo:.0f} m' for lo, hi in zip(BINS[:-1], BINS[1:]))
print(f'{ss.SCENE}: {len(tiles)} tiles of {N} px fully on water (coherence floor ~{1 / len(tiles):.3f})')
print(f'\n{"coherence per bin":40s} {hdr}')
c812 = coh('B8A', 'B12')
print(f'  {"B8A-B12 (0.03 s)":38s} ' + '  '.join(f'{v:9.3f}' for v in c812))
for w in WITNESS:
    for b in ('B8A', 'B12'):
        print(f'  {w}-{b} ({abs(T[w] - T[b]):.2f} s){"":24s} ' + '  '.join(f'{v:9.3f}' for v in coh(w, b)))
print(f'  {"B05-B07 (VNIR pair, 0.52 s)":38s} ' + '  '.join(f'{v:9.3f}' for v in coh('B05', 'B07')))
print(f'  {"B06-B07 (VNIR pair, 0.27 s)":38s} ' + '  '.join(f'{v:9.3f}' for v in coh('B06', 'B07')))

print(f'\n{"glint share s (1 - s: band-specific)":40s} {hdr}')
for w in WITNESS:
    r = coh(w, 'B8A') / coh(w, 'B12')
    s8 = np.sqrt(c812 * r)
    s12 = np.sqrt(c812 / r)
    sw = coh(w, 'B8A') / s8
    print(f'  witness {w}: s_8A{"":21s} ' + '  '.join(f'{v:9.3f}' for v in s8))
    print(f'  {"":17s}s_12{"":21s} ' + '  '.join(f'{v:9.3f}' for v in s12))
    print(f'  {"":17s}witness coherence with G' + '  '.join(f'{v:9.3f}' for v in sw))
