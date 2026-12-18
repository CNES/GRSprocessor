"""Do detector striping residuals (equalization, constant along track) explain the B8A-B12 coherence deficit?

Follows glint_b8a_aliasing_test.py: at 100-400 m the B8A-B12 coherence is 0.81-0.90 (best offshore tiles 0.93) while
aliasing, noise and MTF allow ~0.995. Stripes are constant along track: in the 2-D spectrum they lie on the line of zero
along-track frequency. Tests on the same 44 water tiles (256 px, raw L1C jp2):
  1. track direction from the detector boundaries (direction jumps of B12, principal axis of each boundary);
  2. coherence per frequency bin with the bins near zero along-track frequency left out (wedge of +-w bins; the Hann
     window spreads a stripe over ~+-2 bins);
  3. stripe amplitude: texture averaged along track (rotated frame) into an across-track profile, separately on the two
     along-track halves of each tile; stripes repeat between halves, glint does not: covariance of the half-profiles
     = stripe variance, per band, and the B8A-B12 / B11-B12 correlation of the stripes.

    ~/.local/bin/runjob -m 12G -n glint_stripe -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/glint_b8a_striping_test.py 55KDV_20161115'
"""
import glob
import sys
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from rasterio.windows import from_bounds
from scipy.ndimage import label, map_coordinates, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402

BOX = 15
M = 3 * BOX
N = 256
BANDS = ('B8A', 'B11', 'B12')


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

# 1. track direction: principal axis of each long detector boundary
djp = np.pad(dj, ((0, 0), (0, ok.shape[1] - dj.shape[1])))
lab, n = label(djp, structure=np.ones((3, 3)))
angles, weights = [], []
for k in range(1, n + 1):
    y, x = np.nonzero(lab == k)
    if len(y) < 500:
        continue
    c = np.cov(np.c_[y, x].T)
    w, v = np.linalg.eigh(c)
    vy, vx = v[:, 1]
    angles.append(np.degrees(np.arctan2(vx, vy)))   # angle of the boundary from the image rows axis (columns direction)
    weights.append(len(y))
angles = np.array([(a + 90) % 180 - 90 for a in angles])
theta = float(np.average(angles, weights=weights))
print(f'{ss.SCENE}: {len(angles)} detector boundaries, track angle from the image columns {theta:+.2f} deg '
      f'(spread {np.ptp(angles):.2f} deg)')

tiles = [(i, j) for i in range(M, ok.shape[0] - N - M, N) for j in range(M, ok.shape[1] - N - M, N)
         if ok[i:i + N, j:j + N].all()]
han = np.hanning(N)[:, None] * np.hanning(N)[None, :]
fy, fx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing='ij')
t = np.radians(theta)
# unit vector along track in (y, x): (cos t, sin t); along-track frequency = projection of (fy, fx)
f_along = fy * np.cos(t) + fx * np.sin(t)
fr = np.hypot(fx, fy)
BINS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]

S = {}
for i, j in tiles:
    F = {}
    for b in BANDS:
        a = raw[b][i:i + N, j:j + N]
        F[b] = np.fft.fft2((a - a.mean()) * han)
    for a, b in (('B8A', 'B8A'), ('B11', 'B11'), ('B12', 'B12'), ('B8A', 'B12'), ('B11', 'B12')):
        S[a, b] = S.get((a, b), 0.) + F[a] * np.conj(F[b])
coh = {p: np.abs(S[p]) ** 2 / (S[p[0], p[0]].real * S[p[1], p[1]].real) for p in (('B8A', 'B12'), ('B11', 'B12'))}

print(f'\n2. coherence per bin over {len(tiles)} tiles, bins with |f_along| < w/{N} left out '
      '(wavelength bands; wedge share = fraction of the band power in the wedge, B8A)')
hdr = '  '.join(f'{20 / hi:.0f}-{20 / lo:.0f} m' for lo, hi in zip(BINS[:-1], BINS[1:]))
print(f'  {"":30s} {hdr}')
for w in (0, 1, 2, 3, 5):
    for p in (('B8A', 'B12'), ('B11', 'B12')):
        vals = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = (fr >= lo) & (fr < hi) & (np.abs(f_along) >= w / N)
            vals.append(coh[p][m].mean())
        print(f'  {p[0]}-{p[1]}, w {w}{"":20s} ' + '  '.join(f'{v:9.3f}' for v in vals))
# coherence inside the wedge only, and the power excess there
for p in (('B8A', 'B12'),):
    vals, exc = [], []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        ring = (fr >= lo) & (fr < hi)
        m = ring & (np.abs(f_along) < 2 / N)
        vals.append(coh[p][m].mean())
        exc.append(S['B8A', 'B8A'].real[m].mean() / S['B8A', 'B8A'].real[ring & ~m].mean())
    print(f'  {"B8A-B12 inside |f_along| < 2 bins":30s} ' + '  '.join(f'{v:9.3f}' for v in vals))
    print(f'  {"B8A power wedge / rest of ring":30s} ' + '  '.join(f'{v:9.2f}' for v in exc))
    exc12 = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        ring = (fr >= lo) & (fr < hi)
        m = ring & (np.abs(f_along) < 2 / N)
        exc12.append(S['B12', 'B12'].real[m].mean() / S['B12', 'B12'].real[ring & ~m].mean())
    print(f'  {"B12 power wedge / rest of ring":30s} ' + '  '.join(f'{v:9.2f}' for v in exc12))

# 3. stripe amplitude from along-track profiles in the rotated frame (2 halves of 128 px along track)
print('\n3. along-track profiles (rotated frame, 300 m high-pass, 2 halves of 128 px along track per tile)')
L = 180                                         # px across in the rotated frame (inside the tile with the rotation)
ua, uc = np.cos(t), np.sin(t)                   # along-track unit (y, x)
res = {b: [] for b in BANDS}
for i, j in tiles:
    cy, cx = i + N / 2, j + N / 2
    s_al = np.arange(-90, 90)                   # along-track samples
    s_ac = np.arange(-L // 2, L // 2)
    A, C = np.meshgrid(s_al, s_ac, indexing='ij')
    yy = cy + A * ua - C * uc
    xx = cx + A * uc + C * ua
    for b in BANDS:
        img = raw[b] - uniform_filter(raw[b], BOX)
        r = map_coordinates(img, [yy, xx], order=1)
        res[b].append((r[:90].mean(0), r[90:].mean(0), r))
var_stripe, var_tex = {}, {}
for b in BANDS:
    h1 = np.array([x[0] - x[0].mean() for x in res[b]])
    h2 = np.array([x[1] - x[1].mean() for x in res[b]])
    var_stripe[b] = float(np.mean(h1 * h2))                     # covariance of the halves = repeatable (stripe) variance
    var_tex[b] = float(np.mean([x[2].var() for x in res[b]]))
    print(f'  {b}: half-profile correlation {np.corrcoef(h1.ravel(), h2.ravel())[0, 1]:+.3f}; stripe std '
          f'{np.sqrt(max(var_stripe[b], 0)):.2e} vs texture std {np.sqrt(var_tex[b]):.2e} '
          f'(stripe variance share {max(var_stripe[b], 0) / var_tex[b]:.4f})')
for a, b in (('B8A', 'B12'), ('B11', 'B12'), ('B8A', 'B11')):
    pa = np.array([0.5 * (x[0] + x[1]) for x in res[a]])
    pb = np.array([0.5 * (x[0] + x[1]) for x in res[b]])
    pa -= pa.mean(1, keepdims=True)
    pb -= pb.mean(1, keepdims=True)
    print(f'  profile correlation {a}-{b}: {np.corrcoef(pa.ravel(), pb.ravel())[0, 1]:+.3f}')
