"""Does the VNIR/SWIR MTF difference explain the B8A glint texture that B11 + B12 do not reproduce?

Follows glint_b8a_whitecap_test.py: B8A has 2-4x more power than B12 at 0.3-0.5 cycles/px, beyond the glint ratio
squared (1.7), and a Gaussian blur of B8A did not help. Here the in-flight MTF of S2A (Gascon et al. 2017, Remote Sens.
9, 584, Figures 41-42, p. 54, bars read to ~0.02; mean of the "other methods" and edge-method values) at Nyquist:
    across track B8A 0.33, B11 0.18, B12 0.215;  along track B8A 0.30, B11 0.195, B12 0.205
(the L1 deconvolution is not activated for S2A, Gascon et al. 2017 section 3.2). Two shapes fitted to the Nyquist value
per axis: Gaussian exp(-a f^2), and detector sinc(f) x Gaussian (sinc(0.5) = 0.637). Rows taken as along track
(the track is ~10 deg from the image columns at 55KDV; the ALT and ACT ratios differ little).
Tests:
  1. cross spectra on 256 px tiles fully on water: coherence B8A-B12, B11-B12, B8A-B11 and the gain |S(12,8A)| / S(8A,8A)
     against k MTF12/MTF8A per frequency (an MTF difference changes the gain, not the coherence).
  2. B8A (and B11) filtered to the B12 MTF, then the B11 + B12 fit (fitted f against the timing 0.95) and the B8A
     texture not explained by B12, per B11 glint quartile.
  3. white-noise floor (spec SNR, sigma 5e-4) against the power per frequency band.

    ~/.local/bin/runjob -m 12G -n glint_mtf -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/glint_b8a_mtf_test.py 55KDV_20161115'
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402

WL = (865, 1610, 2190)
T = {865: 2.055, 1610: 1.468, 2190: 2.085}
F_TIME = (T[865] - T[1610]) / (T[2190] - T[1610])
MTF_N = {865: dict(act=0.33, alt=0.30), 1610: dict(act=0.18, alt=0.195), 2190: dict(act=0.215, alt=0.205)}
BOX = 15
M = 3 * BOX
NOISE = 5e-4

l1c = ss.load_l1c(band_idx=[8, 11, 12])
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


def mtf1d(f, mtf_n, shape):
    f = np.abs(f)
    if shape == 'gauss':
        return np.exp(np.log(mtf_n) * (f / 0.5) ** 2)
    det = np.sinc(f)                       # numpy sinc(x) = sin(pi x) / (pi x): detector of 1 px
    return det * np.exp(np.log(mtf_n / np.sinc(0.5)) * (f / 0.5) ** 2)


def mtf2d(w, shape, ny, nx):
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.rfftfreq(nx)[None, :]
    return mtf1d(fy, MTF_N[w]['alt'], shape) * mtf1d(fx, MTF_N[w]['act'], shape)


def to_mtf(a, w_from, w_to, shape):
    ny, nx = a.shape
    h = mtf2d(w_to, shape, ny, nx) / mtf2d(w_from, shape, ny, nx)
    return np.fft.irfft2(np.fft.rfft2(a) * h, s=a.shape)


def hp(a):
    return a - uniform_filter(a, BOX)


lp = {w: uniform_filter(a, BOX) for w, a in toa.items()}
floor = {w: np.percentile(lp[w][ok], 0.5) for w in WL}
glint = {w: np.maximum(lp[w] - floor[w], 1e-4) for w in WL}
qs = np.percentile(glint[1610][ok], [0, 25, 50, 75, 100])
quart = [ok & (glint[1610] >= qs[i]) & (glint[1610] <= qs[i + 1]) for i in range(4)]
k_all = float(np.median(glint[865][ok] / glint[2190][ok]))
print(f'{ss.SCENE}: {ok.sum()} pixels; glint ratio B8A/B12 {k_all:.2f}; time interpolation f {F_TIME:.3f}')
for shape in ('gauss', 'sinc_gauss'):
    print(f'  MTF B12/B8A, {shape}: ' + '  '.join(
        f'f {f:.2f}: alt {mtf1d(f, MTF_N[2190]["alt"], shape) / mtf1d(f, MTF_N[865]["alt"], shape):.2f} '
        f'act {mtf1d(f, MTF_N[2190]["act"], shape) / mtf1d(f, MTF_N[865]["act"], shape):.2f}' for f in (0.1, 0.25, 0.5)))

# 1. cross spectra
N = 256
han = np.hanning(N)[:, None] * np.hanning(N)[None, :]
S = {}
cnt = 0
for i in range(M, ok.shape[0] - N - M, N):
    for j in range(M, ok.shape[1] - N - M, N):
        if ok[i:i + N, j:j + N].all():
            F = {}
            for w in WL:
                t = toa[w][i:i + N, j:j + N]
                F[w] = np.fft.fft2((t - t.mean()) * han)
            for a, b in ((865, 865), (1610, 1610), (2190, 2190), (2190, 865), (2190, 1610), (1610, 865)):
                S[a, b] = S.get((a, b), 0.) + F[a] * np.conj(F[b])
            cnt += 1
norm = cnt * np.sum(han ** 2)          # P = |F|^2 / sum(w^2): white noise of variance s^2 gives s^2 per bin
fy, fx = np.meshgrid(np.fft.fftfreq(N), np.fft.fftfreq(N), indexing='ij')
fr = np.hypot(fx, fy)
bins = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
print(f'\n1. cross spectra over {cnt} tiles of {N} px fully on water (radial frequency, cycles/px)')
print('   coh: coherence over the ring (phase of a sub-pixel shift varies around the ring and lowers it); coh/bin: per '
      'frequency bin over the tiles, then averaged (immune to a constant shift)')
print('   band       coh 8A-12  coh/bin 8A-12  coh/bin 11-12  coh/bin 8A-11 | gain 12<-8A  amplitude ratio  '
      'expected MTF12/MTF8A / k | power B8A, B11, B12 (1e-8)  noise/power B12')
cohbin = lambda a, b: np.abs(S[a, b]) ** 2 / (S[a, a].real * S[b, b].real)  # noqa: E731
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (fr >= lo) & (fr < hi)
    c = {key: v[m].sum() for key, v in S.items()}
    coh = lambda a, b: float(np.abs(c[a, b]) ** 2 / (c[a, a].real * c[b, b].real))  # noqa: E731
    gain = float(np.abs(c[2190, 865]) / c[865, 865].real)
    fm = 0.5 * (lo + hi)
    exp_g = [1 / k_all * mtf1d(fm, (MTF_N[2190]['alt'] + MTF_N[2190]['act']) / 2, s)
             / mtf1d(fm, (MTF_N[865]['alt'] + MTF_N[865]['act']) / 2, s) for s in ('gauss', 'sinc_gauss')]
    pw = {w: float(S[w, w][m].real.mean() / norm) for w in WL}
    print(f'   {lo:.2f}-{hi:.2f}  {coh(2190, 865):9.3f}  {cohbin(2190, 865)[m].mean():13.3f}  '
          f'{cohbin(2190, 1610)[m].mean():13.3f}  {cohbin(1610, 865)[m].mean():13.3f} | {gain:10.3f}  '
          f'{np.sqrt(pw[2190] / pw[865]):15.3f}  {exp_g[0]:24.3f} | {pw[865] * 1e8:7.2f} {pw[1610] * 1e8:7.2f} '
          f'{pw[2190] * 1e8:7.2f}  {NOISE ** 2 / pw[2190]:.2f}')

# 2. B8A and B11 filtered to the B12 MTF, then the fits
print(f'\n2. fits with B8A (and B11) filtered to the B12 MTF; f fitted (timing {F_TIME:.2f}), '
      'e8 = B8A texture not explained by B12 (variance share)')
for shape in (None, 'gauss', 'sinc_gauss'):
    for b11_too in ((False, True) if shape else (False,)):
        g8 = hp(toa[865] if shape is None else to_mtf(toa[865], 865, 2190, shape))
        g11 = hp(toa[1610] if not b11_too else to_mtf(toa[1610], 1610, 2190, shape))
        g12 = hp(toa[2190])
        out = []
        for tag, sel in [('all', ok)] + [(f'Q{q}', s) for q, s in enumerate(quart, 1)]:
            for norm_tag, nrm in (('raw', None), ('norm', True)):
                y, x11, x12 = g8[sel], g11[sel], g12[sel]
                if nrm:
                    y, x11, x12 = y / glint[865][sel], x11 / glint[1610][sel], x12 / glint[2190][sel]
                c, *_ = np.linalg.lstsq(np.c_[x11, x12], y, rcond=None)
                if not nrm:
                    kk = float(np.median(glint[865][sel] / glint[2190][sel]))
                    e = np.var(y - kk * x12) / np.var(y)
                    out.append(f'{tag} f {c[1] / (c[0] + c[1]):+.2f} e8 {e:.2f}')
                else:
                    out[-1] += f' (norm f {c[1] / (c[0] + c[1]):+.2f})'
        name = 'no filter' if shape is None else f'{shape}{" + B11" if b11_too else ""}'
        print(f'  {name:<18s} ' + '; '.join(out))
