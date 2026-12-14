"""Build research/glint_image_vs_coxmunk.ipynb: a Sentinel-2 glint scene next to its coxmunk simulation.

Run:  python research/make_glint_image_vs_coxmunk.py
then execute it with research/run_nb.sh (memory-capped).
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r'''
# Sentinel-2 sunglint image against the coxmunk simulation

The Level-1C image of a glint scene is compared with the sunglint simulated by the `coxmunk` package
(>= 1.6) on the **same per-pixel and per-band geometry** (solar zenith, viewing zenith and relative azimuth of
each band, which differ between the odd and even detectors: the stripes of Fougnie et al., 2016).

Two slope statistics are compared, the same as the `slope_stats` option of `Kernel.p_slope`:

* `cm_iso`: isotropic Cox-Munk Gaussian, mean square slope $(U + 0.586)/195.3$;
* `s2_aeronet_2026`: Gaussian core $0.003 + 0.0035\,U$ plus 10 % of wide slopes of MSS 0.08.

Sections:

1. the image (RGB, B8A, B12) and the detector boundaries;
2. the geometry (facet tilt) and the CAMS wind;
3. the coxmunk glint at the B12 geometry for both statistics;
4. a two-parameter TOA model, $\rho_{TOA}(B12) \approx a + b\,\rho_g$, fitted on the water pixels: images,
   residuals, scatter;
5. the jumps of the glint at the detector boundaries, observed and simulated (Fougnie et al. 2016, Eq. 5);
6. the GRSprocessor sunglint `BRDFg` of the runs off / iso / mix (`research/slope_stats.py`) against coxmunk;
7. what `p_slope` and the slope statistics change in the products: AOT, Rrs maps, profiles and detector jumps.

Conventions: `raa = (vaa - saa) % 360` (GRSdriver), 180 deg when the Sun and the sensor are in opposition,
the same as `azi` in coxmunk. The refractive index of sea water is 1.2995 at 2190 nm
(`coxmunk.water.refractive_index`, Harmel et al. 2018 composite, 20 °C, 33 PSU; the coxmunk default 1.334 gives
about 20 % more glint near nadir).
''')

code(r'''
import glob
import sys
from pathlib import Path

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

REPO = Path.cwd().parent if Path.cwd().name == 'research' else Path.cwd()
sys.path.insert(0, str(REPO))          # GRSprocessor of this worktree first (not site-packages)
sys.path.insert(1, str(REPO.parent / 'GRSdriver_2.2.0'))   # pinned GRSdriver 2.2.0 (view-vector angle planes)
import GRSdriver
import grs
import coxmunk
from coxmunk import sunglint
from coxmunk.water import refractive_index
print('grs', grs.__version__, grs.__file__)
print('GRSdriver', GRSdriver.__file__)
assert 'GRSdriver_2.2.0' in GRSdriver.__file__
print('coxmunk', coxmunk.__version__, coxmunk.__file__)

plt.rcParams.update({'font.size': 10, 'figure.dpi': 90})

# ---- scene (see research/slope_stats.py SCENES) ----
SCENE = '55KDV_20161115'
SCENES = {
    '31TCF_20230624': dict(safe='/data/satellite/Sentinel-2/L1C/31TCF/2023/06/24/S2A_MSIL1C_20230624T104621_*.SAFE',
                           subset=(333000, 4495020, 387000, 4540020)),
    '55KDV_20161115': dict(safe='/data/satellite/Sentinel-2/L1C/55KDV/2016/11/15/S2A_MSIL1C_20161115T002712_*.SAFE',
                           subset=(455760, 7925620, 509760, 7970620)),
}
RUNS = Path('/data/grs/cache/research/slope_stats') / SCENE   # GRS runs of research/slope_stats.py
COARSEN = 2            # 40 m for the simulation and the plots (the detector boundaries stay sharp)
M_2190 = float(refractive_index(2190))   # refractive index of sea water at 2190 nm (1.2995)
WIND_DEFAULT = 5.      # m/s, if no GRS run (CAMS wind) is available
STATS = {'cm_iso': dict(stats='cm_iso', sigma2_coef=(0.586 / 195.3, 1. / 195.3)),
         's2_aeronet_2026': dict(preset='s2_aeronet_2026')}
''')

md('## 1. The image')

code(r'''
sc = SCENES[SCENE]
safe = glob.glob(sc['safe'])[0]
# only the bands used here (B2, B3, B4, B8A, B12): the per-band angle grids dominate the memory
l1c = GRSdriver.Sentinel2Driver(safe, subset=[sc['subset']], resolution=20, resolution_angle=20,
                               band_idx=[1, 2, 3, 8, 12])
l1c.load_product()
prod = l1c.prod
wl = prod.wl.values
print(safe.split('/')[-1], dict(prod.sizes), 'bands', wl)

def band(da, w):
    return da.sel(wl=w, method='nearest')

def coarse(da):
    return da.coarsen(x=COARSEN, y=COARSEN, boundary='trim').mean() if COARSEN > 1 else da

toa = coarse(prod.bands)
geo = xr.Dataset({'sza': coarse(prod.sza), 'vza': coarse(prod.vza), 'raa': coarse(prod.raa)})
x_km, y_km = (toa.x - toa.x.min()) / 1e3, (toa.y - toa.y.min()) / 1e3
ext = [0, float(x_km.max()), 0, float(y_km.max())]
''')

code(r'''
# detector boundaries: jumps of the B8A viewing direction (as in the glint study)
vza8, raa8 = band(geo.vza, 865).values, band(geo.raa, 865).values
ux, uy = np.sin(np.radians(vza8)) * np.cos(np.radians(raa8)), np.sin(np.radians(vza8)) * np.sin(np.radians(raa8))
jump = np.hypot(np.diff(ux, axis=1), np.diff(uy, axis=1)) > 0.005
det = np.zeros(vza8.shape, int)
det[:, 1:] = np.cumsum(jump, axis=1)

# (row-to-row noise of the detector map comes from the 5 km angle grids interpolated to 20 m)
rgb = np.stack([band(toa, w).values for w in (665, 560, 490)], -1)
rgb = np.clip(rgb / np.nanpercentile(rgb, 99), 0, 1) ** 0.6
fig, ax = plt.subplots(1, 4, figsize=(18, 4.2), constrained_layout=True)
ax[0].imshow(rgb, extent=ext); ax[0].set_title('TOA RGB (B4, B3, B2)')
for a, w in zip(ax[1:3], (865, 2190)):
    im = a.imshow(band(toa, w), extent=ext, cmap='inferno',
                  vmax=np.nanpercentile(band(toa, w), 99.5))
    a.set_title(f'TOA reflectance {int(w)} nm'); plt.colorbar(im, ax=a, shrink=0.8)
im = ax[3].imshow(det % 2, extent=ext, cmap='coolwarm'); ax[3].set_title('detector parity (B8A)')
for a in ax:
    a.set_xlabel('km')
plt.show()
''')

md('## 2. Geometry and wind')

code(r'''
def facet_tilt(sza, vza, raa):
    s, v, p = np.radians(sza), np.radians(vza), np.radians(raa)
    cos_a = np.cos(p) * np.sin(v) * np.sin(s) + np.cos(v) * np.cos(s)
    return np.degrees(np.arccos((np.cos(s) + np.cos(v)) / np.sqrt(2 * (1 + cos_a))))

tilt12 = facet_tilt(geo.sza, band(geo.vza, 2190), band(geo.raa, 2190))

# wind and GRS outputs (CAMS 10 m wind interpolated by GRSprocessor), if the runs exist
runs = {f.stem: xr.open_dataset(f) for f in sorted(RUNS.glob('*.nc'))}
print('GRS runs:', list(runs))
if 'off' in runs:
    wind = coarse(runs['off'].wind).interp(x=toa.x, y=toa.y, method='nearest')
    water = np.isfinite(coarse(band(runs['off'].Rrs, 865)).interp(x=toa.x, y=toa.y, method='nearest')).values
else:
    wind = xr.full_like(geo.sza, WIND_DEFAULT)
    # crude water mask: NDWI > 0 and no bright cloud in the cirrus-free SWIR1 band
    g, n = band(toa, 560), band(toa, 865)
    water = ((g - n) / (g + n) > 0).values
print(f'wind {float(np.nanmedian(wind)):.1f} m/s, water {water.mean() * 100:.0f} % of the subset, '
      f'facet tilt (B12) {np.nanpercentile(tilt12.values[water], 2):.1f}-{np.nanpercentile(tilt12.values[water], 98):.1f} deg')

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
for a, (v, t, c) in zip(ax, [(band(geo.vza, 2190), 'viewing zenith B12 (deg)', 'viridis'),
                             (tilt12, 'facet tilt B12 (deg)', 'viridis'),
                             (wind, 'CAMS wind (m/s)', 'cividis')]):
    im = a.imshow(v, extent=ext, cmap=c); a.set_title(t); plt.colorbar(im, ax=a, shrink=0.8)
plt.show()
''')

md(r'''
## 3. coxmunk glint at the B12 geometry

`sunglint(sza, vza, azi, m).sunglint(ws, ...)` on the whole image in one call (coxmunk >= 1.4), shadowing on.
The output $I$ is the glint reflectance $\pi L_g / (E_s \cos\theta_s)$ of the surface.
''')

code(r'''
def simulate(w_nm, stats_kw, m=None):
    m = float(refractive_index(w_nm)) if m is None else m
    sg = sunglint(sza=geo.sza.values, vza=band(geo.vza, w_nm).values, azi=band(geo.raa, w_nm).values, m=m)
    I, _, _, _ = sg.sunglint(ws=np.clip(wind.values, 0.2, None), shadow=True, **stats_kw)
    return xr.DataArray(I, coords=geo.sza.coords, dims=geo.sza.dims)

sim12 = {k: simulate(2190, kw, m=M_2190) for k, kw in STATS.items()}
vmax = float(np.nanpercentile(sim12['cm_iso'], 99.5))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
for a, (k, s) in zip(ax, sim12.items()):
    im = a.imshow(s, extent=ext, cmap='inferno', vmax=vmax); a.set_title(f'coxmunk {k}, 2190 nm'); plt.colorbar(im, ax=a, shrink=0.8)
im = ax[2].imshow(sim12['s2_aeronet_2026'] / sim12['cm_iso'], extent=ext, cmap='RdBu_r', norm=LogNorm(0.3, 3))
ax[2].set_title('ratio mixture / Gaussian'); plt.colorbar(im, ax=ax[2], shrink=0.8)
plt.show()
''')

md(r'''
## 4. Image against simulation

The TOA reflectance of B12 is modelled as $a + b\,\rho_g^{sim}$: $a$ the path reflectance (aerosol, a few
1e-3 in the SWIR), $b$ the two-way direct transmittance times the error of the glint level. Fitted by least
squares on the water pixels; a good statistics gives $b$ close to the direct transmittance (about 0.9 in B12)
and small structured residuals.
''')

code(r'''
obs12 = band(toa, 2190)
ok = water & np.isfinite(obs12.values)
fits = {}
for k, s in sim12.items():
    X = np.c_[np.ones(ok.sum()), s.values[ok]]
    coef, *_ = np.linalg.lstsq(X, obs12.values[ok], rcond=None)
    model = coef[0] + coef[1] * s
    res = obs12 - model
    r2 = 1 - np.nanvar(res.values[ok]) / np.nanvar(obs12.values[ok])
    fits[k] = dict(a=coef[0], b=coef[1], r2=r2, model=model, res=res)
    print(f'{k:16s} a = {coef[0]:.4f}  b = {coef[1]:.3f}  R2 = {r2:.3f}  rms residual = {np.nanstd(res.values[ok]):.4f}')

vmax = float(np.nanpercentile(obs12.values[ok], 99.5))
fig, ax = plt.subplots(2, 3, figsize=(17, 8.5), constrained_layout=True)
im = ax[0, 0].imshow(obs12.where(water), extent=ext, cmap='inferno', vmax=vmax); ax[0, 0].set_title('observed TOA 2190 nm')
plt.colorbar(im, ax=ax[0, 0], shrink=0.8)
for j, k in enumerate(STATS, 1):
    im = ax[0, j].imshow(fits[k]['model'].where(water), extent=ext, cmap='inferno', vmax=vmax)
    ax[0, j].set_title(f'a + b x coxmunk {k}'); plt.colorbar(im, ax=ax[0, j], shrink=0.8)
    lim = np.nanpercentile(np.abs(fits[k]['res'].values[ok]), 99)
    im = ax[1, j].imshow(fits[k]['res'].where(water), extent=ext, cmap='RdBu_r', vmin=-lim, vmax=lim)
    ax[1, j].set_title(f'residual {k} (R2 {fits[k]["r2"]:.3f})'); plt.colorbar(im, ax=ax[1, j], shrink=0.8)
rng = np.random.default_rng(0)
idx = rng.choice(ok.sum(), min(50000, ok.sum()), replace=False)
for k, c in zip(STATS, ('C0', 'C3')):
    ax[1, 0].plot(fits[k]['model'].values[ok][idx], obs12.values[ok][idx], '.', ms=1, alpha=0.3, color=c, label=k)
ax[1, 0].plot([0, vmax], [0, vmax], 'k--', lw=0.8)
ax[1, 0].set_xlabel('model'); ax[1, 0].set_ylabel('observed'); ax[1, 0].legend(markerscale=10)
plt.show()
''')

code(r'''
# observed / simulated glint against the facet tilt (path reflectance a removed)
bins = np.arange(0, np.nanpercentile(tilt12.values[ok], 99.5) + 1, 1.)
cent = 0.5 * (bins[1:] + bins[:-1])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
for k, c in zip(STATS, ('C0', 'C3')):
    glint_obs = (obs12 - fits[k]['a']).values[ok]
    t = tilt12.values[ok]
    med_obs = [np.nanmedian(glint_obs[(t >= lo) & (t < hi)]) if ((t >= lo) & (t < hi)).sum() > 50 else np.nan
               for lo, hi in zip(bins[:-1], bins[1:])]
    med_sim = [np.nanmedian(sim12[k].values[ok][(t >= lo) & (t < hi)]) if ((t >= lo) & (t < hi)).sum() > 50 else np.nan
               for lo, hi in zip(bins[:-1], bins[1:])]
    ax[0].semilogy(cent, med_obs, 'o', color=c, ms=4, label=f'observed - a ({k})')
    ax[0].semilogy(cent, med_sim, '-', color=c, label=f'coxmunk {k}')
    ax[1].plot(cent, np.array(med_obs) / np.array(med_sim), 'o-', color=c, ms=4, label=k)
ax[0].set_xlabel('facet tilt (deg)'); ax[0].set_ylabel('glint reflectance'); ax[0].legend(fontsize=8)
ax[1].axhline(0.9, color='k', lw=0.8, ls='--'); ax[1].set_xlabel('facet tilt (deg)')
ax[1].set_ylabel('observed / simulated'); ax[1].set_title('flat = right shape (level ~ transmittance)')
ax[1].legend()
plt.show()
''')

md(r'''
## 5. Jumps at the detector boundaries

At a boundary the same sea is seen from two directions a few tenths of a degree apart: the normalized jump
$2(\rho_e - \rho_o)/(\rho_e + \rho_o)$ depends on the wind and on the shape of the slope density only
(Fougnie et al. 2016, Eq. 5; the path reflectance $a$ is removed first, their Eq. 4). Medians of the pixels 2
to 8 columns on each side, per boundary and per row block.
''')

code(r'''
# boundaries of the B12 detectors (the footprints of the bands are offset): jumps of the B12 viewing direction,
# located row by row; rows with another number of boundaries than the most common one are dropped
def detector_jumps(w_nm):
    """Change of the viewing direction between columns of band w_nm (> 0.005: a detector boundary)."""
    vz, ra = band(geo.vza, w_nm).values, band(geo.raa, w_nm).values
    u = np.sin(np.radians(vz)) * np.cos(np.radians(ra)), np.sin(np.radians(vz)) * np.sin(np.radians(ra))
    return np.hypot(np.diff(u[0], axis=1), np.diff(u[1], axis=1))

dirjump12 = detector_jumps(2190)

def row_boundaries(r, k1, dj=None):
    dj = dirjump12 if dj is None else dj
    cols = np.nonzero(dj[r] > 0.005)[0]
    if len(cols) == 0:
        return []
    groups = np.split(cols, np.nonzero(np.diff(cols) > 2 * k1)[0] + 1)
    return [g[np.argmax(dj[r, g])] for g in groups]   # strongest jump of each group

def boundary_gaps(img, k0=2, k1=8, rows=10, dj=None, absolute=False):
    """Jumps per boundary and per block of rows: normalized (Fougnie Eq. 5) or absolute (right - left)."""
    per_row = [row_boundaries(r, k1, dj) for r in range(img.shape[0])]
    nmode = np.bincount([len(c) for c in per_row]).argmax()
    out = []
    for r0 in range(0, img.shape[0] - rows + 1, rows):
        for nb in range(nmode):
            left, right = [], []
            for r in range(r0, r0 + rows):
                if len(per_row[r]) != nmode:
                    continue
                c = per_row[r][nb]
                if c - k1 < 0 or c + 1 + k1 > img.shape[1]:
                    continue
                left.append(img[r, c - k1 + 1:c - k0 + 2]); right.append(img[r, c + k0:c + 1 + k1])
            if left and np.isfinite(np.concatenate(left)).sum() > 20 and np.isfinite(np.concatenate(right)).sum() > 20:
                l, rr = np.nanmedian(np.concatenate(left)), np.nanmedian(np.concatenate(right))
                gap = rr - l if absolute else 2 * (rr - l) / (rr + l)
                out.append(dict(row=r0, boundary=nb, gap=gap, level=0.5 * (rr + l)))
    return out

print('boundaries per row (B12):', np.bincount([len(row_boundaries(r, 8)) for r in range(dirjump12.shape[0])]))
import pandas as pd
g_obs = pd.DataFrame(boundary_gaps(np.where(ok, (obs12 - fits['cm_iso']['a']).values, np.nan)))
tab = g_obs.rename(columns={'gap': 'observed'})
for k in STATS:
    tab[k] = pd.DataFrame(boundary_gaps(np.where(ok, sim12[k].values, np.nan)))['gap'].values
tab = tab[tab.level > 0.005]   # in the glint only
print(f'{len(tab)} boundary segments in the glint')
print('median jump per boundary (%), sign = right minus left:')
print((100 * tab.groupby('boundary')[['observed', *STATS]].median()).round(2))
print('correlation observed / simulated over the segments:',
      {k: round(float(np.corrcoef(tab.observed, tab[k])[0, 1]), 2) for k in STATS})

fig, ax = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
for k, c in zip(STATS, ('C0', 'C3')):
    ax.plot(100 * tab[k], 100 * tab.observed, 'o', ms=3, color=c, label=k)
lim = 100 * np.nanmax(np.abs(tab[['observed', *STATS]].values))
ax.plot([-lim, lim], [-lim, lim], 'k--', lw=0.8)
ax.set_xlabel('simulated jump (%)'); ax.set_ylabel('observed jump (%)'); ax.legend()
plt.show()
''')

md(r'''
## 6. GRSprocessor `BRDFg` against coxmunk

`BRDFg` is the sunglint reflectance retrieved by GRSprocessor at 2190 nm (surface level), for the three runs of
`research/slope_stats.py`: `off` (default products), `iso` (`p_slope` on, `cm_iso`) and `mix` (`p_slope` on,
`s2_aeronet_2026`); the AOT is retrieved in all three. Ratio to the coxmunk glint of the same statistics
(`off` and `iso` against `cm_iso`, `mix` against `s2_aeronet_2026`), by facet tilt.
''')

code(r'''
RUN3 = {'off': 'cm_iso', 'iso': 'cm_iso', 'mix': 's2_aeronet_2026'}
RUN3 = {r: k for r, k in RUN3.items() if r in runs}
if not RUN3:
    print('no GRS run yet: run research/slope_stats.py first')
else:
    def on_grid(da):
        return coarse(da).interp(x=toa.x, y=toa.y, method='nearest')
    brdfg = {r: on_grid(runs[r].BRDFg).values for r in RUN3}
    t = tilt12.values
    fig, ax = plt.subplots(1, len(RUN3) + 1, figsize=(5 * (len(RUN3) + 1), 4.2), constrained_layout=True)
    vmax = np.nanpercentile(brdfg[next(iter(RUN3))][ok], 99.5)
    for a, r in zip(ax, RUN3):
        im = a.imshow(np.where(water, brdfg[r], np.nan), extent=ext, cmap='inferno', vmax=vmax)
        a.set_title(f'BRDFg, run {r}'); plt.colorbar(im, ax=a, shrink=0.8)
    for (r, k), c in zip(RUN3.items(), ('k', 'C0', 'C3')):
        rat = brdfg[r] / sim12[k].values
        med = [np.nanmedian(rat[ok & (t >= lo) & (t < hi)]) if (ok & (t >= lo) & (t < hi)).sum() > 50 else np.nan
               for lo, hi in zip(bins[:-1], bins[1:])]
        ax[-1].plot(cent, med, 'o-', ms=4, color=c, label=f'{r} / coxmunk {k}')
    ax[-1].axhline(1, color='k', lw=0.8, ls='--')
    ax[-1].set_xlabel('facet tilt (deg)'); ax[-1].set_ylabel('BRDFg / coxmunk'); ax[-1].legend(fontsize=8)
    plt.show()
''')

md(r'''
## 7. Water-leaving reflectance of the three runs

What `p_slope` and the slope statistics change in the products: AOT, Rrs, and the stripes of Rrs at the
detector boundaries. The glint of each band is $\rho_g(\lambda) = BRDFg \times$ the spectral factor; with
`p_slope` on, this factor also contains the ratio of the slope densities between the band and B12 directions,
which differ by a few tenths of a degree across a boundary. A good glint model leaves no jump in Rrs.
''')

code(r'''
WL7 = [490, 560, 665, 865]
rrs = {r: on_grid(runs[r].Rrs.sel(wl=WL7)).load() for r in RUN3}
aot = {r: on_grid(runs[r].aot550).values for r in RUN3}
rows = []
for r in RUN3:
    row = {'run': r, 'AOT550': np.nanmedian(aot[r][ok]),
           'neg. Rrs560 (%)': 100 * np.nanmean(band(rrs[r], 560).values[ok] < 0)}
    row.update({f'Rrs{w} (1e-4)': 1e4 * np.nanmedian(band(rrs[r], w).values[ok]) for w in WL7})
    rows.append(row)
print('medians over the water pixels:')
print(pd.DataFrame(rows).set_index('run').round(3))

# maps: Rrs of the default products, and the changes made by p_slope
fig, ax = plt.subplots(2, 4, figsize=(20, 8.5), constrained_layout=True)
for i, w in enumerate((490, 865)):
    ref = band(rrs['off'], w).where(water)
    im = ax[i, 0].imshow(ref, extent=ext, cmap='viridis', vmin=np.nanpercentile(ref, 1), vmax=np.nanpercentile(ref, 99))
    ax[i, 0].set_title(f'Rrs {w} nm, run off'); plt.colorbar(im, ax=ax[i, 0], shrink=0.8)
    diffs = [('iso - off', 'iso', 'off'), ('mix - off', 'mix', 'off'), ('mix - iso', 'mix', 'iso')]
    lim = np.nanpercentile(np.abs((band(rrs['mix'], w) - band(rrs['off'], w)).values[ok]), 99)
    for a, (lab, r1, r0) in zip(ax[i, 1:], diffs):
        im = a.imshow((band(rrs[r1], w) - band(rrs[r0], w)).where(water), extent=ext, cmap='RdBu_r',
                      vmin=-lim, vmax=lim)
        a.set_title(f'Rrs {w} nm: {lab}'); plt.colorbar(im, ax=a, shrink=0.8)
plt.show()
''')

code(r'''
# across-track profiles: Rrs averaged over 200 rows in the middle of the subset (the stripes are steps)
r0 = toa.sizes['y'] // 2 - 100
fig, ax = plt.subplots(len(WL7), 1, figsize=(15, 2.6 * len(WL7)), sharex=True, constrained_layout=True)
bnd = row_boundaries(r0 + 100, 8, detector_jumps(490))
for a, w in zip(ax, WL7):
    for r, c in zip(RUN3, ('k', 'C0', 'C3')):
        prof = np.nanmean(np.where(water, band(rrs[r], w).values, np.nan)[r0:r0 + 200], axis=0)
        a.plot(x_km, 1e4 * prof, color=c, lw=0.9, label=r)
    for b in bnd:
        a.axvline(float(x_km[b]), color='0.7', lw=0.6, ls=':')
    a.set_ylabel(f'Rrs {w} (1e-4 sr-1)')
ax[0].legend(ncol=3); ax[0].set_title('across-track profile (dotted: B2 detector boundaries of the middle row)')
ax[-1].set_xlabel('km')
plt.show()
''')

code(r'''
# Rrs jumps at the detector boundaries of each band (absolute, right minus left), median of |jump|
jt = {}
for w in WL7:
    dj = detector_jumps(w)
    for r in RUN3:
        g = pd.DataFrame(boundary_gaps(np.where(ok, band(rrs[r], w).values, np.nan), dj=dj, absolute=True))
        jt[(r, w)] = 1e4 * np.nanmedian(np.abs(g.gap)) if len(g) else np.nan
jt = pd.Series(jt).unstack().reindex(list(RUN3))
print('median |Rrs jump| at the detector boundaries (1e-4 sr-1):')
print(jt.round(2))
fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
for r, c in zip(RUN3, ('k', 'C0', 'C3')):
    ax.plot(WL7, jt.loc[r], 'o-', color=c, label=r)
ax.set_xlabel('wavelength (nm)'); ax.set_ylabel('median |jump| (1e-4 sr-1)'); ax.set_ylim(0, None); ax.legend()
plt.show()
''')

md(r'''
## 8. Parallax cloud flag (glint scenes)

Within a detector the bands see the scene at different times, so at angles that differ by about 0.54° per second
of time offset (ESA table, Binet et al. 2022; checked against the metadata lines of sight in `research/los_timing.py`).
An elevated feature therefore shifts between bands, by about 20 m per km of height between B02 and B8A (2.055 s),
along track, and in opposite directions on odd and even detectors (mirrored band order).
`research/parallax_clouds.py` measures the B02-B8A shift by phase correlation in 640 m windows, turns it into a
height, and sets the zero (sea level, which absorbs the residual inter-band registration of the L1C, 0.1-0.65
pixel) on the clear water away from clouds of each detector. That needs the glint, which gives the sea its texture:
a detector gets a zero, and the flag, only with >= 30 clear-water windows, >= 40 % of them with a usable correlation,
and a zero within +-1 km. Flag: height > 600 m. Thresholds tuned on the 19 dates of 55KDV
(`/data/grs/cache/research/slope_stats/parallax/tuning/flag_tune.py`); the outputs are read here, not recomputed.
''')

code(r'''
PAR = Path('/data/grs/cache/research/slope_stats/parallax')
summ = pd.read_csv(PAR / 'summary.csv', dtype={'glint_dets': str})
c, w = summ[summ.cls == 'cloud'].set_index('date'), summ[summ.cls == 'water'].set_index('date')
tab = pd.DataFrame({'sat': c.sat, 'glint detectors': c.glint_dets.fillna('-'),
                    'cloud height (km)': (c.h_median / 1e3).round(2),
                    'cloud windows flagged (%)': (100 * c.flag_cloud).round(0),
                    'cloud windows without flag (%)': (100 * c.flag_none).round(0),
                    'water windows flagged (%)': (100 * w.flag_cloud).round(1)})
tab
''')

code(r'''
# rates over the windows that have a flag; the water away from clouds (> 1.3 km) measures the false flags
win = {f.stem[8:]: pd.read_csv(f) for f in sorted(PAR.glob('windows_2*.csv'))}
rows = {}
for d, t in win.items():
    f = t[t.flag.isin(['cloud', 'clear'])]
    if len(f):
        rows[d] = {'cloud hit (%)': 100 * (f[f.cls == 'cloud'].flag == 'cloud').mean(),
                   'false, water > 1.3 km from clouds (%)': 100 * (f[(f.cls == 'water') & ~f.near_cloud].flag == 'cloud').mean(),
                   'water next to clouds flagged (%)': 100 * (f[(f.cls == 'water') & f.near_cloud].flag == 'cloud').mean()}
rates = pd.DataFrame(rows).T
print(rates.round(1).to_string())
print('median over the glint dates:'); print(rates.median().round(1).to_string())
''')

code(r'''
# maps of the flag for three dates: cumulus (2015-12-11), mixed (2016-12-05), strong glint (2016-11-15, this scene)
cmap = {'cloud': 'C3', 'clear': 'C0', 'invalid': '0.8', 'no_glint': '0.5'}
dates = ['20151211', '20161205', SCENE.split('_')[1]]
fig, ax = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
for k, d in enumerate(dates):
    t = win[d]
    W = 32; ny, nx = t.row.max() // W + 1, t.col.max() // W + 1
    H = np.full((ny, nx), np.nan)
    H[t.row // W, t.col // W] = t.B02B8A_h / 1e3
    ext = [0, nx * 0.64, 0, ny * 0.64]
    im = ax[0, k].imshow(H, cmap='RdBu_r', vmin=-3, vmax=3, extent=ext)
    ax[0, k].set_title(f'{d}: height (km), glint detectors')
    for fl, col in cmap.items():
        s = t[t.flag == fl]
        ax[1, k].plot(s.col / W * 0.64, (ny - s.row / W) * 0.64, 's', ms=2.5, color=col, label=f'{fl} ({len(s)})')
    ax[1, k].set_xlim(0, nx * 0.64); ax[1, k].set_ylim(0, ny * 0.64); ax[1, k].set_aspect('equal')
    ax[1, k].legend(loc='upper right', fontsize=8, markerscale=3); ax[1, k].set_title(f'{d}: parallax flag')
plt.colorbar(im, ax=ax[0, :], shrink=0.7, label='km')
plt.show()
''')

code(r'''
# image and per-class histograms written by parallax_clouds.py (yellow dots: flag)
from IPython.display import Image, display
for d in dates:
    display(Image(filename=str(PAR / f'parallax_{d}.png')))
''')

md(r'''
* On the glint dates the clouds are at 0.7-1.6 km (trade cumulus; 5.1 km on 2016-02-09) and 93 % of the cloud windows
  with a flag are flagged; the false flags on water far from clouds are 1.7 % (median), 9 % next to clouds (partly real
  cloud edges). Low clouds (0.7 km) are flagged at 50-75 %.
* The bright glint of this scene (2016-11-15, B11 > 0.15) is never flagged: it is at sea level. Its water zero is
  0.6-0.85 km higher than on the other dates: the glint pattern does not move as a surface between bands (the view
  angle of each band lights other facets), so heights in strong glint are not reliable, but the flag is.
* Without glint (May-September, and 2016-04-09) no detector gets a zero: dark water has no texture and its shifts are
  noise. Reefs do not help with B8A (it does not see submerged reefs).
''')

md(r'''
## Notes

* The fit of section 4 uses one $a$ and one $b$ for the whole subset: aerosol gradients and the dependence of
  the transmittance on the viewing angle are neglected (small over 54 km in the SWIR).
* At winds near 8 m/s the mixture and the Gaussian differ mostly by the width of their core (MSS
  0.031 against 0.043 at 8 m/s); the tail matters at light wind (heavy-tail notebook of coxmunk).
* The wind direction is not used (isotropic statistics). The directional Gram-Charlier statistics of
  coxmunk (`bh2006`, `cm_dir`) still have the c40/c04 and skewness-sign issues noted on 2026-11-13.
''')

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'py12', 'display_name': 'py12',
                                                                'language': 'python'}})
out = HERE / 'glint_image_vs_coxmunk.ipynb'
nbf.write(nb, out)
print('written', out)
