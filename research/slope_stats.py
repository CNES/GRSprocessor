"""Test of the slope statistics of Kernel.p_slope (settings slope_stats) on the glint case studies.

S2A, 24 June 2023, tile 31TCF (Ebro delta), 54 x 45 km of open sea at 20 m, close to the specular direction
(same subset as grs_adjacency/research/common.py, notebooks 01-03 of the glint study).

Scenes: ``SCENES`` (first argument; 31TCF by default, whose L1C was no longer on disk on 2026-12-12).

Runs (cached in /data/grs/cache/research/slope_stats/<scene>/<name>.nc; delete a file to rerun it):

* ``off``: p_slope off (default products);
* ``iso``: p_slope on, isotropic Cox-Munk Gaussian;
* ``mix``: p_slope on, heavy-tailed mixture ``s2_aeronet_2026`` (coxmunk preset);
* the same three with the AOT fixed at the CAMS value (``*_aotNNN``; 0.175 for 31TCF), to separate the glint normalisation
  from the AOT retrieval.

Usage (from the worktree root, memory-capped; one process per run, the memory grows from run to run):
    ~/.local/bin/runjob -m 14G -n slope_stats -- /bin/bash -c 'cd <worktree> && \\
        while PYTHONPATH=$PWD:$PWD/../GRSdriver_8891eb0 ~/anaconda3/envs/py12/bin/python -u research/slope_stats.py \\
        55KDV_20161115 --one-run; [ $? -eq 3 ]; do :; done'
"""
import glob
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import GRSdriver  # noqa: E402
import grs  # noqa: E402
import grs.grs_process as gp  # noqa: E402
from grs.grs_kernel import Kernel  # noqa: E402

assert Path(grs.__file__).resolve().is_relative_to(REPO), grs.__file__

#: case studies of the glint study: L1C, subset (minx, miny, maxx, maxy) of 54 x 45 km at 20 m, CAMS file, CAMS AOT(550)
SCENES = {
    '31TCF_20230624': dict(safe='/data/satellite/Sentinel-2/L1C/31TCF/2023/06/24/S2A_MSIL1C_20230624T104621_*.SAFE',
                           subset=(333000, 4495020, 387000, 4540020),
                           cams='/data/cams/world/cams_forecast_2023-06.nc', aot_cams=0.175),
    '55KDV_20161115': dict(safe='/data/satellite/Sentinel-2/L1C/55KDV/2016/11/15/S2A_MSIL1C_20161115T002712_*.SAFE',
                           subset=(455760, 7925620, 509760, 7970620),
                           cams='/data/cams/world/cams_forecast_2016-11.nc', aot_cams=None),
}
SCENE = ([a for a in sys.argv[1:] if not a.startswith('--')] or ['31TCF_20230624'])[0]
if SCENE not in SCENES and SCENE.startswith('55KDV_'):
    # any 55KDV date of relative orbit R016 (same subset, same detectors): calibration study
    _d = SCENE.split('_')[1]
    SCENES[SCENE] = dict(safe=f'/data/satellite/Sentinel-2/L1C/55KDV/{_d[:4]}/{_d[4:6]}/{_d[6:]}/S2?_MSIL1C_{_d}T*_R016_*.SAFE',
                         subset=SCENES['55KDV_20161115']['subset'],
                         cams=f'/data/cams/world/cams_forecast_{_d[:4]}-{_d[4:6]}.nc', aot_cams=None)
#: ``--only-off``: the default run only (no p_slope variants, no summary), e.g. for research/calib_fit.py
ONLY_OFF = '--only-off' in sys.argv
_sc = SCENES[SCENE]
_found = glob.glob(_sc['safe'])
if not _found:
    sys.exit(f'{SCENE}: L1C not found ({_sc["safe"]})')
SAFE = _found[0]
SUBSET = [_sc['subset']]
RESOLUTION = 20
CAMS = _sc['cams']
OUT = Path('/data/grs/cache/research/slope_stats') / SCENE
OUT.mkdir(parents=True, exist_ok=True)
VARS = ['Rrs', 'BRDFg', 'aot550', 'mask', 'wind']

COMMIT = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                        text=True).stdout.strip()
GRSDRIVER_DIR = str(Path(GRSdriver.__file__).resolve().parents[1])
GRSDRIVER_COMMIT = subprocess.run(['git', '-C', GRSDRIVER_DIR, 'rev-parse', '--short', 'HEAD'], capture_output=True,
                                  text=True).stdout.strip()
DIRTY = bool(subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', 'grs'], capture_output=True,
                            text=True).stdout.strip())


#: ``--one-run``: process at most one missing run per process (exit code 3 when more remain), see the usage
ONE_RUN = '--one-run' in sys.argv
_processed = False


class FixedAotKernel(Kernel):
    """Kernel whose final processing uses a constant AOT (aot_value)"""
    aot_value = None

    def lut_preparation(self, wind=2, **kw):
        if type(self).aot_value is not None:
            kw['aot_refs'] = np.round(np.arange(0, 0.81, 0.01), 3)
        return super().lut_preparation(wind=wind, **kw)

    def final_process(self, raster, aot_ref_raster, **kw):
        if type(self).aot_value is not None:
            aot_ref_raster = aot_ref_raster * 0. + type(self).aot_value
        return super().final_process(raster, aot_ref_raster, **kw)


def load_l1c(band_idx=None):
    kw = {} if band_idx is None else dict(band_idx=band_idx)
    l1c = GRSdriver.Sentinel2Driver(SAFE, subset=SUBSET, resolution=RESOLUTION, resolution_angle=RESOLUTION, **kw)
    l1c.load_product()
    return l1c


class LazyL1C:
    '''All-band L1C, loaded at the first run to process (not when every run is cached)'''
    _l1c = None

    @property
    def prod(self):
        if LazyL1C._l1c is None:
            LazyL1C._l1c = load_l1c()
        return LazyL1C._l1c.prod


def run(name, l1c, p_slope, slope_stats='cm_iso', aot=None):
    f = OUT / f'{name}.nc'
    if f.exists():
        return xr.open_dataset(f)   # lazy: the summary reads one band at a time
    global _processed
    if ONE_RUN and _processed:
        # memory grows from run to run in one process: stop, the caller starts a fresh one (exit code 3)
        sys.exit(3)
    _processed = True
    t0 = time.time()
    FixedAotKernel.aot_value = aot
    gp.Kernel = FixedAotKernel
    try:
        p = grs.Process()
        p.execute(l1c.prod, cams_file=CAMS, resolution=RESOLUTION, p_slope=p_slope, slope_stats=slope_stats)
        out = p.l2a.l2_prod[VARS].compute()
        aot_cams_mean = float(p.kernel.aot_ref_cams_mean)
    finally:
        gp.Kernel, FixedAotKernel.aot_value = Kernel, None
    out = out.drop_vars([c for c in out.coords if c not in ('wl', 'x', 'y')])
    for obj in [out] + [out[v] for v in out.variables]:
        obj.attrs = {k: (int(a) if isinstance(a, (bool, np.bool_)) else a) for k, a in obj.attrs.items()
                     if isinstance(a, (str, int, float, bool, np.bool_, np.number))}
    out.attrs.update(grs_commit=COMMIT, grs_dirty=int(DIRTY), grsdriver_commit=GRSDRIVER_COMMIT,
                     grsdriver_path=GRSDRIVER_DIR, run_p_slope=int(p_slope), run_slope_stats=slope_stats,
                     run_aot=-1. if aot is None else aot, aot_ref_cams_mean=aot_cams_mean)
    # atomic: a run killed while writing leaves no truncated file in the cache
    tmp = f.with_suffix('.nc.tmp')
    out.to_netcdf(tmp, encoding={v: {'zlib': True, 'complevel': 1} for v in VARS})
    tmp.rename(f)
    print(f'{name}: processed in {time.time() - t0:.0f} s', flush=True)
    return out


# S2 band index of the driver (B1..B12, B10 included) for each GRS wavelength
BAND_IDX = {443: 0, 490: 1, 560: 2, 665: 3, 705: 4, 740: 5, 783: 6, 842: 7, 865: 8, 1610: 11, 2190: 12}


def direction_jumps(prod, wl):
    """Change of the viewing direction of band wl between columns (> 0.005: a detector boundary of this band;
    the footprints of the bands are offset, so each band has its own boundaries)"""
    vza = prod.vza.sel(wl=wl, method='nearest').values
    raa = prod.raa.sel(wl=wl, method='nearest').values
    ux = np.sin(np.radians(vza)) * np.cos(np.radians(raa))
    uy = np.sin(np.radians(vza)) * np.sin(np.radians(raa))
    return np.hypot(np.diff(ux, axis=1), np.diff(uy, axis=1))


def band_boundaries(wl):
    """Direction jumps of one band, from an L1C loaded with this band only (memory)"""
    l1c = load_l1c(band_idx=[BAND_IDX[int(wl)]])
    assert abs(float(l1c.prod.wl.values[0]) - wl) < 30, (wl, l1c.prod.wl.values)
    dj = direction_jumps(l1c.prod, wl)
    del l1c
    return dj


def row_boundaries(dj_row, k1):
    """Columns of the boundaries of one row: strongest direction jump of each group of jumping columns"""
    cols = np.nonzero(dj_row > 0.005)[0]
    if len(cols) == 0:
        return []
    groups = np.split(cols, np.nonzero(np.diff(cols) > 2 * k1)[0] + 1)
    return [g[np.argmax(dj_row[g])] for g in groups]


def boundary_jumps(img, dj, k0=4, k1=16, rows=20):
    """Median over the segments (boundary x block of rows) of |median right - median left|, k0-k1 pixels from
    the boundary (80-320 m at 20 m, as in glint_image_vs_coxmunk.ipynb section 7); rows with another number of
    boundaries than the most common one are dropped"""
    per_row = [row_boundaries(dj[r], k1) for r in range(img.shape[0])]
    nmode = np.bincount([len(c) for c in per_row]).argmax()
    gaps = []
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
            if left:
                left, right = np.concatenate(left), np.concatenate(right)
                if np.isfinite(left).sum() > 40 and np.isfinite(right).sum() > 40:
                    gaps.append(np.nanmedian(right) - np.nanmedian(left))
    return float(np.median(np.abs(gaps))) if gaps else np.nan


def facet_tilt(prod, wl=865):
    """Facet tilt (deg) reflecting the Sun toward the sensor, B8A geometry"""
    sza = np.radians(prod.sza.values if prod.sza.ndim == 2 else prod.sza.sel(wl=wl, method='nearest').values)
    vza = np.radians(prod.vza.sel(wl=wl, method='nearest').values)
    raa = np.radians(prod.raa.sel(wl=wl, method='nearest').values)
    cos_a = np.cos(raa) * np.sin(vza) * np.sin(sza) + np.cos(vza) * np.cos(sza)
    return np.degrees(np.arccos((np.cos(sza) + np.cos(vza)) / np.sqrt(2 * (1 + cos_a))))


def main():
    print(f'grs {grs.__version__} from {grs.__file__}, commit {COMMIT}{" + local changes" if DIRTY else ""}; '
          f'GRSdriver {GRSDRIVER_DIR} ({GRSDRIVER_COMMIT})')
    l1c = LazyL1C()
    if ONLY_OFF:
        run('off', l1c, p_slope=False)
        print(f'{SCENE}: off run done', flush=True)
        return
    aot_cams = _sc['aot_cams']
    if aot_cams is None:
        # mean CAMS AOT(550) over the subset, from the Kernel of a first run
        aot_cams = round(float(run('off', l1c, p_slope=False).attrs['aot_ref_cams_mean']), 3)
    print(f'{SCENE}: fixed AOT for the *_aot runs: {aot_cams}', flush=True)
    tag = f'aot{int(round(aot_cams * 1000)):03d}'
    variants = {'off': dict(p_slope=False), 'iso': dict(p_slope=True, slope_stats='cm_iso'),
                'mix': dict(p_slope=True, slope_stats='s2_aeronet_2026')}
    runs = {}
    for name, kw in variants.items():
        runs[name] = run(name, l1c, **kw)
        runs[f'{name}_fixaot'] = run(f'{name}_{tag}', l1c, aot=aot_cams, **kw)

    LazyL1C._l1c = None
    l1c865 = load_l1c(band_idx=[8])   # B8A only: geometry of the summary
    tilt = facet_tilt(l1c865.prod)
    water = np.isfinite(runs['off'].Rrs.sel(wl=865).values)
    wls = runs['off'].wl.values
    print(f'\nwater pixels: {water.sum()}, facet tilt (B8A) {np.nanpercentile(tilt[water], 2):.1f}-'
          f'{np.nanpercentile(tilt[water], 98):.1f} deg, CAMS wind {np.nanmedian(runs["off"].wind.values):.1f} m/s')

    print('detector boundaries of each band ...', flush=True)
    djs = {int(w): (direction_jumps(l1c865.prod, 865) if int(w) == 865 else band_boundaries(int(w))) for w in wls}
    rows, jumps = [], []
    for name, ds in runs.items():
        rrs = {int(w): ds.Rrs.sel(wl=w).values for w in wls}
        rows.append({'run': name, 'aot550': np.nanmedian(ds.aot550.values[water]),
                     'BRDFg': np.nanmedian(ds.BRDFg.values[water]),
                     'neg Rrs560 %': 100 * np.mean(rrs[560][water] < 0),
                     **{f'Rrs{w}': 1e4 * np.nanmedian(r[water]) for w, r in rrs.items()}})
        jumps.append({'run': name, **{w: 1e4 * boundary_jumps(np.where(water, r, np.nan), djs[w])
                                      for w, r in rrs.items()}})
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    stats = pd.DataFrame(rows).set_index('run')
    print('\nmedians over water (Rrs in 1e-4 sr-1)')
    print(stats.round(3).to_string())
    print('\nmedian |jump| of Rrs at the detector boundaries of each band (1e-4 sr-1)')
    print(pd.DataFrame(jumps).set_index('run').round(2).to_string())

    # Rrs difference mix - iso against the facet tilt (fixed AOT: glint normalisation only)
    bins = np.nanpercentile(tilt[water], np.linspace(0, 100, 6))
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = water & (tilt >= lo) & (tilt < hi)
        r = {'tilt': f'{lo:.1f}-{hi:.1f}', 'npix': int(m.sum())}
        for w in (443, 560, 665, 865):
            for a, b in (('mix_fixaot', 'iso_fixaot'), ('iso_fixaot', 'off_fixaot')):
                d = runs[a].Rrs.sel(wl=w).values - runs[b].Rrs.sel(wl=w).values
                r[f'{w} {a.split("_")[0]}-{b.split("_")[0]}'] = 1e4 * np.nanmedian(d[m])
        rows.append(r)
    print(f'\nmedian Rrs difference by facet tilt, AOT fixed at {aot_cams} (1e-4 sr-1)')
    print(pd.DataFrame(rows).set_index('tilt').round(2).to_string())
    stats.to_csv(OUT / 'summary_medians.csv')
    pd.DataFrame(jumps).set_index('run').to_csv(OUT / 'summary_jumps.csv')


if __name__ == '__main__':
    main()
