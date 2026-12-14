"""Relative calibration offsets between Sentinel-2 detectors (B8A, B11, B12) from the glint gaps of several scenes.

At a detector boundary the normalized gap of the TOA glint (path reflectance removed) is

    gap(b, k, s) = delta(b, k) + G(b, k, s; U_s)

with delta(b, k) = gain(right detector) / gain(left detector) - 1 of band b at boundary k (assumed constant over the
scenes of one satellite and processing baseline), and G the glint gap of the geometry for the wind U_s of scene s.

Two estimates:

* relative, model-free: for two bands at the same boundary the change of facet slope has nearly the same
  orientation, so G(b) / G(B11) = r_b, the ratio of the slope changes (1.2-1.3, any wind, any slope statistics):
  gap(b) - r_b gap(B11) = delta(b) - r_b delta(B11), scene by scene. A calibration offset repeats over the scenes;
  a wind or model effect does not.
* absolute, model-dependent: joint least squares of delta(b, k) and one wind U_s per scene, for the anisotropic
  Cox-Munk Gaussian (CAMS wind direction), the isotropic Gaussian and the heavy-tailed mixture (s2_aeronet_2026).

Steps (from the worktree root, pinned GRSdriver first on PYTHONPATH):
    1. research/slope_stats.py 55KDV_<date> --only-off           GRSprocessor run (BRDFg removes the path reflectance)
    2. research/calib_fit.py 55KDV_<date> --extract              segments -> <scene>/calib_groups.csv
    3. research/calib_fit.py --fit                               all scenes -> slope_stats/calib_fit_*.csv
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/data/grs/cache/research/slope_stats')
BANDS = {'B8A': (865, 8), 'B11': (1610, 11), 'B12': (2190, 12)}
WINDS = np.round(np.arange(0.5, 15.01, 0.25), 2)
MODELS = ('aniso', 'iso', 'mix')


# ---------------------------------------------------------------- glint models (slopes of the facet)
def slopes(sza, vza, raa, saa):
    s, vz = np.radians(sza), np.radians(vza)
    sa, va = np.radians(saa), np.radians(saa + raa)
    S = np.stack([np.sin(s) * np.sin(sa), np.sin(s) * np.cos(sa), np.cos(s)])
    V = np.stack([np.sin(vz) * np.sin(va), np.sin(vz) * np.cos(va), np.cos(vz)])
    n = S + V
    return -n[0] / n[2], -n[1] / n[2], n[2] / np.linalg.norm(n, axis=0)


def pdf(model, zx, zy, U, wto):
    """Slope density: Cox-Munk anisotropic (clean surface, wind toward wto), isotropic, or the mixture preset"""
    t2 = zx ** 2 + zy ** 2
    if model == 'aniso':
        a = np.radians(wto)
        zu, zc = zx * np.sin(a) + zy * np.cos(a), zx * np.cos(a) - zy * np.sin(a)
        su2, sc2 = 3.16e-3 * U, 0.003 + 1.92e-3 * U
        return np.exp(-0.5 * (zu ** 2 / su2 + zc ** 2 / sc2)) / (2 * np.pi * np.sqrt(su2 * sc2))
    if model == 'iso':
        s2 = (U + 0.586) / 195.3
        return np.exp(-t2 / s2) / (np.pi * s2)
    s2, st2, f = 0.003 + 0.0035 * U, 0.08, 0.10
    return (1 - f) * np.exp(-t2 / s2) / (np.pi * s2) + f * np.exp(-t2 / st2) / (np.pi * st2)


def model_gaps(seg, model, wto):
    """(nseg, nwinds) normalized gap of the glint (Fresnel and the 1/(4 cos cos) factors cancel to first order)"""
    zL, zR = (slopes(seg[f'sza{k}'].values, seg[f'vza{k}'].values, seg[f'raa{k}'].values, seg.saa.values) for k in 'LR')
    gL = pdf(model, zL[0][:, None], zL[1][:, None], WINDS, wto) / zL[2][:, None] ** 4
    gR = pdf(model, zR[0][:, None], zR[1][:, None], WINDS, wto) / zR[2][:, None] ** 4
    return 2 * (gR - gL) / (gR + gL)


# ---------------------------------------------------------------- 2. extraction of one scene
def extract():
    import xarray as xr
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import slope_stats as ss
    import wind_from_gap as wg
    from pyproj import Transformer

    off = xr.open_dataset(ss.OUT / 'off.nc')
    l1c = ss.load_l1c(band_idx=[b[1] for b in BANDS.values()])
    prod = l1c.prod
    assert np.allclose(prod.x, off.x) and np.allclose(prod.y, off.y)
    sat = Path(ss.SAFE).name[:3]
    baseline = Path(ss.SAFE).name.split('_')[3]
    t = pd.Timestamp(Path(ss.SAFE).name.split('_')[2])
    brdfg = off.BRDFg.values.astype(float)
    water = np.isfinite(off.Rrs.sel(wl=865).values) & np.isfinite(brdfg)
    wind = off.wind.values
    saa = l1c.raw_sun_ang.sazi.interp(x=prod.x, y=prod.y).values
    # CAMS 10 m wind at the centre of the subset
    xc, yc = float(prod.x.mean()), float(prod.y.mean())
    lon, lat = Transformer.from_crs(l1c.crs, 4326, always_xy=True).transform(xc, yc)
    cams = xr.open_dataset(ss.CAMS)
    lon_c = lon % 360 if float(cams.longitude.max()) > 180 else lon
    c = cams[['u10', 'v10']].sel(time=t, method='nearest').interp(
        latitude=lat, longitude=lon_c)
    u10, v10 = float(c.u10), float(c.v10)
    wto = float(np.degrees(np.arctan2(u10, v10)) % 360)
    print(f'{ss.SCENE} {sat} {baseline}: water {water.mean() * 100:.0f} %, CAMS {np.hypot(u10, v10):.1f} m/s toward '
          f'{wto:.0f} deg, sza {np.nanmedian(prod.sza.values):.1f}', flush=True)

    segs = {}
    t_ = l1c.transform_angle
    for name, (wl, bid) in BANDS.items():
        toa = prod.bands.sel(wl=wl, method='nearest').values.astype(float)
        a, slope = wg.path_reflectance(toa, brdfg, water)
        glint = np.where(water, toa - a, np.nan)
        geo = {'sza': prod.sza.values, 'vza': prod.vza.sel(wl=wl, method='nearest').values,
               'raa': prod.raa.sel(wl=wl, method='nearest').values}
        seg = wg.segments(glint, ss.direction_jumps(prod, wl), geo, wind)
        if seg.empty:
            continue
        mask = l1c.get_detector_mask(bandId=bid, resolution=ss.RESOLUTION)
        if mask.shape != glint.shape:
            mask = mask[np.ix_(np.round((prod.y.values - t_.f) / t_.e - 0.5).astype(int),
                               np.round((prod.x.values - t_.c) / t_.a - 0.5).astype(int))]
        seg['detL'] = [mask[r, max(c - 8, 0)] for r, c in zip(seg.row, seg.col)]
        seg['detR'] = [mask[r, min(c + 8, mask.shape[1] - 1)] for r, c in zip(seg.row, seg.col)]
        seg['saa'] = [saa[r, c] for r, c in zip(seg.row, seg.col)]
        seg['gap'] = 2 * (seg.gR - seg.gL) / (seg.gR + seg.gL)
        seg['level'] = 0.5 * (seg.gL + seg.gR)
        seg['a'] = a
        segs[name] = seg
        print(f'  {name}: path reflectance {a:.4f}, {len(seg)} segments', flush=True)

    rows = []
    for name, seg in segs.items():
        seg = seg[(seg.gL > 0.005) & (seg.gR > 0.005)]
        if seg.empty:
            continue
        curves = {m: model_gaps(seg, m, wto) for m in MODELS}
        ref = segs.get('B11')
        for (dl, dr), s in seg.groupby(['detL', 'detR']):
            if dl == dr or len(s) < 5:
                continue
            idx = np.nonzero(((seg.detL == dl) & (seg.detR == dr)).values)[0]
            row = dict(scene=ss.SCENE, sat=sat, baseline=baseline, band=name, detL=int(dl), detR=int(dr), n=len(s),
                       gap=float(s.gap.median()), gap_err=float(1.25 * s.gap.std() / np.sqrt(len(s))),
                       level=float(s.level.median()), a=float(s.a.iloc[0]), cams_speed=float(np.nanmedian(s.cams)),
                       cams_to=wto, sza=float(s[['szaL', 'szaR']].median().mean()))
            for m in MODELS:
                for j, u in enumerate(WINDS):
                    row[f'{m}_{u}'] = float(np.median(curves[m][idx, j]))
            # relative estimate against B11, segment by segment (same rows), ratio of the model gaps at 5 m/s
            if ref is not None and name != 'B11':
                r11 = ref[(ref.detL == dl) & (ref.detR == dr) & (ref.gL > 0.005) & (ref.gR > 0.005)]
                j = s.merge(r11, on='row', suffixes=('', '_11'))
                if len(j) >= 5:
                    gb = model_gaps(j, 'aniso', wto)[:, np.searchsorted(WINDS, 5.)]
                    j11 = j[[c for c in j.columns if c.endswith('_11')] + ['row']].rename(columns=lambda c: c.removesuffix('_11'))
                    g11 = model_gaps(j11, 'aniso', wto)[:, np.searchsorted(WINDS, 5.)]
                    ratio = gb / g11
                    ex = j.gap - ratio * j.gap_11
                    row.update(ratio=float(np.median(ratio)), excess=float(ex.median()),
                               excess_err=float(1.25 * ex.std() / np.sqrt(len(ex))), n_pairs=len(j))
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ss.OUT / 'calib_groups.csv', index=False)
    print(out[['band', 'detL', 'detR', 'n', 'gap', 'level', 'cams_speed'] +
              [c for c in ('ratio', 'excess', 'excess_err') if c in out]].round(4).to_string(index=False))


# ---------------------------------------------------------------- 3. fit over the scenes
def fit():
    from scipy.optimize import least_squares
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / '55KDV_*' / 'calib_groups.csv')))],
                   ignore_index=True)
    df['group'] = df.sat + '_' + df.baseline
    df['pair'] = df.detL.astype(str) + '-' + df.detR.astype(str)
    print(f'{df.scene.nunique()} scenes: {df.groupby("group").scene.nunique().to_dict()}')
    print(df.groupby(['scene', 'band']).size().unstack().to_string())

    # relative, model-free
    rel = df.dropna(subset=['excess'])
    print('\n1. relative offsets: gap(b) - r_b gap(B11) = delta(b) - r_b delta(B11), % (per scene, then over scenes)')
    tab = (100 * rel.pivot_table(index=['group', 'band', 'pair'], columns='scene', values='excess')).round(2)
    print(tab.to_string())
    summ = rel.groupby(['group', 'band', 'pair']).excess.agg(['mean', 'std', 'count'])
    summ['sem'] = summ['std'] / np.sqrt(summ['count'])
    print((100 * summ[['mean', 'std', 'sem']]).round(2).join(summ['count']).to_string())
    summ.to_csv(ROOT / 'calib_fit_relative.csv')

    # absolute, per group and model: delta(band, pair) + one wind per scene
    res_all = []
    for group, g in df.groupby('group'):
        scenes = sorted(g.scene.unique())
        keys = sorted(set(zip(g.band, g.pair)))
        if len(scenes) < 3:
            print(f'\n{group}: {len(scenes)} scenes, too few for the absolute fit')
            continue
        for m in MODELS:
            curves = g[[f'{m}_{u}' for u in WINDS]].values
            si = g.scene.map({s: i for i, s in enumerate(scenes)}).values
            ki = np.array([keys.index(k) for k in zip(g.band, g.pair)])
            w = 1 / np.maximum(g.gap_err.values, 0.003)

            def resid(p):
                U, d = p[:len(scenes)], p[len(scenes):]
                mod = np.array([np.interp(U[si[i]], WINDS, curves[i]) for i in range(len(g))])
                return w * (g.gap.values - d[ki] - mod)

            p0 = np.r_[np.clip(g.groupby('scene').cams_speed.median().reindex(scenes).values, 1, 14), np.zeros(len(keys))]
            lo = np.r_[np.full(len(scenes), WINDS[0]), np.full(len(keys), -0.3)]
            hi = np.r_[np.full(len(scenes), WINDS[-1]), np.full(len(keys), 0.3)]
            sol = least_squares(resid, p0, bounds=(lo, hi), x_scale=np.r_[np.ones(len(scenes)), 0.01 * np.ones(len(keys))])
            J = sol.jac
            dof = max(len(g) - len(p0), 1)
            s2 = 2 * sol.cost / dof
            try:
                cov = np.linalg.inv(J.T @ J) * s2
                err = np.sqrt(np.diag(cov))
            except np.linalg.LinAlgError:
                err = np.full(len(p0), np.nan)
            # with the wind fixed at CAMS: delta only
            U_c = p0[:len(scenes)]
            mod_c = np.array([np.interp(U_c[si[i]], WINDS, curves[i]) for i in range(len(g))])
            d_cams = pd.Series(g.gap.values - mod_c).groupby(ki).median()
            for j, k in enumerate(keys):
                res_all.append(dict(group=group, model=m, band=k[0], pair=k[1], delta=sol.x[len(scenes) + j],
                                    delta_err=err[len(scenes) + j], delta_cams_wind=d_cams.get(j, np.nan),
                                    rms_weighted=np.sqrt(2 * sol.cost / len(g))))
            print(f'\n{group}, {m}: weighted rms {np.sqrt(2 * sol.cost / len(g)):.2f}, winds (fit / CAMS):')
            print('  ' + ', '.join(f'{s[6:]} {u:.1f}/{c:.1f}' for s, u, c in zip(scenes, sol.x[:len(scenes)], U_c)))
    res = pd.DataFrame(res_all)
    res.to_csv(ROOT / 'calib_fit_absolute.csv', index=False)
    print('\n2. absolute offsets delta (%), free wind per scene [and with the CAMS wind]')
    for c in ('delta', 'delta_err', 'delta_cams_wind'):
        res[c] = 100 * res[c]
    print(res.pivot_table(index=['group', 'band', 'pair'], columns='model',
                          values=['delta', 'delta_err', 'delta_cams_wind']).round(2).to_string())


if __name__ == '__main__':
    if '--fit' in sys.argv:
        fit()
    elif '--extract' in sys.argv:
        extract()
    else:
        sys.exit(__doc__)
