"""Wind speed from the sunglint gap at the detector boundaries of Sentinel-2/MSI (Fougnie et al. 2016).

At a boundary between two detector modules the same sea is seen in two directions a few tenths of a degree
apart. The normalized gap of the glint, 2 (g_R - g_L) / (g_R + g_L) (their Eq. 5, path reflectance removed,
Eq. 4), only depends on the geometry, the wind and the shape of the slope density. It is inverted for the
wind on each segment (one boundary x a block of rows), with the coxmunk glint of the left and right geometries
on a grid of winds, for the two slope statistics of ``settings: slope_stats``.

Glint of the bands:

* ``BRDFg``: B11 (1610 nm) glint of the GRSprocessor run ``off`` of research/slope_stats.py (atmosphere removed by
  GRSprocessor with its retrieved AOT, transmittances divided out; ``BRDFg`` comes from the first SWIR band);
* B11, B12 (2190 nm) and B8A (865 nm): TOA minus a constant path reflectance a, the intercept of the regression of
  the TOA on ``BRDFg`` over 1 km block medians (model-free: the glint of the two bands is proportional at
  nearly the same geometry; the block medians remove the waves, which move between the band acquisitions).

Each band has its own boundaries (the footprints of the bands are offset) and its own directions, so the three
bands are three independent retrievals of the same wind: their agreement tests the geometry of the metadata.

Usage (from the worktree root; needs the ``off`` run of research/slope_stats.py):
    ~/.local/bin/runjob -m 10G -n wind_gap -f -- /bin/bash -c 'cd <worktree> && \\
        PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 ~/anaconda3/envs/py12/bin/python -u research/wind_from_gap.py 55KDV_20161115'
Outputs in /data/grs/cache/research/slope_stats/<scene>/: wind_gap_segments.csv, wind_gap.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402  (scene from the command line, paths, L1C loader, boundaries)

sys.path.insert(1, str(ss.REPO.parent.parent / 'vrtc' / 'coxmunk'))
from coxmunk import sunglint  # noqa: E402
from coxmunk.water import refractive_index  # noqa: E402

#: bands of the retrieval: driver index, refractive index of sea water (coxmunk.water.refractive_index, Harmel et al.
#: 2018 composite, 20 degC, 33 PSU: 1.320, 1.2995, 1.333; formerly Hale and Querry 1973: 1.317, 1.29, 1.329)
BANDS = {wl: dict(idx=idx, m=float(refractive_index(wl))) for wl, idx in ((1610, 11), (2190, 12), (865, 8))}
#: glint sources: B11 from the GRSprocessor BRDFg (atmosphere and AOT of the run removed) and every band as TOA - a
SOURCES = [('BRDFg', 1610), ('B11', 1610), ('B12', 2190), ('B8A', 865)]
STATS = {'cm_iso': dict(stats='cm_iso', sigma2_coef=(0.586 / 195.3, 1. / 195.3)),
         's2_aeronet_2026': dict(preset='s2_aeronet_2026')}
WINDS = np.round(np.arange(0.3, 20.01, 0.1), 2)
K0, K1, ROWS = 4, 16, 25        # pixels 4-16 (80-320 m) on each side, blocks of 25 rows (500 m)
BLOCK = 50                      # 1 km blocks of the path-reflectance regression


def block_median(img, n=BLOCK):
    ny, nx = (s // n * n for s in img.shape)
    return np.nanmedian(img[:ny, :nx].reshape(ny // n, n, nx // n, n).transpose(0, 2, 1, 3).reshape(
        ny // n, nx // n, -1), axis=-1)


def path_reflectance(toa, ref, water):
    """Intercept a and slope b of toa = a + b ref over the 1 km block medians of the water pixels"""
    t, r = block_median(np.where(water, toa, np.nan)), block_median(np.where(water, ref, np.nan))
    ok = np.isfinite(t) & np.isfinite(r)
    b, a = np.polyfit(r[ok], t[ok], 1)
    return a, b


def segments(glint, dj, geo, wind):
    """Median glint and geometry on each side of each boundary, per block of ROWS rows"""
    per_row = [ss.row_boundaries(dj[r], K1) for r in range(glint.shape[0])]
    nmode = np.bincount([len(c) for c in per_row]).argmax()
    out = []
    for r0 in range(0, glint.shape[0] - ROWS + 1, ROWS):
        for nb in range(nmode):
            sides = {'L': [], 'R': []}
            for r in range(r0, r0 + ROWS):
                if len(per_row[r]) != nmode:
                    continue
                c = per_row[r][nb]
                if c - K1 < 0 or c + 1 + K1 > glint.shape[1]:
                    continue
                sides['L'].append((r, slice(c - K1 + 1, c - K0 + 2)))
                sides['R'].append((r, slice(c + K0, c + 1 + K1)))
            if not sides['L']:
                continue
            seg = dict(row=r0 + ROWS // 2, boundary=nb, col=int(np.median([s.start for _, s in sides['R']])) - K0)
            good = True
            for k, idx in sides.items():
                g = np.concatenate([glint[r, s] for r, s in idx])
                if np.isfinite(g).sum() < 0.5 * g.size:
                    good = False
                    break
                seg[f'g{k}'] = np.nanmedian(g)
                for v in ('sza', 'vza', 'raa'):
                    seg[f'{v}{k}'] = np.nanmedian(np.concatenate([geo[v][r, s] for r, s in idx]))
            if good:
                seg['cams'] = np.nanmedian(wind[r0:r0 + ROWS, max(seg['col'] - K1, 0):seg['col'] + K1])
                out.append(seg)
    return pd.DataFrame(out)


def model_gaps(seg, m, stats_kw):
    """Normalized gap of the coxmunk glint (nseg, nwinds) for the left / right geometries of the segments"""
    shape = (len(seg), len(WINDS))
    ws = np.broadcast_to(WINDS, shape).copy()
    g = {}
    for k in ('L', 'R'):
        geom = {v: np.broadcast_to(seg[f'{v}{k}'].values[:, None], shape).copy() for v in ('sza', 'vza', 'raa')}
        sg = sunglint(sza=geom['sza'], vza=geom['vza'], azi=geom['raa'], m=m)
        g[k] = sg.sunglint(ws=ws, shadow=True, **stats_kw)[0]
    return 2 * (g['R'] - g['L']) / (g['R'] + g['L'])


def invert(gap_obs, gap_mod):
    """Wind of the closest model gap; NaN at the edges of WINDS or for a sign opposite to the model"""
    i = np.argmin(np.abs(gap_mod - gap_obs[:, None]), axis=1)
    u = WINDS[i]
    edge = (i == 0) | (i == len(WINDS) - 1)
    sign = np.sign(gap_mod[np.arange(len(i)), i]) != np.sign(gap_obs)
    # sensitivity: change of the wind for a change of 1 % (absolute) of the gap
    dgdu = np.gradient(gap_mod, WINDS, axis=1)[np.arange(len(i)), i]
    return np.where(edge | sign, np.nan, u), np.abs(0.01 / dgdu)


def main():
    off = xr.open_dataset(ss.OUT / 'off.nc')
    l1c = ss.load_l1c(band_idx=[b['idx'] for b in BANDS.values()])
    prod = l1c.prod
    assert np.allclose(prod.x, off.x) and np.allclose(prod.y, off.y), 'grids of the L1C and of the run differ'
    brdfg = off.BRDFg.values.astype(float)
    water = np.isfinite(off.Rrs.sel(wl=865).values) & np.isfinite(brdfg)
    wind = off.wind.values
    sza = prod.sza.values if prod.sza.ndim == 2 else None
    print(f'{ss.SCENE}: water {water.mean() * 100:.0f} %, CAMS wind {np.nanmedian(wind[water]):.1f} m/s', flush=True)

    tabs = []
    for src, wl in SOURCES:
        bd = BANDS[wl]
        if src == 'BRDFg':
            glint, a, b = np.where(water, brdfg, np.nan), 0., 1.
        else:
            toa = prod.bands.sel(wl=wl, method='nearest').values.astype(float)
            a, b = path_reflectance(toa, brdfg, water)
            glint = np.where(water, toa - a, np.nan)
        geo = {'sza': sza if sza is not None else prod.sza.sel(wl=wl, method='nearest').values,
               'vza': prod.vza.sel(wl=wl, method='nearest').values,
               'raa': prod.raa.sel(wl=wl, method='nearest').values}
        seg = segments(glint, ss.direction_jumps(prod, wl), geo, wind)
        seg['gap'] = 2 * (seg.gR - seg.gL) / (seg.gR + seg.gL)
        seg['dview'] = np.degrees(np.hypot(np.radians(seg.vzaR - seg.vzaL),
                                           np.sin(np.radians(0.5 * (seg.vzaR + seg.vzaL)))
                                           * np.radians(((seg.raaR - seg.raaL + 180) % 360) - 180)))
        seg['tilt'] = 0.5 * (ss_facet_tilt(seg.szaL, seg.vzaL, seg.raaL) + ss_facet_tilt(seg.szaR, seg.vzaR, seg.raaR))
        for k, kw in STATS.items():
            gm = model_gaps(seg, bd['m'], kw)
            seg[f'U_{k}'], seg[f'dU_{k}'] = invert(seg.gap.values, gm)
            seg[f'gap_{k}_cams'] = [np.interp(c, WINDS, gm[j]) for j, c in enumerate(seg.cams.values)]
        seg.insert(0, 'wl', wl)
        seg.insert(0, 'src', src)
        print(f'\n{src}: path reflectance a = {a:.4f} (slope {b:.2f} on BRDFg), {len(seg)} segments, '
              f'view change {seg.dview.median():.2f} deg, facet tilt {seg.tilt.median():.1f} deg', flush=True)
        tabs.append(seg)
    seg = pd.concat(tabs, ignore_index=True)
    seg = seg[seg[['gL', 'gR']].min(axis=1) > 0.005]       # in the glint only
    seg.to_csv(ss.OUT / 'wind_gap_segments.csv', index=False)

    cols = ['gap', *[f'gap_{k}_cams' for k in STATS], *[f'U_{k}' for k in STATS], *[f'dU_{k}' for k in STATS], 'cams']
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    summ = seg.groupby(['src', 'boundary'], sort=False)[cols].median()
    summ[[c for c in summ if c.startswith('gap')]] *= 100
    print('\nmedians per band and boundary (gaps in %, winds in m/s; dU: wind change for 1 % of gap)')
    print(summ.round(2).to_string())
    print('\nretrieved wind, median [16-84 percentiles] over the segments; valid fraction')
    for src, s in seg.groupby('src', sort=False):
        line = [f'{src:6s}']
        for k in STATS:
            u = s[f'U_{k}']
            line.append(f'{k}: {u.median():5.2f} [{u.quantile(0.16):.1f}-{u.quantile(0.84):.1f}] ({u.notna().mean() * 100:.0f} %)')
        print('  '.join(line))
    plot(seg)


def ss_facet_tilt(sza, vza, raa):
    s, v, p = np.radians(sza), np.radians(vza), np.radians(raa)
    cos_a = np.cos(p) * np.sin(v) * np.sin(s) + np.cos(v) * np.cos(s)
    return np.degrees(np.arccos((np.cos(s) + np.cos(v)) / np.sqrt(2 * (1 + cos_a))))


def plot(seg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bands = list(dict.fromkeys(seg.src))
    fig, ax = plt.subplots(2, len(bands), figsize=(5.2 * len(bands), 9), constrained_layout=True)
    for j, wl in enumerate(bands):
        s = seg[seg.src == wl]
        a = ax[0, j]
        for k, c in zip(STATS, ('C0', 'C3')):
            a.plot(100 * s[f'gap_{k}_cams'], 100 * s.gap, 'o', ms=3, color=c, label=f'model {k} at CAMS wind')
        lim = 100 * np.nanmax(np.abs(s[['gap', *[f'gap_{k}_cams' for k in STATS]]].values))
        a.plot([-lim, lim], [-lim, lim], 'k--', lw=0.8)
        a.set_xlabel('model gap (%)'); a.set_ylabel('observed gap (%)'); a.set_title(f'{wl} ({s.wl.iloc[0]} nm)'); a.legend(fontsize=8)
        a = ax[1, j]
        for k, c in zip(STATS, ('C0', 'C3')):
            a.plot(s.row * ss.RESOLUTION / 1e3, s[f'U_{k}'], 'o', ms=3, color=c, label=f'wind {k}')
        a.plot(s.row * ss.RESOLUTION / 1e3, s.cams, 'k.', ms=2, label='CAMS')
        a.set_xlabel('row (km from the top)'); a.set_ylabel('wind (m/s)'); a.set_ylim(0, 20); a.legend(fontsize=8)
    fig.savefig(ss.OUT / 'wind_gap.png', dpi=90)
    print('figure', ss.OUT / 'wind_gap.png')


if __name__ == '__main__':
    main()
