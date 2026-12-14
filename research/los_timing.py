"""Line of sight of the Sentinel-2 metadata against the inter-band timing (ESA table, Binet et al. 2022).

Odd and even detectors have their band arrays in mirrored order along track, so at a detector boundary the line of sight
of band b jumps along track by

    Delta_b = k (t0 + tau_b),   k ~ 2 V_ground / H (rad/s),

with tau_b the ESA time offset of band b after B02 (Binet et al. 2022, Table 2) and t0 half the odd/even separation of
the arrays nearest to the gap. Delta_b is computed from the viewing-vector planes of each detector (MTD_TL.xml 5 km
grids, evaluated at the centroid of the nodes common to the two detectors) for the 13 bands, and fitted per boundary.
The residuals tell whether the metadata lines of sight of the bands (B8A, B11, B12...) agree with the timing; the
B12/B11 ratio of Delta is the ratio used by research/calib_fit.py.

    ~/anaconda3/envs/py12/bin/python research/los_timing.py
Output: /data/grs/cache/research/slope_stats/los_timing.csv
"""
import glob
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

#: ESA inter-band time offsets after B02 (s), Binet et al. 2022 Table 2; bandId order of the metadata (B10 = 10)
TAU = {0: ('B01', 2.314), 1: ('B02', 0.), 2: ('B03', 0.527), 3: ('B04', 1.005), 4: ('B05', 1.269), 5: ('B06', 1.525),
       6: ('B07', 1.79), 7: ('B08', 0.264), 8: ('B8A', 2.055), 9: ('B09', 2.586), 10: ('B10', 0.851),
       11: ('B11', 1.468), 12: ('B12', 2.085)}
OUT = Path('/data/grs/cache/research/slope_stats')


def grids(mtd):
    root = ET.parse(mtd).getroot()
    out = {}
    for g in root.findall('.//Tile_Angles/Viewing_Incidence_Angles_Grids'):
        b, d = int(g.attrib['bandId']), int(g.attrib['detectorId'])
        z = np.array([[float(v) for v in r.text.split()] for r in g.find('Zenith/Values_List')])
        a = np.array([[float(v) for v in r.text.split()] for r in g.find('Azimuth/Values_List')])
        out[(b, d)] = (z, a)
    return out


def plane(z, a):
    i, j = np.nonzero(np.isfinite(z) & np.isfinite(a))
    s = np.sin(np.radians(z[i, j]))
    ux, uy = s * np.sin(np.radians(a[i, j])), s * np.cos(np.radians(a[i, j]))
    A = np.c_[np.ones(len(i)), i, j]
    cx, *_ = np.linalg.lstsq(A, ux, rcond=None)
    cy, *_ = np.linalg.lstsq(A, uy, rcond=None)
    return cx, cy, set(zip(i, j))


def main():
    rows = []
    for safe in sorted(glob.glob('/data/satellite/Sentinel-2/L1C/55KDV/*/*/*/S2?_MSIL1C_*_R016_*.SAFE')):
        name = Path(safe).name
        date, sat, baseline = name[11:19], name[:3], name.split('_')[3]
        g = grids(glob.glob(f'{safe}/GRANULE/*/MTD_TL.xml')[0])
        dets = sorted({d for _, d in g})
        for dl, dr in zip(dets[:-1], dets[1:]):
            for b, (bname, tau) in TAU.items():
                if (b, dl) not in g or (b, dr) not in g:
                    continue
                cxl, cyl, nl = plane(*g[(b, dl)])
                cxr, cyr, nr = plane(*g[(b, dr)])
                common = nl & nr
                if len(common) < 2:
                    continue
                i, j = np.mean(list(common), axis=0)
                v = np.array([1, i, j])
                du = np.array([cxr @ v - cxl @ v, cyr @ v - cyl @ v])
                rows.append(dict(date=date, sat=sat, baseline=baseline, pair=f'{dl}-{dr}', band=bname, tau=tau,
                                 delta_deg=np.degrees(np.hypot(*du)), az_deg=np.degrees(np.arctan2(*du)) % 360,
                                 nodes=len(common)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / 'los_timing.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 30)

    # fit Delta_b = k (t0 + tau_b) per scene and boundary
    fits = []
    for (date, sat, base, pair), s in t.groupby(['date', 'sat', 'baseline', 'pair']):
        if len(s) < 6:
            continue
        k, c = np.polyfit(s.tau, s.delta_deg, 1)
        res = s.delta_deg - (k * s.tau + c)
        f = dict(date=date, sat=sat, baseline=base, pair=pair, k_deg_s=k, t0=c / k,
                 rms_pct=100 * np.sqrt(np.mean((res / s.delta_deg) ** 2)))
        for bn in ('B8A', 'B11', 'B12'):
            r = s[s.band == bn]
            if len(r):
                f[f'res_{bn}_pct'] = 100 * float(res[r.index[0]] / r.delta_deg.iloc[0])
                f[f'delta_{bn}'] = float(r.delta_deg.iloc[0])
        if 'delta_B12' in f and 'delta_B11' in f:
            f['ratio_12_11'] = f['delta_B12'] / f['delta_B11']
            f['ratio_timing'] = (f['t0'] + 2.085) / (f['t0'] + 1.468)
        fits.append(f)
    fits = pd.DataFrame(fits)
    fits.to_csv(OUT / 'los_timing_fits.csv', index=False)
    cols = ['k_deg_s', 't0', 'rms_pct', 'res_B8A_pct', 'res_B11_pct', 'res_B12_pct', 'delta_B11', 'delta_B12',
            'ratio_12_11', 'ratio_timing']
    print('fit Delta_b = k (t0 + tau_b) over the 13 bands, per boundary: median [min-max] over the scenes of each group')
    for (sat, base, pair), s in fits.groupby(['sat', 'baseline', 'pair']):
        print(f'{sat} {base} {pair} ({len(s)} scenes): ' + ', '.join(
            f'{c} {s[c].median():.3f} [{s[c].min():.3f}, {s[c].max():.3f}]' for c in cols if c in s))
    # residuals of every band, all scenes of the glint pairs
    t = t.merge(fits[['date', 'pair', 'k_deg_s', 't0']], on=['date', 'pair'])
    t['res_pct'] = 100 * (t.delta_deg - t.k_deg_s * (t.t0 + t.tau)) / t.delta_deg
    print('\nresidual of each band (% of Delta), median over the scenes, pairs 6-7 / 7-8 / 8-9')
    sel = t[t.pair.isin(['6-7', '7-8', '8-9'])]
    print(sel.pivot_table(index='band', columns=['sat', 'baseline', 'pair'], values='res_pct', aggfunc='median')
          .round(2).reindex([v[0] for v in TAU.values()]).to_string())


if __name__ == '__main__':
    main()
