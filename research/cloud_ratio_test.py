"""Inter-detector gain test without glint: jump of the B12 / B11 ratio over bright targets (clouds, land) across the
detector boundaries of Sentinel-2 L1C tiles.

For a pixel seen by detector d12 in B12 and d11 in B11, rho12 / rho11 = (surface ratio) x g12(d12) / g11(d11). On each
side of a boundary only the pixels seen by the same detector in both bands are kept (footprints DETFOO of each band,
whose boundaries are offset); the jump of the median ratio between the two sides is

    g12(R) / g12(L) / (g11(R) / g11(L)) - 1 ~ delta12 - delta11,

the quantity measured by the glint gaps (research/calib_fit.py, there delta12 - r delta11 with r ~ 1.24). The
directional reflectance of clouds changes little over the 3 deg between the two detectors, and identically in the two
bands, so the geometry hardly enters.

    ~/.local/bin/runjob -m 10G -n cloud_ratio -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/cloud_ratio_test.py 20230212 20231020 20231015 20231104'
Output: /data/grs/cache/research/slope_stats/cloud_ratio_test.csv (blocks), printed summary.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import GRSdriver

OUT = Path('/data/grs/cache/research/slope_stats')
K0, K1 = 3, 40          # pixels (20 m) kept on each side, from the furthest of the two band boundaries
ROWS = 50               # blocks of 1 km along the boundary
NMIN = 30               # bright pixels on each side of a block
BRIGHT = 0.2            # B11 TOA threshold: clouds and bright land, above the sea glint


def scene(date):
    safe = glob.glob(f'/data/satellite/Sentinel-2/L1C/55KDV/{date[:4]}/{date[4:6]}/{date[6:]}/S2?_MSIL1C_{date}T*_R016_*.SAFE')[0]
    l1c = GRSdriver.Sentinel2Driver(safe, resolution=20, resolution_angle=20, band_idx=[11, 12])
    l1c.load_product()
    b11 = l1c.prod.bands.sel(wl=1610, method='nearest').values.astype(np.float32)
    b12 = l1c.prod.bands.sel(wl=2190, method='nearest').values.astype(np.float32)
    d11 = l1c.get_detector_mask(bandId=11, resolution=20)
    d12 = l1c.get_detector_mask(bandId=12, resolution=20)
    assert d11.shape == b11.shape, (d11.shape, b11.shape)
    sat, baseline = Path(safe).name[:3], Path(safe).name.split('_')[3]
    ok = (b11 > BRIGHT) & (b12 > 0.02) & (b11 < 1.2)
    ratio = np.where(ok, b12 / np.where(ok, b11, 1), np.nan)
    print(f'{date} {sat} {baseline}: bright pixels {ok.mean() * 100:.1f} %', flush=True)
    del l1c

    rows = []
    ny = b11.shape[0]
    for r0 in range(0, ny - ROWS + 1, ROWS):
        acc = {}
        for r in range(r0, r0 + ROWS):
            t12 = np.nonzero((d12[r, 1:] != d12[r, :-1]) & (d12[r, 1:] > 0) & (d12[r, :-1] > 0))[0]
            t11 = np.nonzero((d11[r, 1:] != d11[r, :-1]) & (d11[r, 1:] > 0) & (d11[r, :-1] > 0))[0]
            for c12 in t12:
                dl, dr = d12[r, c12], d12[r, c12 + 1]
                c11 = [c for c in t11 if d11[r, c] == dl and d11[r, c + 1] == dr]
                if not c11:
                    continue
                c11 = c11[np.argmin(np.abs(np.array(c11) - c12))]
                lo, hi = min(c11, c12), max(c11, c12)
                L = slice(max(lo - K1, 0), max(lo - K0 + 1, 0))
                R = slice(hi + 1 + K0, hi + 1 + K1)
                # pure pixels: same detector in both bands
                pl = (d11[r, L] == dl) & (d12[r, L] == dl)
                pr = (d11[r, R] == dr) & (d12[r, R] == dr)
                a = acc.setdefault((int(dl), int(dr)), dict(L=[], R=[], lvl=[], sep=[]))
                a['L'].append(ratio[r, L][pl]); a['R'].append(ratio[r, R][pr])
                a['lvl'].append(b11[r, L][pl]); a['sep'].append(hi - lo)
        for (dl, dr), a in acc.items():
            L, R = np.concatenate(a['L']), np.concatenate(a['R'])
            L, R = L[np.isfinite(L)], R[np.isfinite(R)]
            if len(L) < NMIN or len(R) < NMIN:
                continue
            mL, mR = np.median(L), np.median(R)
            lv = np.concatenate(a['lvl'])
            rows.append(dict(date=date, sat=sat, baseline=baseline, row=r0, detL=dl, detR=dr, nL=len(L), nR=len(R),
                             ratioL=mL, ratioR=mR, jump=2 * (mR - mL) / (mR + mL),
                             level=float(np.nanmedian(lv[np.isfinite(lv) & (lv > BRIGHT)])) if np.any(lv > BRIGHT) else np.nan,
                             band_offset_px=float(np.median(a['sep']))))
    return pd.DataFrame(rows)


def main():
    dates = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--from-csv' in sys.argv:
        tab = pd.read_csv(OUT / 'cloud_ratio_test.csv')
    else:
        tab = pd.concat([scene(d) for d in dates], ignore_index=True)
        tab.to_csv(OUT / 'cloud_ratio_test.csv', index=False)
    tab['pair'] = tab.detL.astype(str) + '-' + tab.detR.astype(str)
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    g = tab.groupby(['sat', 'baseline', 'date', 'pair'])
    s = g.jump.agg(['median', 'count'])
    s['err'] = g.jump.agg(lambda x: 1.25 * x.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan)
    s['level'] = g['level'].median()
    s['band_offset_px'] = g['band_offset_px'].median()
    s[['median', 'err']] *= 100
    print('\njump of the B12/B11 ratio over bright targets (%), right minus left, per scene and detector pair '
          '(blocks of 1 km with >= 30 bright pixels on each side)')
    print(s.round(2).to_string())
    print('\nper satellite and baseline, pairs of the glint subset (6-7, 7-8, 8-9) and all pairs (median of the scenes)')
    print((100 * tab.groupby(['sat', 'baseline', 'pair']).jump.median()).unstack().round(2).to_string())


if __name__ == '__main__':
    main()
