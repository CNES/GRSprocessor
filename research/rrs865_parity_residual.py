r"""Rrs(865) detector-parity residual of the GRS default run on the 55KDV glint dates.

rrs865_water_type_check.py (2016-11-15): the water is clear (real Rrs(865) negligible) but the GRS Rrs(865) follows the
detector parity (+5.4e-4 / -1.7 to -3.0e-4 sr-1), spectrally flat (783/865 ~1, against 1.82 for water-leaving
reflectance, Ruddick et al. 2006). Here, for each date with a GRS run (off.nc, p_slope 0, cm_iso):
  - detector of each pixel from the B8A detector mask (GRSdriver get_detector_mask);
  - water (GRS mask 0, finite Rrs), no land within 300 m, more than 10 px from a detector edge;
  - per detector: medians of Rrs(490, 665, 783, 865, 1610, 2190), BRDFg, aot550, ratio of the medians 783/865;
  - local step across each detector boundary: median Rrs (and BRDFg) at 6-25 px on each side (spatial trends cancel).
One date per call (GRSdriver memory); --summary gathers rrs865_parity/summary_<date>.csv.

    for d in 20151211 20160209 ...; do ~/.local/bin/runjob -m 8G -n rrs865_par -f -- /bin/bash -c "cd <worktree> && \
        PYTHONPATH=\$PWD/research:\$PWD:\$PWD/../GRSdriver_2.2.0 ~/anaconda3/envs/py12/bin/python -u \
        research/rrs865_parity_residual.py 55KDV_\$d"; done
    ~/anaconda3/envs/py12/bin/python research/rrs865_parity_residual.py 55KDV_20161115 --summary
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, minimum_filter, maximum_filter, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402
import glint_tiles as gt  # noqa: E402

OUT = Path('/data/grs/cache/research/slope_stats/rrs865_parity')
OUT.mkdir(exist_ok=True)
WL = (490, 665, 783, 865, 1610, 2190)
EDGE = 10
NEAR = (6, 25)


def summary():
    s = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('summary_2*.csv'))])
    s.to_csv(OUT / 'summary.csv', index=False)
    det = s[s.kind == 'detector']
    stp = s[s.kind == 'step']
    pd.set_option('display.width', 250)
    print('per date: parity medians of Rrs(865) (pixel-weighted over the detectors with >= 50000 px), local steps')
    rows = []
    for date, g in det.groupby('date'):
        g = g[g.n >= 50000]
        r = dict(date=date, sat=g.sat.iloc[0], baseline=g.baseline.iloc[0], dets=','.join(str(int(x)) for x in g.det))
        for p in (0, 1):
            gp = g[g.parity == p]
            r[f'r865_p{p}'] = np.average(gp.rrs865, weights=gp.n) if len(gp) else np.nan
            r[f'brdfg_p{p}'] = np.average(gp.brdfg, weights=gp.n) if len(gp) else np.nan
        r['diff_even_odd'] = r['r865_p0'] - r['r865_p1']
        r['ratio783_865'] = np.average(g.ratio783_865, weights=g.n)
        sd = stp[stp.date == date]
        # step oriented as even-detector side minus odd-detector side
        st = np.where(sd.parity_a == 0, sd.step865, -sd.step865)
        r['steps_even_minus_odd'] = ', '.join(f'{x:+.1e}' for x in st)
        r['step_mean'] = np.mean(st) if len(st) else np.nan
        r['step783_mean'] = np.mean(np.where(sd.parity_a == 0, sd.step783, -sd.step783)) if len(sd) else np.nan
        r['step1610_mean'] = np.mean(np.where(sd.parity_a == 0, sd.step1610, -sd.step1610)) if len(sd) else np.nan
        r['step_brdfg_mean'] = np.mean(np.where(sd.parity_a == 0, sd.step_brdfg, -sd.step_brdfg)) if len(sd) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f'{v:+.2e}' if abs(v) < 0.01 else f'{v:.3f}'))
    t.to_csv(OUT / 'summary_dates.csv', index=False)


def main():
    date = ss.SCENE.split('_')[1]
    l1c = ss.load_l1c(band_idx=[8])
    prod = l1c.prod
    t_ = l1c.transform_angle
    det = l1c.get_detector_mask(bandId=8, resolution=20)
    if det.shape != (prod.sizes['y'], prod.sizes['x']):
        det = det[np.ix_(np.round((prod.y.values - t_.f) / t_.e - 0.5).astype(int),
                         np.round((prod.x.values - t_.c) / t_.a - 0.5).astype(int))]
    det = det.astype(int)
    name = Path(ss.SAFE).name
    sat, baseline = name[:3], name.split('_')[3]
    del l1c, prod
    off, water = gt.load_water()
    water &= off.mask.values == 0
    rrs = {w: off.Rrs.sel(wl=w).values for w in WL}
    brdf = off.BRDFg.values
    aot = off.aot550.values
    sea = water & (uniform_filter(water.astype(float), 2 * gt.BOX + 1) > 0.999)
    inner = (minimum_filter(det, 2 * EDGE + 1) == det) & (maximum_filter(det, 2 * EDGE + 1) == det)
    print(f'{ss.SCENE} ({sat} {baseline}, grsdriver {off.attrs.get("grsdriver_commit")}): {sea.sum()} sea pixels; '
          f'detectors {sorted(set(np.unique(det[sea])) - {0})}', flush=True)
    rows = []
    for d in sorted(set(np.unique(det[sea])) - {0}):
        s = sea & inner & (det == d)
        if s.sum() < 1000:
            continue
        r = dict(date=date, sat=sat, baseline=baseline, kind='detector', det=d, parity=d % 2, n=int(s.sum()),
                 brdfg=float(np.median(brdf[s])), aot550=float(np.nanmedian(aot[s])))
        for w in WL:
            r[f'rrs{w}'] = float(np.median(rrs[w][s]))
        r['ratio783_865'] = r['rrs783'] / r['rrs865'] if r['rrs865'] > 1e-4 else np.nan
        rows.append(r)
        print(f'  det {d} (parity {d % 2}): n {s.sum():8d}, Rrs865 {r["rrs865"]:+.2e}, 783 {r["rrs783"]:+.2e}, '
              f'1610 {r["rrs1610"]:+.2e}, 2190 {r["rrs2190"]:+.2e}, 665 {r["rrs665"]:+.2e}, BRDFg {r["brdfg"]:.4f}, '
              f'aot550 {r["aot550"]:.3f}', flush=True)
    dets = sorted(set(np.unique(det[sea])) - {0})
    for a, b in zip(dets[:-1], dets[1:]):
        if b != a + 1:
            continue
        da = distance_transform_edt(det != b)        # distance to detector b, for the pixels of a
        db = distance_transform_edt(det != a)
        sa = sea & (det == a) & (da >= NEAR[0]) & (da <= NEAR[1])
        sb = sea & (det == b) & (db >= NEAR[0]) & (db <= NEAR[1])
        if sa.sum() < 500 or sb.sum() < 500:
            continue
        r = dict(date=date, sat=sat, baseline=baseline, kind='step', det=a, det_b=b, parity_a=a % 2,
                 n=int(min(sa.sum(), sb.sum())), step_brdfg=float(np.median(brdf[sa]) - np.median(brdf[sb])))
        for w in WL:
            r[f'step{w}'] = float(np.median(rrs[w][sa]) - np.median(rrs[w][sb]))
        rows.append(r)
        print(f'  step det {a} - det {b}: Rrs865 {r["step865"]:+.2e}, 783 {r["step783"]:+.2e}, 1610 {r["step1610"]:+.2e}, '
              f'2190 {r["step2190"]:+.2e}, 490 {r["step490"]:+.2e}, BRDFg {r["step_brdfg"]:+.4f} (n {r["n"]})', flush=True)
    pd.DataFrame(rows).to_csv(OUT / f'summary_{date}.csv', index=False)


if __name__ == '__main__':
    summary() if '--summary' in sys.argv else main()
