"""Parallax cloud test on Sentinel-2 glint scenes (55KDV): height of the features from the band-to-band shift.

A point at height h is projected on the ground shifted by h tan(vza_b) away from the sensor (azimuth vaa_b + 180) in
band b, so between bands i and j the image of an elevated feature moves by h d1, d1 = per-metre displacement from the
per-band geometry (GRSdriver view-vector planes). d1 is along track and flips sign between odd and even detectors
(mirrored band order). The waves of the glint also move between the acquisitions (phase speed x 2 s), but not with
the detector parity.

Per window (32 x 32 pixels of 20 m, 640 m) of high-passed images, the shift s of band j relative to band i is measured
by phase correlation (1/20 pixel). Then

    s = h d1 + m,

m the drift of the feature (wave phase speed, cloud wind) x the time lag. h_raw = s . d1 / |d1|^2; the drift is
estimated per scene and class as the part common to both parities, m_along = (median h_raw|d1| over odd + over even) / 2
along d1, and removed: h = h_raw - m . d1 / |d1|^2.

The zero of the heights is sea level, set per detector (it absorbs the residual inter-band registration of the L1C,
0.1-0.65 pixel per detector and date, i.e. 100-700 m of height) from the clear water away from clouds (windows beyond
NEAR windows of one with B11 99th percentile > CLOUD_P99). This needs the glint, which gives the sea its texture: a
detector is a glint detector, and gets a zero, only with >= NREF_MIN such windows, of which >= VALID_MIN valid, and a
zero within +-ZERO_MAX. Without glint (dark water, no texture: the shifts are noise) the detector gets no zero, no
heights and no flag. Reefs do not help: B8A does not see submerged reefs (tested on 2016-04-09).
Parallax cloud flag: valid window of a glint detector higher than H_CLOUD.

Pairs: B02-B8A (2.055 s, the main one), B02-B04 (1.005 s, check). Classes: cloud (median B11 > 0.15), glint water
(GRSprocessor clear water > 90 % of the window, B11 < 0.12; without a GRSprocessor run, water = B11 < 0.08,
B8A < 1.3 B04, B04 < 0.15), other.

    ~/.local/bin/runjob -m 10G -n parallax -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.2.0 \\
        ~/anaconda3/envs/py12/bin/python -u research/parallax_clouds.py <date>'
Windows with a phase-correlation error >= ERR_MAX (no texture, e.g. dark water without glint) get no height; a
detector with fewer than NREF_MIN valid clear-water windows has no zero, and no heights.
Run one date per process (memory): for d in ...; do python research/parallax_clouds.py $d; done; then --summary.
Outputs in /data/grs/cache/research/slope_stats/parallax/: windows_<date>.csv, parallax_<date>.png,
summary_<date>.csv, summary.csv.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter
from skimage.registration import phase_cross_correlation

import GRSdriver

ROOT = Path('/data/grs/cache/research/slope_stats')
OUT = ROOT / 'parallax'
OUT.mkdir(exist_ok=True)
SUBSET = (455760, 7925620, 509760, 7970620)
ERR_MAX = 0.9      # phase-correlation error above which a window has no usable texture (dark water without glint)
NREF_MIN = 30      # valid clear-water windows needed to set the zero of a detector
VALID_MIN = 0.4    # fraction of valid clear-water windows for a glint detector (tuned on 19 dates)
ZERO_MAX = 1000.   # largest zero (m of height, ~1 pixel of B8A): beyond, the water shifts are noise
H_CLOUD = 600.     # parallax cloud flag: height above sea level (m); 400 m doubles the false flags far from clouds
CLOUD_P99 = 0.12   # a window with B11 99th percentile above this contains cloud
NEAR = 2           # windows within NEAR windows (1.3 km) of a cloudy one are not used for the zero
BANDS = {'B02': (1, 490), 'B04': (3, 665), 'B8A': (8, 865), 'B11': (11, 1610)}
PAIRS = [('B02', 'B8A'), ('B02', 'B04')]
W = 32
RES = 20.


def highpass(a, n=9):
    a = np.where(np.isfinite(a), a, np.nanmedian(a))
    return a - uniform_filter(a, n)


def unit_displacement(vza, vaa):
    """Ground displacement (East, North) of a point 1 m high, seen from (vza, vaa): away from the sensor"""
    t = np.tan(np.radians(vza))
    return -t * np.sin(np.radians(vaa)), -t * np.cos(np.radians(vaa))


def scene(date):
    safe = glob.glob(f'/data/satellite/Sentinel-2/L1C/55KDV/{date[:4]}/{date[4:6]}/{date[6:]}/S2?_MSIL1C_{date}T*_R016_*.SAFE')[0]
    l1c = GRSdriver.Sentinel2Driver(safe, subset=[SUBSET], resolution=20, resolution_angle=20,
                                    band_idx=[b[0] for b in BANDS.values()])
    l1c.load_product()
    prod = l1c.prod
    saa = l1c.raw_sun_ang.sazi.interp(x=prod.x, y=prod.y).values
    img = {k: prod.bands.sel(wl=wl, method='nearest').values.astype(float) for k, (_, wl) in BANDS.items()}
    geo = {k: (prod.vza.sel(wl=wl, method='nearest').values, (prod.raa.sel(wl=wl, method='nearest').values + saa) % 360)
           for k, (_, wl) in BANDS.items()}
    hp = {k: highpass(v) for k, v in img.items() if k != 'B11'}
    t_ = l1c.transform_angle
    det = l1c.get_detector_mask(bandId=8, resolution=20)
    if det.shape != img['B02'].shape:
        det = det[np.ix_(np.round((prod.y.values - t_.f) / t_.e - 0.5).astype(int),
                         np.round((prod.x.values - t_.c) / t_.a - 0.5).astype(int))]
    off = ROOT / f'55KDV_{date}' / 'off.nc'
    if off.exists():
        o = xr.open_dataset(off)
        water = (o.mask.values == 0) & np.isfinite(o.Rrs.sel(wl=865).values)
        wsrc = 'grs'
    else:   # no GRSprocessor run: water from the L1C (dark SWIR, no red edge, not bright)
        water = (img['B11'] < 0.08) & (img['B8A'] < 1.3 * img['B04']) & (img['B04'] < 0.15)
        wsrc = 'l1c'
    sat = Path(safe).name[:3]

    rows = []
    ny, nx = det.shape
    for r0 in range(0, ny - W + 1, W):
        for c0 in range(0, nx - W + 1, W):
            sl = (slice(r0, r0 + W), slice(c0, c0 + W))
            d = det[sl]
            if d.min() != d.max() or d.min() == 0:      # one detector only
                continue
            b11 = np.nanmedian(img['B11'][sl])
            wf = water[sl].mean()
            cls = 'cloud' if b11 > 0.15 else ('water' if wf > 0.9 and b11 < 0.12 else 'other')
            row = dict(date=date, sat=sat, row=r0 + W // 2, col=c0 + W // 2, det=int(d[0, 0]), parity=int(d[0, 0]) % 2,
                       cls=cls, b11=b11, water=wf, water_src=wsrc, b02=np.nanmedian(img['B02'][sl]),
                       b11_p99=np.nanpercentile(img['B11'][sl], 99), b02_tex=np.nanstd(hp['B02'][sl]))
            for i, j in PAIRS:
                a, b = hp[i][sl], hp[j][sl]
                if not (np.isfinite(a).all() and np.isfinite(b).all()) or a.std() == 0 or b.std() == 0:
                    continue
                shift, err, _ = phase_cross_correlation(a, b, upsample_factor=20, normalization=None)
                # shift to apply to b to register it on a = position(i) - position(j), in (row, col) pixels
                sx, sy = -shift[1] * RES, shift[0] * RES        # displacement of band j relative to band i (E, N), m
                ex_i, ey_i = unit_displacement(np.nanmedian(geo[i][0][sl]), np.nanmedian(geo[i][1][sl]))
                ex_j, ey_j = unit_displacement(np.nanmedian(geo[j][0][sl]), np.nanmedian(geo[j][1][sl]))
                d1 = np.array([ex_j - ex_i, ey_j - ey_i])                    # m per m of height
                n2 = d1 @ d1
                row.update({f'{i}{j}_sx': sx, f'{i}{j}_sy': sy, f'{i}{j}_err': err,
                            f'{i}{j}_d1x': d1[0], f'{i}{j}_d1y': d1[1],
                            f'{i}{j}_hraw': (sx * d1[0] + sy * d1[1]) / n2,
                            f'{i}{j}_perp': (sx * d1[1] - sy * d1[0]) / np.sqrt(n2)})
            rows.append(row)
    t = pd.DataFrame(rows)
    # windows near clouds (cloud parallax spills over): never used for the zero
    from scipy.ndimage import binary_dilation
    gi, gj = t.row.values // W, t.col.values // W
    grid = np.zeros((ny // W + 1, nx // W + 1), bool)
    grid[gi, gj] = t.b11_p99.values > CLOUD_P99
    t['near_cloud'] = binary_dilation(grid, iterations=NEAR)[gi, gj]
    # drift common to both parities (along d1), per class; h = h_raw - drift
    for i, j in PAIRS:
        p = f'{i}{j}'
        if f'{p}_hraw' not in t:
            continue
        t[f'{p}_d1'] = np.hypot(t[f'{p}_d1x'], t[f'{p}_d1y'])
        # sign of d1 along a fixed axis (the along-track direction of the even detectors)
        ref = t.loc[t.parity == 0, [f'{p}_d1x', f'{p}_d1y']].median().values
        ref = ref / np.linalg.norm(ref)
        t[f'{p}_sgn'] = np.sign(t[f'{p}_d1x'] * ref[0] + t[f'{p}_d1y'] * ref[1])
        t[f'{p}_along'] = t[f'{p}_hraw'] * t[f'{p}_d1'] * t[f'{p}_sgn']      # shift along the fixed axis (m)
        t[f'{p}_h'] = np.nan
        for cls, s in t.groupby('cls'):
            drift = s.groupby('parity')[f'{p}_along'].median().mean() if s.parity.nunique() == 2 else 0.
            t.loc[s.index, f'{p}_drift'] = drift
            t.loc[s.index, f'{p}_h'] = (s[f'{p}_along'] - drift) * s[f'{p}_sgn'] / s[f'{p}_d1']
        # zero per detector from the clear water away from clouds, glint detectors only (see the docstring)
        t[f'{p}_valid'] = t[f'{p}_err'] < ERR_MAX
        cw = t[(t.cls == 'water') & ~t.near_cloud]
        z = cw.groupby('det').apply(lambda s: pd.Series(dict(
            n=len(s), frac_valid=s[f'{p}_valid'].mean(), zero=s.loc[s[f'{p}_valid'], f'{p}_h'].median())),
            include_groups=False)
        z['glint'] = (z.n >= NREF_MIN) & (z.frac_valid >= VALID_MIN) & (z.zero.abs() <= ZERO_MAX)
        t[f'{p}_reg'] = t.det.map(z.zero.where(z.glint))
        t[f'{p}_glint'] = t.det.map(z.glint).fillna(False).astype(bool)
        if p == 'B02B8A':
            print('  clear water per detector:', z.round(2).to_dict('index'), flush=True)
        t[f'{p}_h'] = (t[f'{p}_h'] - t[f'{p}_reg']).where(t[f'{p}_valid'])
    h = t.B02B8A_h
    t['flag'] = np.where(~t.B02B8A_glint, 'no_glint', np.where(h.isna(), 'invalid', np.where(h > H_CLOUD, 'cloud', 'clear')))
    t.to_csv(OUT / f'windows_{date}.csv', index=False)
    return t, prod, img


def plot(date, t, img):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ny, nx = img['B02'].shape
    ext = [0, nx * RES / 1e3, 0, ny * RES / 1e3]
    fig, ax = plt.subplots(1, 4, figsize=(22, 5), constrained_layout=True)
    rgb = np.dstack([img['B8A'], img['B04'], img['B02']])
    ax[0].imshow(np.clip(rgb / np.nanpercentile(rgb, 99), 0, 1) ** 0.6, extent=ext)
    H = np.full((ny // W, nx // W), np.nan)
    for r in t.itertuples():
        H[r.row // W, r.col // W] = getattr(r, 'B02B8A_h', np.nan)
    im = ax[1].imshow(H / 1e3, extent=ext, cmap='RdBu_r', vmin=-3, vmax=3)
    r = t[t.flag == 'cloud']
    ax[0].plot(r.col * RES / 1e3, (ny - r.row) * RES / 1e3, 'y.', ms=2)
    ax[0].set_title(f'{date} B8A-B04-B02, dots: parallax cloud flag')
    ax[1].set_title('height from the B02-B8A parallax (km), glint detectors'); plt.colorbar(im, ax=ax[1], shrink=0.8)
    for cls, c in (('water', 'C0'), ('cloud', 'C3'), ('other', '0.6')):
        s = t[t.cls == cls]
        ax[2].hist(s.B02B8A_h.clip(-4000, 6000) / 1e3, bins=np.arange(-4, 6.01, 0.1), histtype='step', color=c,
                   label=f'{cls} ({len(s)})', density=True)
    ax[2].set_xlabel('height (km)'); ax[2].legend(); ax[2].set_title('per class')
    s = t[t.cls.isin(['cloud', 'water'])]
    ax[3].scatter(s.B02B8A_h / 1e3, s.B02B04_h / 1e3, s=3, c=np.where(s.cls == 'cloud', 'C3', 'C0'))
    ax[3].plot([-3, 6], [-3, 6], 'k--', lw=0.8); ax[3].set_xlim(-3, 6); ax[3].set_ylim(-3, 6)
    ax[3].set_xlabel('h B02-B8A (km)'); ax[3].set_ylabel('h B02-B04 (km)'); ax[3].set_title('two band pairs')
    fig.savefig(OUT / f'parallax_{date}.png', dpi=80)


def summarize(t, date):
    summ = []
    for cls, s in t.groupby('cls'):
        h = s.B02B8A_h.dropna()
        row = dict(date=date, sat=t.sat.iloc[0], water_src=t.water_src.iloc[0], cls=cls, n=len(s), n_valid=len(h),
                   dets_ref=int(t.groupby('det').B02B8A_reg.first().notna().sum()), dets=t.det.nunique(),
                   glint_dets=','.join(str(d) for d, g in t.groupby('det').B02B8A_glint.first().items() if g),
                   flag_cloud=(s.flag == 'cloud').mean(), flag_clear=(s.flag == 'clear').mean(),
                   flag_none=s.flag.isin(['no_glint', 'invalid']).mean(),
                   reg_offset_m=s.B02B8A_reg.median(), h_median=h.median(), h_p16=h.quantile(0.16),
                   h_p84=h.quantile(0.84), drift_along=s.B02B8A_drift.iloc[0], perp_median=s.B02B8A_perp.median(),
                   frac_h_gt_500=(h > 500).mean() if len(h) else np.nan,
                   corr_pairs=s[['B02B8A_h', 'B02B04_h']].corr().iloc[0, 1] if len(h) > 5 else np.nan)
        if cls == 'water':
            bright = s[s.b11 > s.b11.quantile(0.9)].B02B8A_h.dropna()
            row['bright_glint_frac_h_gt_500'] = (bright > 500).mean() if len(bright) else np.nan
        summ.append(row)
    return pd.DataFrame(summ)


def main():
    """one scene per call (the memory of GRSdriver grows from scene to scene); --summary gathers summary_<date>.csv"""
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    if '--summary' in sys.argv:
        summ = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('summary_2*.csv'))])
        summ.to_csv(OUT / 'summary.csv', index=False)
        print('summary (heights in m, valid windows of the detectors with a zero; drift = common along-track shift, m)')
        print(summ.round(3).to_string(index=False))
        return
    for date in [a for a in sys.argv[1:] if not a.startswith('--')]:
        t, prod, img = scene(date)
        plot(date, t, img)
        summ = summarize(t, date)
        summ.to_csv(OUT / f'summary_{date}.csv', index=False)
        print(summ.round(3).to_string(index=False), flush=True)
        g = t.groupby('det')
        print('  zero per detector (m of height, B02-B8A):', g.B02B8A_reg.first().round(0).to_dict(), flush=True)


if __name__ == '__main__':
    main()
