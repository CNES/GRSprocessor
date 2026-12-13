"""Viewing geometry of each band and detector, and inter-detector calibration of B8A, B11 and B12.

1. Geometry. The metadata give the viewing zenith and azimuth of each band and detector on a 5 km grid.
   GRSdriver <= 2.1.1 fitted a plane to the zenith and another to the azimuth of each detector, with the nodes
   spread over the tile (step 4991 m); near nadir the azimuth is strongly non-linear (and may wrap at 360), and
   the planes are extrapolated at the detector boundaries. Here the planes are fitted to the components of the
   viewing vector, u = sin(vza) (sin vaa, cos vaa) (East, North), which are nearly linear over a detector, with
   the nodes at ULX + 5000 j, ULY - 5000 i (MTD_TL steps): the method adopted by GRSdriver 2.2.0.
   Fit residuals at the nodes and the direction change across each boundary are compared for both methods.
   - The node residuals of the angle planes are computed here on the true node coordinates: they leave out the
     node-position error of GRSdriver <= 2.1.1.
   - The 'driver' geometry of the boundary table is the one of the GRSdriver on PYTHONPATH: run with
     GRSdriver <= 2.1.1 (worktree GRSdriver_2.1.1) to compare the two methods; with GRSdriver >= 2.2 'driver'
     and 'vector' are the same method.
   - Only B8A, B11 and B12, on the 20 m subset of slope_stats.SUBSET.
   Reference figures (13 bands, whole tile, errors at the true node positions, node-position error of 2.1
   included): GRSdriver tutorial GRSdriver_S2_viewing_angles (docs/source/tutorials, 55KDV 2016-11-15). The
   azimuth spans up to 84 deg over one detector; the angle planes of 2.1 miss the metadata directions by up to
   0.49 deg (B02) and underestimate the direction change across the boundaries by 5-27 % (median per band; up
   to 42 % at one boundary of B02); the vector planes miss them by at most 0.0034 deg (0.0017 deg rms) and
   reproduce the boundary change to 0.02 %. These replace the 0.3 deg and 8-11 % first given in the GRSdriver
   2.2.0 CHANGELOG.

2. Calibration (glint scene). The gap of the glint across a boundary is ~ grad(ln glint) . (n_R - n_L): if the
   change of the facet normal has nearly the same orientation in two bands, the ratio of their gaps is the ratio of
   the sizes of those changes, whatever the wind and the slope statistics. The excess of the observed ratio is the
   difference of the relative calibration offsets of the two bands. The anisotropic Cox-Munk Gaussian (CAMS
   direction) gives the full model gaps for a range of winds.

3. Calibration (glint-free scene of the same tile, orbit and satellite): relative jump of the TOA reflectance at the
   boundaries of each band. A gain offset gives the same relative jump at any signal level.

    ~/.local/bin/runjob -m 10G -n det_geom -f -- /bin/bash -c 'cd <worktree> && PYTHONPATH=$PWD:$PWD/../GRSdriver_2.1.1 \\
        ~/anaconda3/envs/py12/bin/python -u research/detector_geometry.py 55KDV_20161115'
    (GRSdriver_2.1.1: old method in the 'driver' rows; ../GRSdriver (>= 2.2): new method in both. If the worktree
    is gone: git -C ../GRSdriver worktree add --detach ../GRSdriver_2.1.1 2.1.1)
"""
import glob
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_stats as ss  # noqa: E402
import wind_from_gap as wg  # noqa: E402

import GRSdriver  # noqa: E402

BANDS = {865: 8, 1610: 11, 2190: 12}
#: glint-free acquisitions of the same tile, relative orbit and satellite (calibration check)
DARK = {'55KDV_20161115': '/data/satellite/Sentinel-2/L1C/55KDV/2016/05/29/S2A_MSIL1C_20160529T003042_*.SAFE'}
CAMS_TO = {'55KDV_20161115': 348.5}      # CAMS 10 m wind direction (toward, deg), research scratch aniso_gap.py
OUT = ss.OUT


# ---------------------------------------------------------------- geometry
def raw_grids(l1c):
    """Raw angle grids of the metadata, nodes at ULX + COL_STEP j, ULY - ROW_STEP i"""
    root = ET.fromstring(l1c._granule_xml)
    node = root.find('.//Tile_Angles/Sun_Angles_Grid/Zenith')
    col, row = float(node.findtext('COL_STEP')), float(node.findtext('ROW_STEP'))
    geo = root.find('.//Tile_Geocoding')
    ulx, uly = float(geo.findtext("Geoposition[@resolution='10']/ULX")), float(geo.findtext("Geoposition[@resolution='10']/ULY"))
    rv = l1c.raw_view_ang
    nx, ny = rv.sizes['x'], rv.sizes['y']
    x = ulx + col * np.arange(nx)
    y = uly - row * np.arange(ny)
    return rv.assign_coords(x=x, y=y), l1c.raw_sun_ang.assign_coords(x=x, y=y), (col, row)


def vec(vza, vaa):
    v, a = np.radians(vza), np.radians(vaa)
    return np.sin(v) * np.sin(a), np.sin(v) * np.cos(a)


def plane_fit(X, Y, Z):
    A = np.c_[np.ones(X.size), (X - 5e5) / 1e3, (Y - 7.9e6) / 1e3]
    c, *_ = np.linalg.lstsq(A, Z, rcond=None)
    return c, A @ c - Z


def plane_eval(c, X, Y):
    return c[0] + c[1] * (X - 5e5) / 1e3 + c[2] * (Y - 7.9e6) / 1e3


def geometry(l1c, prod):
    """Per band: vector-plane geometry (vza, vaa) on the product grid, fit residuals of both methods"""
    rv, rs, steps = raw_grids(l1c)
    X, Y = np.meshgrid(prod.x.values, prod.y.values)
    saa = rs.sazi.interp(x=prod.x, y=prod.y).values
    out, res = {}, []
    for wl, bid in BANDS.items():
        mask = l1c.get_detector_mask(bandId=bid, resolution=ss.RESOLUTION)
        if mask.shape != X.shape:      # mask of the whole tile: cut to the product grid
            t = l1c.transform_angle
            ix = np.round((prod.x.values - t.c) / t.a - 0.5).astype(int)
            iy = np.round((prod.y.values - t.f) / t.e - 0.5).astype(int)
            mask = mask[np.ix_(iy, ix)]
        ue, un = np.full(mask.shape, np.nan), np.full(mask.shape, np.nan)
        for det in rv.detectorId.values:
            g = rv.sel(bandId=bid, detectorId=det)
            ok = np.isfinite(g.vza.values) & np.isfinite(g.vazi.values)
            if ok.sum() < 3:
                continue
            gx, gy = np.meshgrid(g.x.values, g.y.values)
            gx, gy = gx[ok], gy[ok]
            e, n = vec(g.vza.values[ok], g.vazi.values[ok])
            ce, re_ = plane_fit(gx, gy, e)
            cn, rn = plane_fit(gx, gy, n)
            # GRSdriver: planes of the zenith and of the azimuth, residual in the vector space
            cz, _ = plane_fit(gx, gy, g.vza.values[ok])
            ca, _ = plane_fit(gx, gy, g.vazi.values[ok])
            e2, n2 = vec(plane_eval(cz, gx, gy), plane_eval(ca, gx, gy))
            res.append(dict(wl=wl, detector=int(det), nodes=int(ok.sum()),
                            vaa_range=float(np.ptp(g.vazi.values[ok])),
                            rms_vector_plane_deg=np.degrees(np.sqrt(np.mean(re_ ** 2 + rn ** 2))),
                            rms_angle_planes_deg=np.degrees(np.sqrt(np.mean((e2 - e) ** 2 + (n2 - n) ** 2))),
                            max_angle_planes_deg=np.degrees(np.max(np.hypot(e2 - e, n2 - n)))))
            m = mask == det
            if m.any():
                ue[m] = plane_eval(ce, X[m], Y[m])
                un[m] = plane_eval(cn, X[m], Y[m])
        vza = np.degrees(np.arcsin(np.clip(np.hypot(ue, un), 0, 1)))
        vaa = np.degrees(np.arctan2(ue, un)) % 360
        out[wl] = dict(vza=vza, raa=(vaa - saa) % 360, ue=ue, un=un)
    print(f'angle grid steps {steps}; GRSdriver places the nodes at linspace over the tile '
          f'(step {109800 / (rv.sizes["x"] - 1):.1f} m)')
    return out, pd.DataFrame(res), saa


# ---------------------------------------------------------------- model of the gap
def slopes(sza, vza, raa, saa):
    s, vz = np.radians(sza), np.radians(vza)
    sa, va = np.radians(saa), np.radians(saa + raa)
    S = np.stack([np.sin(s) * np.sin(sa), np.sin(s) * np.cos(sa), np.cos(s)])
    V = np.stack([np.sin(vz) * np.sin(va), np.sin(vz) * np.cos(va), np.cos(vz)])
    n = S + V
    return -n[0] / n[2], -n[1] / n[2], n[2] / np.linalg.norm(n, axis=0)


def glint_aniso(sza, vza, raa, saa, U, wto):
    """Cox-Munk (1954) anisotropic Gaussian, clean surface, / cos^4 of the facet (Fresnel cancels in the gap)"""
    zx, zy, cn = slopes(sza, vza, raa, saa)
    a = np.radians(wto)
    zu, zc = zx * np.sin(a) + zy * np.cos(a), zx * np.cos(a) - zy * np.sin(a)
    su2, sc2 = 3.16e-3 * U, 0.003 + 1.92e-3 * U
    return np.exp(-0.5 * (zu ** 2 / su2 + zc ** 2 / sc2)) / (2 * np.pi * np.sqrt(su2 * sc2)) / cn ** 4


def glint_iso(sza, vza, raa, saa, U):
    zx, zy, cn = slopes(sza, vza, raa, saa)
    s2 = (U + 0.586) / 195.3
    return np.exp(-(zx ** 2 + zy ** 2) / s2) / (np.pi * s2) / cn ** 4


# ---------------------------------------------------------------- jumps of a dark scene
def dark_jumps(safe, geo_dark):
    l1c = GRSdriver.Sentinel2Driver(safe, subset=ss.SUBSET, resolution=ss.RESOLUTION, resolution_angle=ss.RESOLUTION,
                                    band_idx=list(BANDS.values()))
    l1c.load_product()
    prod = l1c.prod
    rows = []
    for wl in BANDS:
        toa = prod.bands.sel(wl=wl, method='nearest').values.astype(float)
        # sea: dark in B8A, no cloud (robust threshold on B11)
        b8 = prod.bands.sel(wl=865, method='nearest').values
        sea = (b8 < np.nanpercentile(b8, 60)) & np.isfinite(toa)
        img = np.where(sea, toa, np.nan)
        dj = ss.direction_jumps(prod, wl)
        seg = wg.segments(img, dj, {'sza': prod.sza.values, 'vza': prod.vza.sel(wl=wl, method='nearest').values,
                                    'raa': prod.raa.sel(wl=wl, method='nearest').values}, np.zeros_like(toa))
        seg['rel'] = 2 * (seg.gR - seg.gL) / (seg.gR + seg.gL)
        for b, s in seg.groupby('boundary'):
            rows.append(dict(wl=wl, boundary=b, n=len(s), level=s[['gL', 'gR']].mean(axis=1).median(),
                             jump=(s.gR - s.gL).median(), rel_pct=100 * s.rel.median(),
                             rel_err_pct=100 * 1.25 * s.rel.std() / np.sqrt(len(s))))
    sza = float(np.nanmedian(prod.sza.values))
    return pd.DataFrame(rows), sza


def main():
    pd.set_option('display.width', 250, 'display.max_columns', 30)
    off = xr.open_dataset(OUT / 'off.nc')
    l1c = ss.load_l1c(band_idx=list(BANDS.values()))
    prod = l1c.prod
    geo, res, saa = geometry(l1c, prod)
    print('\nfit of the metadata nodes, per band and detector (direction errors in deg)')
    print(res.round(3).to_string(index=False))

    brdfg = off.BRDFg.values.astype(float)
    water = np.isfinite(off.Rrs.sel(wl=865).values) & np.isfinite(brdfg)
    wind = off.wind.values
    wto = CAMS_TO[ss.SCENE]
    rows, segs = [], {}
    for wl, bid in BANDS.items():
        toa = prod.bands.sel(wl=wl, method='nearest').values.astype(float)
        a, _ = wg.path_reflectance(toa, brdfg, water)
        glint = np.where(water, toa - a, np.nan)
        dj = ss.direction_jumps(prod, wl)             # boundaries from the driver geometry (same footprints)
        for meth, g in (('driver', {'vza': prod.vza.sel(wl=wl, method='nearest').values,
                                    'raa': prod.raa.sel(wl=wl, method='nearest').values}),
                        ('vector', {'vza': geo[wl]['vza'], 'raa': geo[wl]['raa']})):
            g['sza'] = prod.sza.values
            seg = wg.segments(glint, dj, g, wind)
            seg = seg[seg[['gL', 'gR']].min(axis=1) > 0.005].copy()
            seg['gap'] = 2 * (seg.gR - seg.gL) / (seg.gR + seg.gL)
            seg['saa'] = np.nanmedian(saa)
            uL, uR = np.array(vec(seg.vzaL, seg.raaL + seg.saa)), np.array(vec(seg.vzaR, seg.raaR + seg.saa))
            du = uR - uL
            seg['du_deg'] = np.degrees(np.hypot(*du))
            seg['du_az'] = np.degrees(np.arctan2(du[0], du[1])) % 360
            zL, zR = slopes(seg.szaL, seg.vzaL, seg.raaL, seg.saa), slopes(seg.szaR, seg.vzaR, seg.raaR, seg.saa)
            seg['dz_e'], seg['dz_n'] = zR[0] - zL[0], zR[1] - zL[1]
            for U in (3., 5., 8.):
                gm = lambda f, *k: 2 * (f(seg.szaR, seg.vzaR, seg.raaR, seg.saa, *k) - f(seg.szaL, seg.vzaL, seg.raaL, seg.saa, *k)) \
                    / (f(seg.szaR, seg.vzaR, seg.raaR, seg.saa, *k) + f(seg.szaL, seg.vzaL, seg.raaL, seg.saa, *k))
                seg[f'aniso{U:.0f}'] = gm(glint_aniso, U, wto)
                seg[f'iso{U:.0f}'] = gm(glint_iso, U)
            segs[(wl, meth)] = seg
            for b, s in seg.groupby('boundary'):
                rows.append(dict(wl=wl, geometry=meth, boundary=b, n=len(s), gap_obs=100 * s.gap.median(),
                                 du_deg=s.du_deg.median(), du_az=s.du_az.median(),
                                 dz_e=s.dz_e.median(), dz_n=s.dz_n.median(),
                                 **{c: 100 * s[c].median() for c in ('iso3', 'iso8', 'aniso3', 'aniso5', 'aniso8')}))
    tab = pd.DataFrame(rows)
    print('\nacross-boundary change of the view direction and of the facet slope, observed and model gaps (%)')
    print(tab.round(3).to_string(index=False))

    print('\nratio to B11 (vector geometry): observed gap vs model gap (any wind: the ratio of the slope changes)')
    t = tab[tab.geometry == 'vector'].set_index(['boundary', 'wl'])
    rat = []
    for b in t.index.levels[0]:
        r11 = t.loc[(b, 1610)]
        for wl in (865, 2190):
            r = t.loc[(b, wl)]
            d = dict(boundary=b, wl=wl, obs_ratio=r.gap_obs / r11.gap_obs,
                     **{f'model_{c}': r[c] / r11[c] for c in ('iso3', 'iso8', 'aniso3', 'aniso5', 'aniso8')},
                     dslope_ratio=np.hypot(r.dz_e, r.dz_n) / np.hypot(r11.dz_e, r11.dz_n))
            # difference of the relative calibration offsets (wl minus B11) for each model wind
            for c in ('aniso3', 'aniso5', 'aniso8'):
                d[f'dcal_{c}_pct'] = (r.gap_obs - r11.gap_obs) - (r[c] - r11[c])
            rat.append(d)
    print(pd.DataFrame(rat).round(3).to_string(index=False))
    pd.concat([s.assign(wl=k[0], geometry=k[1]) for k, s in segs.items()]).to_csv(OUT / 'detector_geometry_segments.csv', index=False)
    tab.to_csv(OUT / 'detector_geometry_gaps.csv', index=False)

    del l1c, prod
    safe = glob.glob(DARK[ss.SCENE])
    if safe:
        dj, sza = dark_jumps(safe[0], None)
        print(f'\nglint-free scene {Path(safe[0]).name[:44]} (sun zenith {sza:.1f}): relative TOA jump at the '
              f'boundaries, right minus left (%; error ~ 1.25 std / sqrt(n))')
        print(dj.round(5).to_string(index=False))
        dj.to_csv(OUT / 'detector_jumps_dark_scene.csv', index=False)


if __name__ == '__main__':
    main()
