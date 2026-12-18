"""
Builds ``upward_radiance_transmittance_v3.nc``: total (direct + diffuse) transmittance of the water-leaving radiance
from the surface to the top of the atmosphere, for the six OPAC models of GRSprocessor, used by the kernel instead of
the former ad hoc :math:`T_{\\downarrow}(\\theta_v)^{1.05}` (``settings: upward_transmittance: 'lut'``).

    python make_upward_radiance_transmittance.py <transmittance_upward_radiance.nc> <transmittance_lut_opac_wind_v3.nc> \
        [<folder of the OSOAA runs>]

Sources:

- ``transmittance_upward_radiance.nc`` (``Ttot_Lu``, model x wl x aot_ref x sza x vza x azi, 2023-05-25, OSOAA).
  Provenance (reconstructed on 2026-12-11, bit for bit for its 8 models): ratio of the changes of the upward Stokes I
  at the TOA (z = 300 km) and just above the surface (z = 0+) between two OSOAA runs that differ only by the bottom,

      Ttot_Lu = (I_TOA[bottom 1] - I_TOA[LUT]) / (I_0+[bottom 1] - I_0+[LUT]),

  ``opac_osoaa_water_bottom_albedo_1_lut.nc`` (``SEA.BotAlb`` 1 under ``SEA.Depth`` 0.01 m of pure water) and
  ``opac_osoaa_lut_v3.nc`` (the LUT runs: ``SEA.BotAlb`` 0, 0.1 mm of water): the difference removes the path
  radiance. OSOAA_profile (from OSOAA V1.2), wind 2 m s-1 (not without wind), Rayleigh scale height 8 km, aerosol
  2 km, Rayleigh optical thickness at 1015.2 hPa, 60 Gauss angles, OPAC scattering matrices of mopsmap_tbx
  (``AER.Model`` 4), relative humidity 70 %; the settings of each run are in the attributes of its OSOAA file. The
  runs of the June-July 2023 set (/data/vrtc/lut/atmo_full) reproduce it within 2e-5 at 400-500 nm (a few angles
  up to 0.8 % at 800 nm) and a rerun with OSOAA_profile 0ea4be9 (2026-12) within 7e-4. That set has the bright-bottom
  runs of COAV, DESE, MACL and URBA at 400-900, 1600, 2200 and 2400 nm only (``opac_osoaa_water_bottom_albedo_1_lut.nc``
  is lost); the missing ones of the models of this table (ARCT at its 10 wavelengths; COAV, DESE, MACL and URBA at
  350, 1000 and 2500 nm: 198 runs) were made on 2026-12-14 with the script of the WASO runs (RTxploitation c1536a8,
  OSOAA_profile executable of the WASO runs) and reproduce the source within 0.005 % up to vza 60 (median 0), but
  for ARCT at 500 and 600 nm at sza 30 and 50 only (up to 0.13 and 0.54 %) and at 2500 nm beyond vza 60 (up to 1.9 %
  at vza 89, sza 70-80): at most 0.03 % after the mean over sza and azimuth. Every model of the table thus has its
  pair of runs in /data/vrtc/lut/atmo_full. Checks: the dependence on the solar zenith angle and on the azimuth is
  small (max - min over them: 0.08 % at nadir, 0.3 % at vza 30, < 1 % up to vza 60; 5 % only at vza 85 with aot_ref
  1.5 at 350 nm); in the Rayleigh limit (aot_ref 0.001) close to exp(-tau_r / 2 mu_v) (Gordon's diffuse
  transmittance): +0.4 % at nadir, +0.8 % at vza 30 at 400 nm, < 0.3 % at 500-800 nm (Ttot_Ed(vza)^1.05: +1.4 % at
  nadir, +1.9 % at vza 30). Models COAV, DESE, MACL, MAPO, COPO, URBA, ARCT, ANTA: no WASO. The exponent gamma that
  maps Ttot_Ed(vza) on Ttot_Lu depends on the model (median 1.04 URBA to 1.14 MACL for aot_ref >= 0.1, wl <= 1000 nm,
  vza <= 60).
- WASO (``WASO_rh0``): the same pair of OSOAA runs, ``osoaa_atmo_full_*_aerWASO_rh0_*_ws2_*.nc`` (LUT runs of
  2025-04) and ``osoaa_water_bottom_albedo_1_*_aerWASO_rh0_*_ws2_*.nc`` (2026-12, every setting copied from the LUT
  run but the bottom: RTxploitation ``case_study/aerosol/run_osoaa_bottom_albedo_1.py``), in the folder given as
  third argument, at the sza of the source.
- ``transmittance_lut_opac_wind_v3.nc`` (``Ttot_Ed``, the irradiance transmittance of GRSprocessor): nodes of the
  table, and WASO by analogy when its runs are not given.

Method: ``Ttot_Lu`` averaged over sza and azimuth, interpolated (log-log in aot_ref, linear in vza) on the nodes of
``Ttot_Ed`` (aot_ref, and vza on the sza nodes); aot_ref 0 from 0.001. WASO from its OSOAA runs; without them
(former table, 2026-11), ``Ttot_Ed(WASO)(vza) ** gamma`` with ``gamma = ln Ttot_Lu / ln Ttot_Ed(vza)`` of the model
whose ``Ttot_Ed`` is the closest to that of WASO (DESE; printed, with the spread of gamma between the models).
``Ttot_Ed`` is taken at the wind ``WIND``, that of the OSOAA runs.
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import xarray as xr

MODELS = ['ARCT_rh70', 'COAV_rh70', 'DESE_rh70', 'MACL_rh70', 'URBA_rh70', 'WASO_rh0']   # settings: aerosol_models
WIND = 2.   # m s-1, for Ttot_Ed: wind of the OSOAA runs of Ttot_Lu
OUT = Path(__file__).resolve().parent / 'upward_radiance_transmittance_v3.nc'
RUN = '{kind}_aot{aot}_aer{model}_HR8.0_HA2.0_ws2_wl{wl:0.3f}.nc'
AOT_NAMES = {0.001: '0.001', 0.01: '0.01', 0.1: '0.1', 0.2: '0.2', 0.35: '0.35', 0.5: '0.5', 0.7: '0.7', 1.0: '1.0',
             1.5: '1.5'}


def ttot_lu_runs(runs_dir, model, like):
    '''
    ``Ttot_Lu`` of `model` from its pair of OSOAA runs (LUT run and bottom albedo 1) on the grid of `like` (one model
    of the source table: wl x aot_ref x sza x vza x azi); None if a run is missing.
    '''
    import netCDF4
    out = xr.full_like(like, np.nan)
    for wl in like.wl.values:
        for aot in like.aot_ref.values:
            i_up = {}
            for kind in ('osoaa_atmo_full', 'osoaa_water_bottom_albedo_1'):
                f = Path(runs_dir) / RUN.format(kind=kind, aot=AOT_NAMES[round(float(aot), 3)], model=model,
                                                wl=wl / 1000)
                if not f.exists():
                    print('missing', f.name)
                    return None
                with netCDF4.Dataset(f) as nc:
                    sza = np.asarray(nc.variables['sza'][:])
                i = xr.open_dataset(f, group='stokes/up').I.assign_coords(sza=sza).sel(sza=like.sza.values)
                # level just above the surface: z = 0, or 1-5 m in some runs of OSOAA_profile (low AOT, long
                # wavelengths; the same runs in both families), negligible for the transmittance
                z0 = float(i.z.where(i.z >= 0).min())
                i_up[kind] = (i.sel(z=z0).load(), i.sel(z=3e5).load())
            (b0, b_toa), (a0, a_toa) = i_up['osoaa_water_bottom_albedo_1'], i_up['osoaa_atmo_full']
            t = ((b_toa - a_toa) / (b0 - a0)).transpose('sza', 'vza', 'azi')
            out.loc[dict(wl=wl, aot_ref=aot)] = t.values
    return out


def main(lu_file, ed_file, runs_dir=None):
    lu = xr.open_dataset(lu_file).Ttot_Lu.load()
    waso_runs = ttot_lu_runs(runs_dir, 'WASO_rh0', lu.isel(model=0, drop=True)) if runs_dir else None
    if waso_runs is not None:
        lu = xr.concat([lu, waso_runs.expand_dims(model=['WASO_rh0']).transpose(*lu.dims)], dim='model')
    ed = xr.open_dataset(ed_file).Ttot_Ed.load().sel(wind=WIND, method='nearest')
    ed = ed.assign_coords(wl=np.round(ed.wl.values * 1000, 1))          # um -> nm, as in Process.execute
    ed_v = ed.rename(sza='vza')                                          # reciprocity: Ttot_Ed at the viewing angle

    # source: no dependence on sza and azimuth -> mean; on the nodes of Ttot_Ed
    print('spread of Ttot_Lu over sza and azimuth (max, %):',
          float(((lu.max(['sza', 'azi']) - lu.min(['sza', 'azi'])) / lu.mean(['sza', 'azi'])).max() * 100))
    lu = lu.mean(['sza', 'azi'])
    lu = lu.assign_coords(wl=np.round(lu.wl.values.astype(float), 1))
    assert np.allclose(lu.wl.values, ed.wl.values), (lu.wl.values, ed.wl.values)
    lu = lu.assign_coords(wl=ed.wl.values)
    aot_nodes = ed.aot_ref.values
    log_lu = np.log(lu).assign_coords(aot_ref=np.log(lu.aot_ref.values))
    lu = np.exp(log_lu.interp(aot_ref=np.log(np.clip(aot_nodes, lu.aot_ref.values[0], None)))).assign_coords(
        aot_ref=aot_nodes)
    lu = lu.interp(vza=ed_v.vza.values).transpose('model', 'aot_ref', 'wl', 'vza')

    common = [m for m in MODELS if m in lu.model.values]
    gamma = np.log(lu.sel(model=common)) / np.log(ed_v.sel(model=common).transpose('model', 'aot_ref', 'wl', 'vza'))
    ok = dict(aot_ref=slice(0.1, None), wl=slice(None, 1000), vza=slice(None, 60))
    g = gamma.sel(**ok)
    print('gamma over the models (aot_ref >= 0.1, wl <= 1000 nm, vza <= 60): median by model',
          {m: round(float(g.sel(model=m).median()), 4) for m in common},
          '| max spread between models', round(float((g.max('model') - g.min('model')).max()), 4))

    if 'WASO_rh0' in common:
        waso_note = ('OSOAA runs osoaa_atmo_full and osoaa_water_bottom_albedo_1 of WASO_rh0, wind 2 m s-1 '
                     '(same formula as the source)')
    else:  # WASO from the model with the closest irradiance transmittance
        lned = np.log(ed.sel(aot_ref=slice(0.1, None), wl=slice(None, 1000), sza=slice(None, 60)))
        dist = {m: float(np.sqrt(((lned.sel(model=m) - lned.sel(model='WASO_rh0')) ** 2).mean())) for m in common}
        analog = min(dist, key=dist.get)
        print('rms distance of ln Ttot_Ed to WASO:', {m: round(v, 4) for m, v in dist.items()}, '-> analog', analog)
        waso = ed_v.sel(model='WASO_rh0').transpose('aot_ref', 'wl', 'vza') ** gamma.sel(model=analog).fillna(1.)
        waso = waso.where(ed_v.sel(model='WASO_rh0').transpose('aot_ref', 'wl', 'vza') < 1, 1.)
        # the transfer of gamma can make the WASO values grow with the AOT at grazing angles (vza > 85 deg, ln T large):
        # non-increasing in aot_ref (running minimum)
        waso = waso.copy(data=np.minimum.accumulate(waso.values, axis=0))
        waso_note = f'Ttot_Ed(WASO)(vza) ** gamma({analog}), gamma = ln Ttot_Lu / ln Ttot_Ed(vza)'

    out = xr.concat([lu.sel(model=m) if m in common else waso.assign_coords(model=m) for m in MODELS], dim='model')
    out = out.reset_coords(drop=True).assign_coords(model=MODELS).astype(np.float32).rename('Ttot_Lu')
    out.attrs = {'description': 'total (direct + diffuse) transmittance of the water-leaving radiance, surface to TOA',
                 'units': '1'}
    out.vza.attrs = {'units': 'degrees', 'long_name': 'viewing zenith angle'}
    out.aot_ref.attrs = {'description': 'aerosol optical thickness at 550 nm'}
    out.wl.attrs = {'units': 'nm'}
    ds = out.to_dataset()
    ds.attrs = {'source': f'{Path(lu_file).name} (Ttot_Lu, OSOAA, 2023-05-25; mean over sza and azimuth) and '
                          f'{Path(ed_file).name} (Ttot_Ed, wind {WIND} m s-1)',
                'source_provenance': 'Ttot_Lu = (I_TOA[bottom albedo 1] - I_TOA[LUT run]) / (I_0+[bottom albedo 1] - '
                                     'I_0+[LUT run]), upward Stokes I of OSOAA_profile (OSOAA V1.2) runs, wind 2 m s-1, '
                                     'RH 70 %, scattering matrices of mopsmap_tbx',
                'WASO_rh0': waso_note,
                'script': 'grs/data/lut/transmittance/make_upward_radiance_transmittance.py',
                'date': str(date.today())}
    ds.to_netcdf(OUT, encoding={'Ttot_Lu': {'zlib': True, 'complevel': 5}})
    print('written', OUT, f'{OUT.stat().st_size / 1e3:.0f} kB', dict(ds.sizes))


if __name__ == '__main__':
    main(*sys.argv[1:4])
