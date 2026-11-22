"""
Builds ``upward_radiance_transmittance_v3.nc``: total (direct + diffuse) transmittance of the water-leaving radiance
from the surface to the top of the atmosphere, for the six OPAC models of GRSprocessor, used by the kernel instead of
the former ad hoc :math:`T_{\\downarrow}(\\theta_v)^{1.05}` (``settings: upward_transmittance: 'lut'``).

    python make_upward_radiance_transmittance.py <transmittance_upward_radiance.nc> <transmittance_lut_opac_wind_v3.nc>

Sources:

- ``transmittance_upward_radiance.nc`` (``Ttot_Lu``, model x wl x aot_ref x sza x vza x azi, 2023-05-25, OSOAA): made
  with the LUT of a water body of bottom albedo 1 (``opac_osoaa_water_bottom_albedo_1_lut.nc``, same date, radiance at
  z = 0 and at TOA), most likely as the ratio of the changes of the TOA and surface radiances; the generating script
  is not kept. Checks: the dependence on the solar zenith angle and on the azimuth is small (max - min over them:
  0.08 % at nadir, 0.3 % at vza 30, < 1 % up to vza 60; 5 % only at vza 85 with aot_ref 1.5 at 350 nm); in the
  Rayleigh limit (aot_ref 0.001) close to exp(-tau_r / 2 mu_v) (Gordon's diffuse transmittance): +0.4 % at nadir,
  +0.8 % at vza 30 at 400 nm, < 0.3 % at 500-800 nm (Ttot_Ed(vza)^1.05: +1.4 % at nadir, +1.9 % at vza 30). Models COAV, DESE, MACL, MAPO, COPO, URBA, ARCT, ANTA: no WASO, no wind.
  The exponent gamma that maps Ttot_Ed(vza) on Ttot_Lu depends on the model (median 1.04 URBA to 1.14 MACL for
  aot_ref >= 0.1, wl <= 1000 nm, vza <= 60): the WASO values (by analogy) are the least certain.
- ``transmittance_lut_opac_wind_v3.nc`` (``Ttot_Ed``, the irradiance transmittance of GRSprocessor), for WASO.

Method: ``Ttot_Lu`` averaged over sza and azimuth, interpolated (log-log in aot_ref, linear in vza) on the nodes of
``Ttot_Ed`` (aot_ref, and vza on the sza nodes); aot_ref 0 from 0.001. WASO, not in the source:
``Ttot_Ed(WASO)(vza) ** gamma`` with ``gamma = ln Ttot_Lu / ln Ttot_Ed(vza)`` of the model whose ``Ttot_Ed`` is the
closest to that of WASO (printed, with the spread of gamma between the models). ``Ttot_Ed`` is taken at the wind
``WIND`` (the upward transmittance hardly depends on the wind).
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import xarray as xr

MODELS = ['ARCT_rh70', 'COAV_rh70', 'DESE_rh70', 'MACL_rh70', 'URBA_rh70', 'WASO_rh0']   # settings: aerosol_models
WIND = 2.   # m s-1, for Ttot_Ed (the source Ttot_Lu has no wind)
OUT = Path(__file__).resolve().parent / 'upward_radiance_transmittance_v3.nc'


def main(lu_file, ed_file):
    lu = xr.open_dataset(lu_file).Ttot_Lu.load()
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

    # WASO from the model with the closest irradiance transmittance
    lned = np.log(ed.sel(aot_ref=slice(0.1, None), wl=slice(None, 1000), sza=slice(None, 60)))
    dist = {m: float(np.sqrt(((lned.sel(model=m) - lned.sel(model='WASO_rh0')) ** 2).mean())) for m in common}
    analog = min(dist, key=dist.get)
    print('rms distance of ln Ttot_Ed to WASO:', {m: round(v, 4) for m, v in dist.items()}, '-> analog', analog)
    waso = ed_v.sel(model='WASO_rh0').transpose('aot_ref', 'wl', 'vza') ** gamma.sel(model=analog).fillna(1.)
    waso = waso.where(ed_v.sel(model='WASO_rh0').transpose('aot_ref', 'wl', 'vza') < 1, 1.)
    # the transfer of gamma can make the WASO values grow with the AOT at grazing angles (vza > 85 deg, ln T large):
    # non-increasing in aot_ref (running minimum)
    waso = waso.copy(data=np.minimum.accumulate(waso.values, axis=0))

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
                'WASO_rh0': f'Ttot_Ed(WASO)(vza) ** gamma({analog}), gamma = ln Ttot_Lu / ln Ttot_Ed(vza)',
                'script': 'grs/data/lut/transmittance/make_upward_radiance_transmittance.py',
                'date': str(date.today())}
    ds.to_netcdf(OUT, encoding={'Ttot_Lu': {'zlib': True, 'complevel': 5}})
    print('written', OUT, f'{OUT.stat().st_size / 1e3:.0f} kB', dict(ds.sizes))


if __name__ == '__main__':
    main(*sys.argv[1:3])
