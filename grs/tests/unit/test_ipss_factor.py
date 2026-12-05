'''IPSS factor of the curvature of the Earth added to the TOA LUT (grs_process._add_ipss_factor).'''
import logging

import numpy as np
import pytest
import xarray as xr

from grs.grs_process import _add_ipss_factor

COORDS = dict(model=['COAV_rh70', 'WASO_rh0'], aot_ref=[0.0, 0.1], wl=[0.4, 0.865], sza=[0.0, 80.0],
              vza=[0.0, 30.0], azi=[0.0, 180.0])


def _lut():
    shape = [2] + [len(v) for v in COORDS.values()]
    lut = xr.Dataset(dict(I=(('wind', *COORDS), np.ones(shape))), coords=dict(wind=[2.0, 4.0], **COORDS))
    lut['wl'] = lut['wl'] * 1000
    return lut


def _table(path, **change):
    coords = dict(COORDS, **change)
    fac = np.full([len(v) for v in coords.values()], 1.02, np.float32)
    xr.Dataset(dict(ipss_factor=(tuple(coords), fac)), coords=coords).to_netcdf(path)


def test_factor_added_on_the_lut_grid(tmp_path):
    _table(tmp_path / 'ipss.nc')
    lut = _add_ipss_factor(_lut(), tmp_path / 'ipss.nc')
    assert 'ipss_factor' in lut and 'wind' not in lut.ipss_factor.dims
    radiance = lut.I.sel(wind=2.0) * lut.ipss_factor
    np.testing.assert_allclose(radiance, 1.02, rtol=1e-6)


def test_missing_table_leaves_the_lut_plane_parallel(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        lut = _add_ipss_factor(_lut(), tmp_path / 'missing.nc')
    assert 'ipss_factor' not in lut
    assert 'plane-parallel' in caplog.text


def test_grid_mismatch_is_an_error(tmp_path):
    _table(tmp_path / 'ipss.nc', sza=[0.0, 70.0])
    with pytest.raises(ValueError, match='sza'):
        _add_ipss_factor(_lut(), tmp_path / 'ipss.nc')
