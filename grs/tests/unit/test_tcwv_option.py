'''Option of the water vapour column (settings tcwv_scaling and tcwv, roadmap 2027 WP4): grs_process._set_tcwv.'''
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from grs import config as grs_config
from grs.grs_process import TCWV_LUT_MAX, _set_tcwv


def _cams(values=((10., 20.), (30., 40.))):
    tcwv = xr.DataArray(np.array(values), dims=('y', 'x'), attrs={'units': 'kg m**-2'})
    return SimpleNamespace(raster=xr.Dataset({'tcwv': tcwv, 'sp': xr.full_like(tcwv, 101325.)}))


def test_default_leaves_cams_unchanged():
    cams = _cams()
    before = cams.raster.tcwv.copy()
    info = _set_tcwv(cams)
    xr.testing.assert_identical(cams.raster.tcwv, before)
    assert info == {'tcwv_source': 'cams', 'tcwv_scaling': 1., 'tcwv_mean': 25.}


def test_scaling():
    cams = _cams()
    info = _set_tcwv(cams, 0.92)
    np.testing.assert_allclose(cams.raster.tcwv.values, 0.92 * np.array([[10., 20.], [30., 40.]]))
    assert cams.raster.tcwv.attrs['units'] == 'kg m**-2'
    assert info['tcwv_scaling'] == 0.92 and info['tcwv_source'] == 'cams'
    assert info['tcwv_mean'] == pytest.approx(23.)


def test_fixed_value_times_scaling():
    cams = _cams()
    info = _set_tcwv(cams, 0.5, 18.)
    np.testing.assert_allclose(cams.raster.tcwv.values, 9.)
    assert info == {'tcwv_source': 'fixed', 'tcwv_scaling': 0.5, 'tcwv_mean': 9.}
    assert cams.raster.sp.values.min() == 101325.  # other CAMS fields untouched


@pytest.mark.parametrize('scaling, value', [(0., None), (-1., None), (1., -2.)])
def test_invalid(scaling, value):
    with pytest.raises(ValueError):
        _set_tcwv(_cams(), scaling, value)


def test_warning_above_table(caplog):
    with caplog.at_level(logging.WARNING):
        _set_tcwv(_cams(), 1., TCWV_LUT_MAX + 5)
    assert 'upper node' in caplog.text


def test_config_defaults():
    settings = grs_config.load_config()['settings']
    assert float(settings['tcwv_scaling']) == 1. and settings['tcwv'] is None
