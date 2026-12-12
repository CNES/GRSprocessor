'''Option of the water-vapour absorption (settings h2o_absorption): 'band_mean' (one optical thickness per REPTRAN
band, default) or 'reptran' (REPTRAN representative wavelengths, gasabs.H2OReptran).'''
import numpy as np
import pytest
import xarray as xr

import gasabs
from grs import CamsProduct, utils
from grs import gas_coupling as gc
from grs.product import Product

pytestmark = pytest.mark.skipif(not hasattr(gasabs, 'H2OReptran'), reason='gasabs < 0.3')


@pytest.fixture(scope='module')
def prod_cams(l1c_path, cams_path):
    prod = Product(xr.open_dataset(l1c_path))
    cams = CamsProduct(prod.raster, cams_file=cams_path)
    cams.load()
    return prod, cams


@pytest.fixture(scope='module')
def gases(prod_cams):
    return {a: utils.GaseousTransmittance(*prod_cams, h2o_absorption=a) for a in gc.H2O_ABSORPTIONS}


def test_invalid_option(prod_cams):
    with pytest.raises(ValueError, match='h2o_absorption'):
        utils.GaseousTransmittance(*prod_cams, h2o_absorption='lbl')


def test_default_is_band_mean(prod_cams):
    gas = utils.GaseousTransmittance(*prod_cams)
    assert gas.h2o_absorption == 'band_mean' and gas.h2o is None


def test_missing_gasabs_class(monkeypatch):
    monkeypatch.delattr(gasabs, 'H2OReptran')
    with pytest.raises(ImportError, match='gasabs >= 0.3'):
        gc.h2o_reptran(np.linspace(400., 1000., 11))


def test_direct_less_absorption_in_saturated_bands(gases):
    old = gases['band_mean'].Tgas('h2o').mean(['x', 'y'])
    new = gases['reptran'].Tgas('h2o').mean(['x', 'y'])
    assert dict(new.sizes) == dict(old.sizes)
    # B5 (705), B8 (842), B9 (945): absorbed fraction 4-19 % lower; the transmittance never lower
    for wl in (705, 842, 945):
        a_old, a_new = 1 - float(old.sel(wl=wl, method='nearest')), 1 - float(new.sel(wl=wl, method='nearest'))
        assert 0.75 < a_new / a_old < 0.99, wl
    assert (new.values >= old.values - 1e-4).all()
    # visible: almost no water vapour, both close to 1
    np.testing.assert_allclose(new.sel(wl=slice(440, 570)), old.sel(wl=slice(440, 570)), atol=2e-3)


def test_6s_factor_scales_the_air_mass(gases):
    # Tgas(h2o, c) = band mean of sum w exp(-c m W k(W)): with the REPTRAN points, exactly H2OReptran at c m
    gas = gases['reptran']
    t = gas.Tgas('h2o', 0.5)
    w = float(gas.cams.raster.tcwv.round(1).values.ravel()[0])
    supports, wl_bands = gas._srf_data()
    expected = gc.band_direct_water_vapor_transmittance(gas.h2o, 0.5 * float(gas.air_mass_mean), [w], supports)[:, 0]
    y, x = [int(np.argwhere(gas.cams.raster.tcwv.round(1).values == w)[0][i]) for i in (0, 1)]
    got = t.isel({gas.cams.raster.tcwv.dims[0]: y, gas.cams.raster.tcwv.dims[1]: x}).sel(wl=wl_bands)
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_other_gases_unchanged(gases):
    for g in ('o3', 'no2', 'ch4'):
        xr.testing.assert_allclose(gases['reptran'].Tgas(g), gases['band_mean'].Tgas(g))
    xr.testing.assert_allclose(gases['reptran'].Tgas_background(), gases['band_mean'].Tgas_background())


@pytest.mark.parametrize('term, coef', [('atm', 0.5), ('w', 1.)])
def test_coupled_less_absorption(gases, term, coef):
    old = gases['band_mean'].Twv_coupled(term, 0.1, coef).mean(['x', 'y'])
    new = gases['reptran'].Twv_coupled(term, 0.1, coef).mean(['x', 'y'])
    assert (new.values >= old.values - 1e-4).all()
    assert float(new.sel(wl=945, method='nearest')) > float(old.sel(wl=945, method='nearest')) + 0.01


def test_water_vapor_transmittance_reptran_outside_windows():
    # outside the windows: direct transmittance at the air mass coef_outside * m
    wl = gasabs.open_gas_lut().wl.values
    h2o = gc.h2o_reptran(wl)
    t = gc.water_vapor_transmittance(None, wl, 2.5, 20., 'atm', 0.1, coef_outside=0.5, h2o=h2o)
    out = np.ones(wl.size, bool)
    for _, ok in gc.PathLengthCoupling().masks(wl):
        out &= ~ok
    np.testing.assert_allclose(t[out], h2o.transmittance(20., 1.25)[out])
    assert gc.h2o_reptran(wl) is h2o       # cached per grid
