"""Transmittance of the upward water-leaving radiance (settings: upward_transmittance)."""
import numpy as np
import xarray as xr

from grs.grs_kernel import (Kernel, upward_transmittance_lut, _upward_transmittance_values, AEROSOL_MODELS,
                            TLU_EXPONENT, UPWARD_TRANSMITTANCE)
from grs.utils import AuxData


def test_default_keeps_the_products():
    # 'exponent' (Ttot_Ed(vza) ** 1.05) stays the default until the OSOAA table is adopted for production
    assert UPWARD_TRANSMITTANCE == 'exponent'


def test_lut_shipped_with_the_package():
    t = upward_transmittance_lut()
    assert set(t.dims) == {'model', 'aot_ref', 'wl', 'vza'}
    assert list(t.model.values) == list(AEROSOL_MODELS)
    assert np.all(np.isfinite(t.values)) and np.all((t.values > 0) & (t.values <= 1))
    # more aerosol, more extinction (nadir, 500 nm, all models)
    nadir = t.sel(vza=0., wl=500.)
    assert np.all(nadir.diff('aot_ref') <= 1e-6)


def test_rayleigh_limit_close_to_gordon():
    """Without aerosol, the diffuse transmittance of the radiance is close to exp(-tau_r / 2 mu_v)."""
    t = upward_transmittance_lut().sel(model='COAV_rh70', aot_ref=0.001, wl=[400., 500., 800.])
    tau_r = AuxData().rot.interp(wl=[400., 500., 800.]).values
    for vza in (0., 30.):
        gordon = np.exp(-tau_r / (2 * np.cos(np.radians(vza))))
        np.testing.assert_allclose(t.interp(vza=vza).values, gordon, rtol=1e-2)   # +0.4 % (nadir), +0.8 % (30 deg)


def test_former_exponent_over_estimates_in_the_blue():
    """Ttot_Ed(vza) ** 1.05 is above the OSOAA radiance transmittance at 400 nm in a clear atmosphere."""
    t = upward_transmittance_lut().sel(model='COAV_rh70', aot_ref=0.1, wl=400.).interp(vza=10.)
    ed = xr.DataArray([float(t) ** (1 / 1.09)])           # Ttot_Ed such that the exact exponent is ~1.09
    assert float(ed[0]) ** TLU_EXPONENT > float(t)


def test_values_fall_back_to_the_exponent_without_table():
    k = Kernel.__new__(Kernel)
    ed = xr.DataArray(np.full((2, 3), 0.9), dims=('wl', 'sza'))
    np.testing.assert_allclose(_upward_transmittance_values(k, ed), 0.9 ** TLU_EXPONENT)
    k.trans_up_lut = xr.DataArray(np.full((2, 3), 0.8), dims=('wl', 'sza'))
    np.testing.assert_allclose(_upward_transmittance_values(k, ed), 0.8)
