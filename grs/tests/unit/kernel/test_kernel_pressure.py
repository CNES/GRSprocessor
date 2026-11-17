"""Pressure scaling of the path reflectance (Kernel.rayleigh_pressure_delta, Kernel.scale_pressure)."""
import numpy as np
import pytest
import xarray as xr

from grs.grs_kernel import Kernel, _rayleigh_sensitivity, LUT_PRESSURE
from grs.utils import AuxData, Rasterization


def test_lut_pressure_is_that_of_the_osoaa_runs():
    """The OSOAA runs of the LUTs use the Rayleigh optical thickness of 1015.2 hPa."""
    assert LUT_PRESSURE == 101520.


def test_rayleigh_sensitivity_power_law():
    """For R_ray proportional to tau_r^k, D = dln R / dln tau = k at all the nodes."""
    wl = np.array([400., 500., 600., 800., 1000., 1600.])
    tau = AuxData().rot.interp(wl=wl).values
    R = xr.DataArray((tau ** 0.9)[:, None], dims=('wl', 'sza'), coords={'wl': wl, 'sza': [30.]})
    D = _rayleigh_sensitivity(R)
    np.testing.assert_allclose(D.values, 0.9, rtol=1e-6)


@pytest.fixture
def kernel():
    """Kernel with a Rayleigh table of 2 bands on a single geometry node."""
    k = Kernel.__new__(Kernel)
    k.szas, k.vzas, k.azis = np.array([30.]), np.array([10.]), np.array([90.])
    coords = {'wl': [443., 865.], 'sza': k.szas, 'vza': k.vzas, 'azi': k.azis}
    k.Rray = xr.DataArray(np.array([0.1, 0.01]).reshape(2, 1, 1, 1), dims=('wl', 'sza', 'vza', 'azi'), coords=coords)
    k.Dray = xr.DataArray(np.array([0.9, 1.0]).reshape(2, 1, 1, 1), dims=('wl', 'sza', 'vza', 'azi'), coords=coords)
    k.lut_pressure = LUT_PRESSURE
    k.pressure_scaling = 'rayleigh'
    return k


def _delta(k, pressure):
    R_ = Rasterization(monoview=True)
    geom = np.full((1, 2), 30.), np.full((1, 2), 10.), np.full((1, 2), 90.)
    return k.rayleigh_pressure_delta(R_, *geom, np.asarray(pressure, float).reshape(1, 2), 2, 1, 2)


def test_rayleigh_pressure_delta(kernel):
    """Nil at the pressure of the LUT; R_ray [(P/P0)^D - 1] at another pressure."""
    d = _delta(kernel, [LUT_PRESSURE, 95000.])
    assert d.shape == (2, 1, 2) and d.dtype == np.float32
    np.testing.assert_allclose(d[:, 0, 0], 0., atol=1e-12)
    x = 95000. / LUT_PRESSURE
    np.testing.assert_allclose(d[:, 0, 1], [0.1 * (x ** 0.9 - 1), 0.01 * (x - 1)], rtol=1e-5)


def test_linear_scaling_and_fallback(kernel):
    """'linear' and kernels without the Rayleigh tables keep the scaling of the whole path reflectance by P/P_ref."""
    Rdiff = np.ones((2, 1, 2), dtype=np.float32)
    kernel.pressure_scaling = 'linear'
    assert _delta(kernel, [LUT_PRESSURE, 95000.]) is None
    np.testing.assert_allclose(kernel.scale_pressure(Rdiff, None, 0.9), 0.9)
    kernel.pressure_scaling = 'rayleigh'
    kernel.Dray = None
    assert _delta(kernel, [LUT_PRESSURE, 95000.]) is None
    d = np.full((2, 1, 2), 0.01, dtype=np.float32)
    np.testing.assert_allclose(kernel.scale_pressure(Rdiff, d, 0.9), 1.01)
