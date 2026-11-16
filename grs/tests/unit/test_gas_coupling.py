"""Unit tests of grs.gas_coupling (photon path-length model of the water-vapour transmittance)."""

import numpy as np
import pytest

from grs import gas_coupling as gc


@pytest.fixture(scope="module")
def ppld():
    return gc.PathLengthCoupling()


def test_table_windows(ppld):
    w = ppld.windows
    assert w["H2O-820"] == (808., 836.) and w["H2O-940"] == (919.5, 990.)
    for name in w:
        assert ppld.has("atm", name) and ppld.has("w", name)


def test_path_length_transmittance_limits():
    x = np.array([0., 0.1, 1., 3.])
    # s2 -> 0: Beer-Lambert
    np.testing.assert_allclose(gc.path_length_transmittance(x, 0.), np.exp(-x), rtol=1e-3)
    # s2 = 1: 1 / (1 + x)
    np.testing.assert_allclose(gc.path_length_transmittance(x, 1.), 1 / (1 + x))
    # a spread of paths transmits more than a single path of the same mean
    assert np.all(gc.path_length_transmittance(x[1:], 2.) > np.exp(-x[1:]))


def test_eta_s2_clipped(ppld):
    # inputs outside the ranges of the fit give the values at the bounds
    e1, s1 = ppld.eta_s2("atm", "H2O-820", 10., 5., 50.)
    e2, s2 = ppld.eta_s2("atm", "H2O-820", 4.83526, 0.4, 4.)
    assert e1 == pytest.approx(e2) and s1 == pytest.approx(s2)


def test_water_vapor_transmittance_outside_windows(ppld):
    wl = np.array([600., 700., 820., 865., 1000.])
    k = np.full(wl.size, 0.01)
    m, u = 2.5, 20.
    t_atm = gc.water_vapor_transmittance(k, wl, m, u, "atm", 0.1, coef_outside=0.5, ppld=ppld)
    t_w = gc.water_vapor_transmittance(k, wl, m, u, "w", 0.1, coef_outside=1., ppld=ppld)
    out = np.array([True, True, False, True, True])            # 700 nm: between O2-B (684-698) and H2O 720 (712-)
    np.testing.assert_allclose(t_atm[out], np.exp(-0.5 * m * k[out] * u))
    np.testing.assert_allclose(t_w[out], np.exp(-m * k[out] * u))
    # in the 820 nm window: path-length model
    eta, s2 = ppld.eta_s2("atm", "H2O-820", m, 0.1, u / 10)
    assert t_atm[2] == pytest.approx(gc.path_length_transmittance(eta * m * k[2] * u, s2))


def test_band_average_and_terms(ppld):
    wl = np.linspace(800., 850., 51)
    k = np.where((wl > 815) & (wl < 830), 0.02, 0.001)
    supports = [(np.arange(wl.size), np.full(wl.size, 1. / wl.size))]
    tab = gc.band_water_vapor_transmittance(k, wl, 3., [5., 20., 40.], supports, "atm", 0.1, 0.5, ppld)
    assert tab.shape == (1, 3)
    assert np.all(np.diff(tab[0]) < 0)                         # more vapour, less transmittance
    with pytest.raises(ValueError):
        gc.water_vapor_transmittance(k, wl, 3., 20., "Ed", 0.1)
