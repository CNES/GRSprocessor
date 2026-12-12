r'''
Coupling of the water-vapour absorption with the scattering: band transmittance of the scattered light.

GRSprocessor applies the 6S approach to the water vapour (see :py:meth:`grs.grs_kernel.Kernel.set_gas_transmittance`):
the path reflectance is multiplied by the transmittance of a fixed fraction (0.5) of the column, the transmitted terms by
that of the whole column, whatever the geometry, the aerosols and the band. Following ``radcalnet_oc`` (photon
path-length model fitted on SOS-ABS coupled simulations), the transmittance of a term of geometric two-way air mass
:math:`m` is computed, inside the absorption windows of 684-990 nm, channel by channel with a Gamma distribution of the
absorber paths:

.. math::

   T = \left(1 + s^2\, \eta\, m\, \tau\right)^{-1/s^2}

where :math:`\tau` is the vertical water-vapour optical thickness of the channel, :math:`\eta` the ratio of the mean
absorber path to the geometric one and :math:`s^2` the relative variance of the paths, both linear in :math:`m - 2`,
:math:`\tau_{550} - 0.1` and :math:`\ln(U / 2\,\mathrm{g\,cm^{-2}})`, per window (O2-B, H2O 720, O2-A, H2O 820, 900 and
940 nm) and per term: ``'atm'`` (path reflectance) and ``'w'`` (water-leaving signal). Outside the windows the 6S
factor is kept (``coef_outside``: 0.5 for the path reflectance, 1 for the transmitted terms): the :math:`\eta` fitted
for the path reflectance in the windows (about 0.5-0.6) supports it.

Only the water vapour is coupled: the O2, O4, CO2, O3 and NO2 are corrected beforehand on the TOA reflectance with the
direct-beam transmittance (:py:meth:`grs.grs_process.Process.execute`), and the CH4 keeps its 6S factors.

The photon path-length model and its coefficient table come from the package ``gasabs``
(https://github.com/Tristanovsk/gasabs, shared with radcalnet_oc and hGRS): ``gasabs.path_length_transmittance``,
``gasabs.GasCoupling`` (table ``gas_coupling_ppld.csv``); this module keeps the GRS-specific part (6S factor outside
the windows, band averages). The effect on the Sentinel-2 bands is assessed in the technical note
GRS-TN-MAG-03 (section *Gaseous transmittance of the scattered light*).

Water-vapour absorption (``settings: h2o_absorption``): ``'band_mean'`` uses one optical thickness per REPTRAN fine
band (gaseous LUT ``h2o``, GRSprocessor <= 3.1.x); ``exp(-m tau)`` of that mean absorbs too much where the lines
saturate (Sentinel-2 B8 +14 to +19 % of the absorbed fraction, B5 +4 to +13 %, B9 +1 to +13 %, against libRadtran).
``'reptran'`` averages the transmittance over the REPTRAN representative wavelengths of each band with their weights
(``gasabs.H2OReptran``, gasabs >= 0.3, self broadening included), for the direct beam, the photon path-length model
in the windows (applied per representative wavelength, a single exponential as in the fit of the coefficients) and the
6S factor outside them (air mass ``coef_outside * m``).
'''

import hashlib

import numpy as np

import gasabs
from gasabs import S2_MIN, path_length_transmittance

PPLD_FILE = gasabs.GAS_COUPLING_PPLD_FILE
H2O_REF = gasabs.GasCoupling.H2O_REF  # g cm-2, reference water vapour column of the coefficients
TERMS = ('atm', 'w')
# options of Kernel.set_gas_transmittance: path-length model in the windows, or the 6S factors everywhere
GAS_COUPLINGS = ('path_length', '6s')
# options of the water-vapour absorption: mean optical thickness per REPTRAN band, or REPTRAN representative wavelengths
H2O_ABSORPTIONS = ('band_mean', 'reptran')
_H2O_REPTRAN = {}


def h2o_reptran(wl):
    '''
    ``gasabs.H2OReptran`` on the wavelengths `wl` of the gaseous LUT (cached per grid).

    :raises ImportError: gasabs < 0.3 (no ``H2OReptran``)
    '''
    if not hasattr(gasabs, 'H2OReptran'):
        raise ImportError(f"h2o_absorption='reptran' needs gasabs >= 0.3 (installed: {gasabs.__version__})")
    wl = np.ascontiguousarray(wl, dtype=float)
    key = hashlib.sha1(wl.tobytes()).hexdigest()
    if key not in _H2O_REPTRAN:
        _H2O_REPTRAN[key] = gasabs.H2OReptran(wl)
    return _H2O_REPTRAN[key]


def band_direct_water_vapor_transmittance(h2o, air_mass, tcwv_values, supports):
    '''
    Band-averaged direct water-vapour transmittance from the REPTRAN representative wavelengths.

    :param h2o: ``gasabs.H2OReptran`` on the wavelengths of the supports
    :param air_mass: air mass (times the 6S factor for the scattered light)
    :param tcwv_values: 1-D array of water vapour columns (kg m-2)
    :param supports: per-band (indices, weights) of the spectral responses (``grs.utils._srf_supports``)
    :return: array (Nbands, Nvalues)
    '''
    t = h2o.transmittance(np.asarray(tcwv_values, dtype=float), air_mass)      # (Nvalues, Nwl)
    return np.array([t[:, idx] @ w for idx, w in supports])


class PathLengthCoupling(gasabs.GasCoupling):
    r'''
    Coefficients of the photon path-length model per window and term (``gasabs.GasCoupling``, form ``'ppld'``), with
    the half-open windows of GRS.

    :param file: coefficient table (default: ``gas_coupling_ppld.csv`` of gasabs)
    '''

    def __init__(self, file=PPLD_FILE):
        super().__init__(file)

    def eta_s2(self, term, window, air_mass, aot550, h2o=None):
        r'''
        :math:`\eta` and :math:`s^2` of a term in a window (inputs clipped to the ranges of the fit,
        ``gasabs.GasCoupling.path_length``).

        :param term: ``'atm'`` or ``'w'``
        :param air_mass: geometric two-way air mass :math:`m`
        :param aot550: aerosol optical thickness at 550 nm
        :param h2o: water vapour column (g cm-2); None: 2 g cm-2
        '''
        return self.path_length(term, window, air_mass, aot550, h2o)

    def masks(self, wl):
        '''``[(window, mask)]`` of the windows on the wavelengths ``wl`` (nm), half-open intervals'''
        wl = np.asarray(wl)
        return [(name, (wl >= lo) & (wl < hi)) for name, (lo, hi) in self.windows.items()]


def water_vapor_transmittance(k, wl, air_mass, tcwv, term, aot550, coef_outside=1., ppld=None, h2o=None):
    r'''
    Water-vapour transmittance of a term on the fine grid of the gaseous LUT: path-length model inside the windows,
    :math:`\exp(-\kappa\, m\, \tau)` outside, with :math:`\kappa` = `coef_outside`.

    :param k: water-vapour optical thickness per kg m-2 of column (gaseous LUT ``h2o``, on `wl`)
    :param wl: wavelengths of `k` (nm)
    :param air_mass: geometric two-way air mass :math:`m`
    :param tcwv: water vapour column (kg m-2, as CAMS)
    :param term: ``'atm'`` (path reflectance) or ``'w'`` (water-leaving signal)
    :param aot550: aerosol optical thickness at 550 nm, for the coefficients
    :param coef_outside: 6S factor of the column outside the windows (0.5 for ``'atm'`` in GRSprocessor, 1 for ``'w'``)
    :param ppld: :py:class:`PathLengthCoupling` (default: the table of the package)
    :param h2o: ``gasabs.H2OReptran`` on `wl` (``h2o_absorption='reptran'``): transmittances averaged over the REPTRAN
        representative wavelengths instead of computed from `k`; None: from `k`
    :return: transmittance on `wl`
    '''
    if term not in TERMS:
        raise ValueError(f'term must be one of {TERMS}, not {term!r}')
    ppld = ppld or PathLengthCoupling()
    if h2o is not None:
        t = h2o.transmittance(tcwv, coef_outside * air_mass)
        for name, ok in ppld.masks(wl):
            if ok.any() and ppld.has(term, name):
                eta, s2 = ppld.eta_s2(term, name, air_mass, aot550, tcwv / 10.)
                t[ok] = h2o.transmittance_path_length(tcwv, air_mass, eta, s2)[0, ok]
        return t
    tau = np.asarray(k, dtype=float) * tcwv
    t = np.exp(-coef_outside * air_mass * tau)
    for name, ok in ppld.masks(wl):
        if ok.any() and ppld.has(term, name):
            eta, s2 = ppld.eta_s2(term, name, air_mass, aot550, tcwv / 10.)
            t[ok] = path_length_transmittance(eta * air_mass * tau[ok], s2)
    return t


def band_water_vapor_transmittance(k, wl, air_mass, tcwv_values, supports, term, aot550, coef_outside=1., ppld=None,
                                   h2o=None):
    '''
    Band-averaged `water_vapor_transmittance` for several water vapour columns.

    :param tcwv_values: 1-D array of water vapour columns (kg m-2)
    :param supports: per-band (indices, weights) of the spectral responses on `wl` (``grs.utils._srf_supports``)
    :param h2o: ``gasabs.H2OReptran`` on `wl`, or None (see `water_vapor_transmittance`)
    :return: array (Nbands, Nvalues)
    '''
    ppld = ppld or PathLengthCoupling()
    tcwv_values = np.asarray(tcwv_values, dtype=float)
    out = np.empty((len(supports), tcwv_values.size))
    for j, tcwv in enumerate(tcwv_values):
        t = water_vapor_transmittance(k, wl, air_mass, tcwv, term, aot550, coef_outside, ppld, h2o)
        for b, (idx, w) in enumerate(supports):
            out[b, j] = w @ t[idx]
    return out
