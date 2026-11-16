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

Ported from ``radcalnet_oc`` (https://github.com/Tristanovsk/radcalnet_oc, Apache-2.0) through
``hgrs.gas_coupling`` (``path_length_transmittance``, ``PathLengthCoupling``, ``GasTransmittance.water_vapor``); data
``grs/data/lut/gases/gas_coupling_ppld.csv``. The effect on the Sentinel-2 bands is assessed in the technical note
GRS-TN-MAG-03 (section *Gaseous transmittance of the scattered light*).
'''

from importlib.resources import files

import numpy as np
import pandas as pd

PPLD_FILE = files('grs.data.lut.gases') / 'gas_coupling_ppld.csv'
S2_MIN = 1e-4  # minimum relative variance of the photon path-length distribution
H2O_REF = 2.  # g cm-2, reference water vapour column of the coefficients
TERMS = ('atm', 'w')
# options of Kernel.set_gas_transmittance: path-length model in the windows, or the 6S factors everywhere
GAS_COUPLINGS = ('path_length', '6s')


def path_length_transmittance(x, s2):
    r'''
    Transmittance for a Gamma distribution of the absorber optical paths of mean :math:`x` and relative
    variance :math:`s^2`: :math:`(1 + s^2 x)^{-1/s^2}` (:math:`e^{-x}` when :math:`s^2 \to 0`).

    :param x: mean absorber optical path (:math:`\eta\, m\, \tau`)
    :param s2: relative variance of the distribution (clipped to ``S2_MIN``)
    '''
    s2 = np.maximum(s2, S2_MIN)
    return np.exp(-np.log1p(s2 * x) / s2)


class PathLengthCoupling:
    r'''
    Coefficients of the photon path-length model per window and term (``gas_coupling_ppld.csv``).

    :ivar table: :py:class:`pandas.DataFrame` (``window``, ``wl_min``, ``wl_max``, ``term``, ``c0``-``c3``,
        ``s0``-``s3``, validity ranges ``m_min``, ``m_max``, ``aot_min``, ``aot_max``, ``h2o_min``, ``h2o_max``)
    '''

    def __init__(self, file=PPLD_FILE):
        with open(file) as f:
            self.table = pd.read_csv(f, comment='#')
        self._rows = {(r.window, r.term): r for r in self.table.itertuples()}

    @property
    def windows(self):
        '''``{window: (wl_min, wl_max)}`` (nm)'''
        t = self.table.drop_duplicates('window')
        return {r.window: (float(r.wl_min), float(r.wl_max)) for r in t.itertuples()}

    def has(self, term, window):
        '''True if the table has coefficients for ``term`` in ``window``'''
        return (window, term) in self._rows

    def eta_s2(self, term, window, air_mass, aot550, h2o=None):
        r'''
        :math:`\eta` and :math:`s^2` of a term in a window (inputs clipped to the ranges of the fit).

        :param term: ``'atm'`` or ``'w'``
        :param air_mass: geometric two-way air mass :math:`m`
        :param aot550: aerosol optical thickness at 550 nm
        :param h2o: water vapour column (g cm-2); None: 2 g cm-2
        '''
        r = self._rows[(window, term)]
        mc = np.clip(air_mass, r.m_min, r.m_max) - 2
        ac = np.clip(aot550, r.aot_min, r.aot_max) - 0.1
        lu = 0. if h2o is None else np.log(np.clip(h2o, r.h2o_min, r.h2o_max) / H2O_REF)
        eta = r.c0 + r.c1 * mc + r.c2 * ac + r.c3 * lu
        s2 = np.maximum(r.s0 + r.s1 * mc + r.s2 * ac + r.s3 * lu, S2_MIN)
        return eta, s2

    def masks(self, wl):
        '''``[(window, mask)]`` of the windows on the wavelengths ``wl`` (nm)'''
        wl = np.asarray(wl)
        return [(name, (wl >= lo) & (wl < hi)) for name, (lo, hi) in self.windows.items()]


def water_vapor_transmittance(k, wl, air_mass, tcwv, term, aot550, coef_outside=1., ppld=None):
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
    :return: transmittance on `wl`
    '''
    if term not in TERMS:
        raise ValueError(f'term must be one of {TERMS}, not {term!r}')
    ppld = ppld or PathLengthCoupling()
    tau = np.asarray(k, dtype=float) * tcwv
    t = np.exp(-coef_outside * air_mass * tau)
    for name, ok in ppld.masks(wl):
        if ok.any() and ppld.has(term, name):
            eta, s2 = ppld.eta_s2(term, name, air_mass, aot550, tcwv / 10.)
            t[ok] = path_length_transmittance(eta * air_mass * tau[ok], s2)
    return t


def band_water_vapor_transmittance(k, wl, air_mass, tcwv_values, supports, term, aot550, coef_outside=1., ppld=None):
    '''
    Band-averaged `water_vapor_transmittance` for several water vapour columns.

    :param tcwv_values: 1-D array of water vapour columns (kg m-2)
    :param supports: per-band (indices, weights) of the spectral responses on `wl` (``grs.utils._srf_supports``)
    :return: array (Nbands, Nvalues)
    '''
    ppld = ppld or PathLengthCoupling()
    tcwv_values = np.asarray(tcwv_values, dtype=float)
    out = np.empty((len(supports), tcwv_values.size))
    for j, tcwv in enumerate(tcwv_values):
        t = water_vapor_transmittance(k, wl, air_mass, tcwv, term, aot550, coef_outside, ppld)
        for b, (idx, w) in enumerate(supports):
            out[b, j] = w @ t[idx]
    return out
