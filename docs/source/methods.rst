Methods
=======

This page describes what :py:meth:`Process.execute <grs.grs_process.Process.execute>` computes, step
by step. The algorithm is described in `Harmel et al. (2018)
<https://www.sciencedirect.com/science/article/pii/S0034425717304856>`__; the implementation of the
equations is in :py:class:`~grs.grs_kernel.Kernel` (see also the :doc:`api/grs_kernel` overview).

Notation
--------

.. list-table::
   :widths: 25 75

   * - :math:`\lambda`
     - central wavelength of the band
   * - :math:`\theta_s,\ \theta_v,\ \phi`
     - solar zenith, viewing zenith and relative azimuth angles
   * - :math:`R_{TOA}(\lambda)`
     - top-of-atmosphere reflectance of the Level-1 image
   * - :math:`\tau_{ref}`
     - aerosol optical thickness (AOT) at 550 nm
   * - :math:`\tau_a(\lambda),\ \tau_R(\lambda)`
     - aerosol and Rayleigh optical thicknesses
   * - :math:`P,\ P_0`
     - CAMS surface pressure and reference pressure (:math:`P_0` = 101320 Pa)
   * - :math:`T_g,\ T_g^{diff},\ T_g^{w}`
     - gaseous transmittance of the direct light, of the diffuse light and of the water-leaving signal
   * - :math:`U`
     - wind speed (m s\ :sup:`-1`)
   * - :math:`\varepsilon(\lambda)`
     - mean spectral shape of the sunglint reflectance
   * - :math:`P_{slope}(\lambda)`
     - probability of the wave slopes reflecting the sun towards the sensor

Processing steps
----------------

1. **Level-1 image.** Sentinel-2 ``.SAFE`` and Landsat 8/9 products are read by
   `GRSdriver <https://github.com/Tristanovsk/GRSdriver>`__ at the requested ``resolution``:
   :math:`R_{TOA}(\lambda)` and the angles :math:`\theta_s, \theta_v, \phi` (the viewing angles of
   Sentinel-2 depend on the band). A Level-1 product already converted to NetCDF can be given instead.
2. **Ancillary data.** The CAMS file gives the surface pressure, the gas columns, the spectral AOD and
   the wind speed (:py:class:`~grs.cams.CamsProduct`).
3. **Pixel classification.** :py:class:`~grs.mask.Masking` builds the ``flags`` bit field (clouds and cloud
   shadows with OmniCloudMask, water indices, cirrus, snow and ice, high SWIR, optional SURFWATER mask; see the
   :doc:`bit table <api/mask>`).
4. **Gaseous absorption (O**\ :sub:`3`, **NO**\ :sub:`2`, **background gases).** The TOA reflectance is
   divided by the transmittance computed from the CAMS columns (`Gaseous transmittance`_).
5. **Water pixels.** With the band indices

   .. math::

      NDWI = \frac{R(490) - R(842)}{R(490) + R(842)}, \qquad
      NDWI_{SWIR} = \frac{R(490) - R(1610)}{R(490) + R(1610)}

   the processed pixels are the clear-sky water pixels: :math:`NDWI_{SWIR} > 0`, :math:`R(2190) < 0.2`
   and OmniCloudMask class 0, i.e. no thick cloud, thin cloud or cloud shadow (bits 11-13 not set,
   :py:meth:`Masking.clear_sky <grs.mask.Masking.clear_sky>`), and neither snow nor ice (bits 21-22 not set,
   :py:meth:`Masking.snow_ice <grs.mask.Masking.snow_ice>`: snow and ice pass the SWIR index), unless
   ``allpixels=True``. The other pixels
   are excluded from the aerosol retrieval and from the correction (NaN :math:`R_{rs}`).
6. **Aerosol model.** Unless ``opac_model`` is given, the OPAC model :math:`m` whose spectral AOD is
   closest to the CAMS one is selected (the urban model is excluded):

   .. math::

      \hat m = \underset{m}{\operatorname{argmin}} \sum_\lambda
      \left| \frac{\overline{\tau_{CAMS}(\lambda)}}{\overline{\tau_{CAMS}(550)}} - \tau_m(\lambda; \tau_{ref} = 1) \right|

   where the bars are averages over the image.
7. **Look-up tables.** The radiative transfer LUTs are reduced to the geometries of the image and to
   the selected model (`Atmospheric diffuse light`_).
8. **Wind speed.** The wind speed of CAMS is used for the sunglint (the retrieval from the image,
   :py:meth:`~grs.grs_kernel.Kernel.rugosity_est_chunk`, is not used for the moment).
9. **Aerosol optical thickness** on a coarse grid (`Aerosol retrieval`_).
10. **Refined look-up tables** on the range of the retrieved AOT, with a 0.01 step.
11. **Atmospheric and sunglint correction** of every pixel, block by block
    (`Remote-sensing reflectance`_).
12. **Flags and mask.** Bit 23 (``neg_rrs``) is set where :math:`R_{rs}(490)` or :math:`R_{rs}(565)` is
    below :math:`-5 \times 10^{-4}`. The binary ``mask`` is 0 (good) for the pixels with bit 3 (water
    index) set and none of the bits 0 (no data), 10 (SURFWATER cloud and shadow), 11, 12 and 13
    (OmniCloudMask thick cloud, thin cloud and cloud shadow), 14 (Landsat dilated cloud), 21 and 22 (snow and
    ice) and 23 (negative Rrs); it is 1 elsewhere
    (:py:meth:`Masking.create_mask <grs.mask.Masking.create_mask>`).
13. **Output.** :py:class:`~grs.output.L2aProduct` writes ``Rrs``, ``BRDFg``, ``aot550``, ``wind``,
    ``flags``, ``mask`` and the ancillary data as Zarr or NetCDF (see :doc:`api/output`).

Gaseous transmittance
---------------------

For each gas, the band transmittance :math:`T_{gas}(\lambda; c)` is tabulated against the total
column :math:`c` and convolved with the spectral response of the bands. Step 4 corrects for the
gases absorbing high in the atmosphere, above the scattering layer:

.. math::

   R_{TOA}(\lambda) \leftarrow \frac{R_{TOA}(\lambda)}{T_{O_3}(\lambda)\, T_{NO_2}(\lambda)\, T_{bg}(\lambda)}

(:math:`T_{bg}`: CO, CO\ :sub:`2`, O\ :sub:`2` and O\ :sub:`4`, for the CAMS surface pressure). Water vapour and methane, mostly in the lower layers, are taken
into account in the radiative transfer equations below through

.. math::

   T_g(\lambda) = T_{H_2O}(\lambda; C_{H_2O})\, T_{CH_4}(\lambda; C_{CH_4}), \qquad
   T_g^{diff}(\lambda) = T_{H_2O}(\lambda; 0.5\, C_{H_2O})\, T_{CH_4}(\lambda; 0.65\, C_{CH_4})

where the factors 0.5 and 0.65 account for the part of the diffuse light path that is above the gases (6S approach,
``settings: gas_coupling: '6s'``, GRSprocessor <= 3.1.1).

By default (``gas_coupling: 'path_length'``), the water vapour of :math:`T_g^{diff}` and of the transmittance of the
water-leaving signal :math:`T_g^{w}` is computed, inside the absorption windows of 684-990 nm (O\ :sub:`2`-B, H\ :sub:`2`\ O
720, O\ :sub:`2`-A, H\ :sub:`2`\ O 820, 900 and 940 nm), with the photon path-length model of ``radcalnet_oc``
(:py:mod:`grs.gas_coupling`), channel by channel before the convolution with the spectral responses:

.. math::

   T = \left(1 + s^2\, \eta\, M \tau_{H_2O}\right)^{-1/s^2}

where :math:`\eta` (ratio of the mean absorber path to the geometric one) and :math:`s^2` (relative variance of the
paths), fitted on SOS-ABS coupled simulations for the path reflectance and the water-leaving term, depend linearly on
:math:`M - 2`, :math:`\tau_{ref} - 0.1` (mean CAMS AOT of the scene) and :math:`\ln(C_{H_2O} / 2\,\mathrm{g\,cm^{-2}})`.
Outside the windows the factors above are kept (0.5 for the diffuse light, 1 for the water-leaving signal); the
sunglint, a direct beam, keeps :math:`T_g`. Only B5 to B8 of Sentinel-2 change (B8: up to a few
:math:`10^{-4}` sr\ :sup:`-1` on :math:`R_{rs}(842)`); without the coupling :math:`T_g^{w} = T_g`.

Atmospheric diffuse light
-------------------------

The LUT intensities :math:`I_m` of the selected aerosol model (weight :math:`w_m`) give the reflectance
of the atmosphere and of the sky light reflected by the air-water interface:

.. math::

   R_{diff}(\lambda; \tau_{ref}, \theta_s, \theta_v, \phi) =
   \frac{1}{\cos\theta_s} \sum_m w_m\, I_m(\lambda; \tau_{ref}, \theta_s, \theta_v, \phi)

which is removed from the TOA signal after scaling for the pressure and the gaseous absorption:

.. math::

   R_{corr}(\lambda) = R_{TOA}(\lambda) - T_g^{diff}(\lambda)\, \frac{P}{P_0}\, R_{diff}(\lambda; \tau_{ref})

Transmittances
--------------

With the two-way air mass :math:`M = 1/\cos\theta_s + 1/\cos\theta_v`:

.. math::

   T_{dir}(\lambda) = \exp\left[-\left(\tau_a(\lambda) + \tau_R(\lambda)\,\frac{P}{P_0}\right) M\right]

.. math::

   T_{tot}(\lambda) = T_{\downarrow}(\lambda; \theta_s)\; T_{\downarrow}(\lambda; \bar\theta_v)^{1.05}\; T_g^{w}(\lambda)

where :math:`T_{\downarrow}` is the total (direct + diffuse) transmittance of the downward irradiance
from the LUT and :math:`\bar\theta_v` the viewing angle averaged over the bands.

Sunglint
--------

The sea surface is described by the isotropic slope distribution of Cox and Munk (1954), whose mean
square slope depends on the wind speed:

.. math::

   \sigma^2 = 0.003 + 0.00512\, U

The water-leaving signal is negligible in the SWIR: the sunglint is measured in a SWIR band
:math:`\lambda_s` and extrapolated to all the bands with its spectral shape :math:`\varepsilon(\lambda)`
and the slope probability of each band (which differs between the bands of Sentinel-2, because of
their different viewing angles):

.. math::

   R_f = \frac{\varepsilon(\lambda_r)\, P_{slope}(\lambda_r)\, R_{corr}(\lambda_s)}
              {T_g(\lambda_s)\, T_{dir}(\lambda_s)\, \varepsilon(\lambda_s)\, P_{slope}(\lambda_s)}

.. math::

   R_g(\lambda) = T_g(\lambda)\, T_{dir}(\lambda)\, \varepsilon(\lambda)\, P_{slope}(\lambda)\,
   \frac{R_f}{\varepsilon(\lambda_r)\, P_{slope}(\lambda_r)}

:math:`R_f` is exported as ``BRDFg``.

.. note::

   The slope probability :math:`P_{slope}` is set to 1 by default (``settings: p_slope: false`` of the
   configuration, see :py:meth:`~grs.grs_kernel.Kernel.p_slope`): the spectral extrapolation then only
   depends on :math:`\varepsilon(\lambda)` and on the transmittances. ``p_slope: true`` (or
   ``Process.execute(p_slope=True)``) evaluates the isotropic Cox-Munk probability with the CAMS wind; it is a
   development option, not validated yet (azimuth convention).

Remote-sensing reflectance
--------------------------

.. math::

   R_{rs}(\lambda) = \frac{R_{corr}(\lambda) - R_g(\lambda)}{\pi\, T_{tot}(\lambda)}

(the division by :math:`T_{tot}` is only applied where :math:`R_{corr} \ge R_g`). Every pixel uses the
AOT interpolated from the coarse map of step 9, and its own pressure and gaseous transmittances.

.. _methods-aerosol:

Aerosol retrieval
-----------------

The AOT is retrieved on a coarse grid of pixel size ``aot_resolution`` (240 m by default): each coarse
pixel :math:`B` is the mean of its water pixels :math:`W_B`, and is kept if it has enough of them,

.. math::

   \bar R_B = \frac{1}{N_B} \sum_{\mathbf{x} \in W_B} R(\mathbf{x}), \qquad N_B > p\, \max_{B'} N_{B'}

The coarse grid is cut into blocks of ``aot_chunk`` pixels. In each block, the AOT is the largest one
that does not make the reflectance of too many pixels negative. For a set of tested values,

.. math::

   N(\tau_{ref}) = \#\left\{ \mathbf{x} \in V : \min_\lambda R(\lambda, \mathbf{x}; \tau_{ref}) < 0 \right\},
   \qquad
   \hat\tau_{ref} = \max\left\{ \tau_{ref} : N(\tau_{ref}) < 0.05\, \max_\tau N(\tau) \right\}

where :math:`V` are the pixels that are not already negative for :math:`\tau_{ref} = 0` (e.g.
shadows). This is done in three passes:

1. **SWIR bound**, with :math:`R = R_{corr}` in the two SWIR bands
   (:py:meth:`~grs.grs_kernel.Kernel.aerosol_swir_chunk`);
2. the same, refined with 21 values between 0 and :math:`\max(\tau_{max}, 0.12)`;
3. **visible-NIR retrieval**, with :math:`R = (R_{corr} - R_g)/\pi` in the first seven bands, for 21
   values between 0 and :math:`1.02\, \tau_{max}` (:py:meth:`~grs.grs_kernel.Kernel.aerosol_visible_chunk`).
   Without a valid value, the mean CAMS AOD of the block is used.

The map of the block values is then cleaned and smoothed: values above ``outlier_factor`` (1.5) times
the median are replaced by the median, then a weighted mean filter over ``aot_smoothing_blocks`` (3)
blocks (weights: number of water pixels of the blocks) and a NaN-aware box filter over about one block
(on a grid of ``fine_step`` coarse pixels) are applied, and the map is interpolated back to the coarse
grid.

With :math:`p` = ``min_pixel_prop`` (0.5), these settings are set in the ``aerosol`` section of the
configuration (see :doc:`configuration`), with the size ``aot_chunk`` (64) of the blocks. With the
defaults, the blocks are 15 km wide (about 7 x 7 blocks per Sentinel-2 tile): against AERONET-OC
measurements, this block size gave the most accurate AOT and :math:`R_{rs}` of the sizes tested (15 to
123 km); larger blocks underestimate the AOT in heterogeneous coastal scenes.

The coarse resolution is stored in the ``aot_resolution`` attribute of the output product.

References
----------

* Harmel, T., Chami, M., Tormos, T., Reynaud, N., Danis, P.-A. (2018). Sunglint correction of the
  Multi-Spectral Instrument (MSI)-SENTINEL-2 imagery over inland and sea waters from SWIR bands.
  *Remote Sensing of Environment*, 204, 308-321.
  `doi:10.1016/j.rse.2017.10.022 <https://doi.org/10.1016/j.rse.2017.10.022>`__
* Cox, C., Munk, W. (1954). Measurement of the roughness of the sea surface from photographs of the
  sun's glitter. *Journal of the Optical Society of America*, 44(11), 838-850.
