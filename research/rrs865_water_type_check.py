"""Is the water-leaving reflectance at 865 nm negligible (black-pixel assumption for the aerosol) on 55KDV, per water type?

GRS Rrs of the default run (off.nc, GRSdriver 2.2.0, p_slope 0) on the 2 x 2 averaged grid (40 m), classified with the
GRSl2bgen OWT (Spyrakos et al. 2018, 13 types; Bi et al. 2024; Cordeiro 2022 SPM; spectral angle, Cordeiro Euclidean).
Per class: Rrs(865) distribution, share above 1e-4 and 3e-4 sr-1, and the NIR similarity check (Ruddick et al. 2006,
Table 3 p. 1177: rho_w(778.5)/rho_w(864.8) = 1.82, shape +-5 %): Rrs(783)/Rrs(865) within 1.73-1.91 where Rrs(865) >
2e-4 sr-1 means real water-leaving reflectance; far outside it, a residual (glint, aerosol) of the correction.
Also Spearman correlation of Rrs(865) with the glint (BRDFg) per class, and the distance to land.
AOT equivalent of rho_w(865) (single scattering, rough): d_tau(865) ~ pi Rrs(865) 4 mu_s mu_v / (omega P), with
omega 0.98 and P(Theta) 0.35 (maritime, Theta ~150 deg) and the scene geometry.

    ~/.local/bin/runjob -m 12G -n rrs865_owt -f -- /bin/bash -c 'cd <worktree> && ~/anaconda3/envs/py12/bin/python -u \\
        research/rrs865_water_type_check.py'
"""
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import GRSl2bgen  # noqa: E402
from GRSl2bgen.owt import OWT, OWT_process  # noqa: E402

OUT = Path('/data/grs/cache/research/slope_stats/55KDV_20161115')
SIM = (1.73, 1.91)
RRS_SIG = 2e-4
d = xr.open_dataset(OUT / 'off.nc')
l2bgen_dir = Path(GRSl2bgen.__file__).resolve().parents[1]
l2bgen_commit = subprocess.run(['git', '-C', str(l2bgen_dir), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                               text=True).stdout.strip()
print(f'GRS run {d.attrs.get("product_name", "")}, grsdriver {d.attrs.get("grsdriver_commit")}; '
      f'GRSl2bgen {GRSl2bgen.__version__} ({l2bgen_commit}, {l2bgen_dir})')
water20 = np.isfinite(d.Rrs.sel(wl=865).values)
dland20 = distance_transform_edt(water20) * 0.02
c = d[['Rrs', 'BRDFg']].coarsen(x=2, y=2, boundary='trim').mean()
c['dland'] = (('y', 'x'), dland20[:c.sizes['y'] * 2, :c.sizes['x'] * 2].reshape(c.sizes['y'], 2, c.sizes['x'], 2).mean((1, 3)))
c = c.load()
owt = OWT_process(c[['Rrs']], chunk=512)
owt.execute()
o = owt.output.load()

r865 = c.Rrs.sel(wl=865).values
r783 = c.Rrs.sel(wl=783).values
ok = np.isfinite(r865)
brdf = c.BRDFg.values
dl = c.dland.values
print(f'{ok.sum()} water pixels at 40 m; Rrs(865) median {np.nanmedian(r865):+.2e}, p10 {np.nanpercentile(r865, 10):+.2e}, '
      f'p90 {np.nanpercentile(r865, 90):+.2e} sr-1')

rows = []
for name, var in (('Spyrakos2018', 'owt_index_Spyrakos2018'), ('Bi2024', 'owt_index_Bi2024'),
                  ('Cordeiro2022SPM', 'owt_index_Cordeiro2022SPM')):
    idx = o[var]
    idx = (idx.isel(Nclasses=0) if 'Nclasses' in idx.dims else idx).values
    info = OWT(c[['Rrs']].isel(x=slice(0, 2), y=slice(0, 2)), owt_database=name, chunk=None).owt_info
    labels = {k: v['label'].split('\n')[0][:60] for k, v in info.items()}
    for k in np.unique(idx[ok & np.isfinite(idx)]):
        sel = ok & (idx == k)
        n = int(sel.sum())
        if n < 200:
            continue
        x = r865[sel]
        sig = sel & (r865 > RRS_SIG) & (r783 > 0)
        ratio = r783[sig] / r865[sig]
        rho, _ = spearmanr(x, brdf[sel]) if n > 10 else (np.nan, None)
        rows.append(dict(scheme=name, owt=int(k), label=labels.get(int(k), ''), n=n, share=n / ok.sum(),
                         rrs865_med=np.median(x), rrs865_p90=np.percentile(x, 90),
                         gt1e4=np.mean(x > 1e-4), gt3e4=np.mean(x > 3e-4), n_sig=int(sig.sum()),
                         sim_ratio_med=np.median(ratio) if sig.sum() else np.nan,
                         sim_ok=np.mean((ratio >= SIM[0]) & (ratio <= SIM[1])) if sig.sum() else np.nan,
                         rho_glint=rho, dland_med=np.median(dl[sel])))
tab = pd.DataFrame(rows)
pd.set_option('display.width', 250)
pd.set_option('display.max_colwidth', 45)
fmt = {'share': '{:.3f}'.format, 'rrs865_med': '{:+.1e}'.format, 'rrs865_p90': '{:+.1e}'.format,
       'gt1e4': '{:.2f}'.format, 'gt3e4': '{:.2f}'.format, 'sim_ratio_med': '{:.2f}'.format, 'sim_ok': '{:.2f}'.format,
       'rho_glint': '{:+.2f}'.format, 'dland_med': '{:.1f}'.format}
for name, g in tab.groupby('scheme', sort=False):
    print(f'\n== {name}')
    print(g.drop(columns='scheme').to_string(index=False, formatters=fmt))
tab.to_csv(OUT / 'rrs865_water_type.csv', index=False)

# whole water: Rrs(865) against the glint level and distance to land
print('\nRrs(865) median by BRDFg decile (all water) and by distance to land')
q = np.nanpercentile(brdf[ok], np.arange(0, 101, 10))
for i in range(10):
    s = ok & (brdf >= q[i]) & (brdf <= q[i + 1])
    print(f'  BRDFg {q[i]:.4f}-{q[i + 1]:.4f}: Rrs865 median {np.median(r865[s]):+.2e}, >1e-4 {np.mean(r865[s] > 1e-4):.2f}')
for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 10), (10, 100)):
    s = ok & (dl >= lo) & (dl < hi)
    if s.sum():
        sig = s & (r865 > RRS_SIG) & (r783 > 0)
        rr = r783[sig] / r865[sig]
        print(f'  {lo:>2d}-{hi:<3d} km from land: n {s.sum():7d}, Rrs865 median {np.median(r865[s]):+.2e}, '
              f'>1e-4 {np.mean(r865[s] > 1e-4):.2f}, >3e-4 {np.mean(r865[s] > 3e-4):.2f}; similarity ratio median '
              f'{np.median(rr) if sig.sum() else np.nan:.2f} ({np.mean((rr >= SIM[0]) & (rr <= SIM[1])) if sig.sum() else np.nan:.2f} in range, n {sig.sum()})')

# AOT equivalent (rough single scattering)
sza = float(d.attrs.get('mean_solar_zenith_angle', 30.))
vza = 5.                                     # near nadir on the subset (assumed)
k = 4 * np.cos(np.radians(sza)) * np.cos(np.radians(vza)) / (0.98 * 0.35)
print(f'\nAOT(865) equivalent of rho_w = pi Rrs: {k * np.pi:.1f} x Rrs(865) (sza {sza:.1f}, vza {vza:.1f}; rough): '
      f'Rrs 1e-4 -> {k * np.pi * 1e-4:.4f}, 3e-4 -> {k * np.pi * 3e-4:.4f}, 6e-4 -> {k * np.pi * 6e-4:.4f}')

fig, ax = plt.subplots(1, 3, figsize=(20, 6.5))
sp = o['owt_index_Spyrakos2018'].isel(Nclasses=0).values
im = ax[0].imshow(np.where(ok, sp, np.nan), cmap='tab20', vmin=0.5, vmax=13.5, interpolation='nearest')
plt.colorbar(im, ax=ax[0], shrink=0.7, ticks=range(1, 14))
ax[0].set_title('Spyrakos 2018 OWT (best class)')
im = ax[1].imshow(np.where(ok, r865, np.nan), vmin=-3e-4, vmax=6e-4, cmap='RdBu_r')
plt.colorbar(im, ax=ax[1], shrink=0.7)
ax[1].set_title('GRS Rrs(865) (sr-1)')
ratio = np.where(ok & (r865 > RRS_SIG) & (r783 > 0), r783 / np.where(r865 > 0, r865, np.nan), np.nan)
im = ax[2].imshow(ratio, vmin=0.5, vmax=3, cmap='PuOr')
plt.colorbar(im, ax=ax[2], shrink=0.7)
ax[2].set_title(f'Rrs(783)/Rrs(865) where Rrs(865) > {RRS_SIG:g} (similarity 1.73-1.91)')
for a in ax:
    a.set_xticks([]), a.set_yticks([])
fig.tight_layout()
fig.savefig(OUT / 'rrs865_water_type.png', dpi=80)
print('saved', OUT / 'rrs865_water_type.png', OUT / 'rrs865_water_type.csv')
