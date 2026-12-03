import sys, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors

import cmasher as cmr

import dreams_python
from dreams_python import emulation



plt.rcParams['text.usetex'] = True 
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 2.25*1.25
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.minor.visible'] = 'true'
plt.rcParams['ytick.minor.visible'] = 'true'
plt.rcParams['xtick.major.width'] = 1.5*1.25
plt.rcParams['ytick.major.width'] = 1.5*1.25
plt.rcParams['xtick.minor.width'] = 1.0*1.25
plt.rcParams['ytick.minor.width'] = 1.0*1.25
plt.rcParams['xtick.major.size'] = 8
plt.rcParams['ytick.major.size'] = 8
plt.rcParams['xtick.minor.size'] = 4.5
plt.rcParams['ytick.minor.size'] = 4.5
plt.rcParams['xtick.top']   = True
plt.rcParams['ytick.right'] = True


## load in parameter file
mvs = dreams_python.DREAMS('/standard/DREAMS',suite='varied_mass',DM_type='CDM',sobol_number=6)
params, header = mvs.read_param_file('TNG_SB6.txt')

snapshot = 90
merger_tree = np.load('./merger_trees.npy',allow_pickle=True).item()

halo_mass    = np.log10(merger_tree[snapshot]['GroupMass'][...]+1e5)
stellar_mass = np.log10(merger_tree[snapshot]['SubhaloMassType4'][...]+1e3)
bh_mass      = np.log10(merger_tree[snapshot]['SubhaloMassType5'][...]+1e3)
gas_mass     = np.log10(merger_tree[snapshot]['SubhaloMassType0'][...]+1e3)
sizes        = np.log10(merger_tree[snapshot]['SubhaloHalfmassRadType'][...]+1e-4)
gas_metals   = merger_tree[snapshot]['SubhaloGasMetallicity'][...]+1e-5
sfrs         = np.log10(merger_tree[snapshot]['SubhaloSFR'][...]+1e-4)

gas_metals = np.log10( gas_metals * 0.35/0.76 * 1/16 ) + 12

_labels_raw = np.column_stack([
    halo_mass, stellar_mass, bh_mass, gas_mass, sizes, gas_metals, sfrs
])
_finite_mask = np.all(~np.isnan(_labels_raw), axis=1)

n_bad = (~_finite_mask).sum()
if n_bad > 0:
    print(f"Dropping {n_bad}/{len(_finite_mask)} simulations with NaN/inf values.")

halo_mass    = halo_mass[_finite_mask]
stellar_mass = stellar_mass[_finite_mask]
bh_mass      = bh_mass[_finite_mask]
gas_mass     = gas_mass[_finite_mask]
sizes        = sizes[_finite_mask]
gas_metals   = gas_metals[_finite_mask]
sfrs         = sfrs[_finite_mask]
params       = params[_finite_mask]  ## keep params in sync!!

features = np.array([
    params[:, 0],
    params[:, 1],
    params[:, 2],
    np.log10(params[:, 3]), ## sn1, sn2, and AGN are log spaced
    np.log10(params[:, 4]),
    np.log10(params[:, 5])
]).T
labels = np.column_stack([
    halo_mass   ,
    stellar_mass,
    bh_mass     ,
    gas_mass    ,
    sizes       ,
    gas_metals  ,
    sfrs        
])

raw = labels

hmass_min,   hmass_max   = 9, 13
omega_m_min, omega_m_max = 0.274, 0.354
sigma_8_min, sigma_8_max = 0.780, 0.888
sn1_min,     sn1_max     = 3.6, 3.6
sn2_min,     sn2_max     = 7.4, 7.4
agn1_min,    agn1_max    = 0.1, 0.1

context_min = np.array([
    hmass_min,
    omega_m_min,
    sigma_8_min,
    np.log10(sn1_min),
    np.log10(sn2_min),
    np.log10(agn1_min),
])
context_max = np.array([
    hmass_max,
    omega_m_max,
    sigma_8_max,
    np.log10(sn1_max),
    np.log10(sn2_max),
    np.log10(agn1_max),
])

tng_dir = '/home/aku7cf/DREAMS/mass_varied/calibration/'

tng_hm    = np.log10(np.load(tng_dir+'./data/tng_all_hm.npy') + 1e5)

halo_mass_min = 9
halo_mass_max = 13
fid_omega_m   = 0.31
fid_sigma_8   = 0.8159
fid_sn1       = 3.6
fid_sn2       = 7.4
fid_agn       = 0.1

tng_mask = (tng_hm > halo_mass_min) & (tng_hm < halo_mass_max)


fig, axs = plt.subplots(4, 2, figsize=(10, 7), sharex='col')

def median(x, y):
    filter_infs = np.isfinite(y) & (x > 0)
    
    x = x[filter_infs]
    y = y[filter_infs]
    
    dx = 0.1
    xs = np.arange(np.nanmin(x), np.nanmax(x), dx)
    ys      = np.zeros_like(xs)
    ys_lo   = np.zeros_like(xs)
    ys_hi   = np.zeros_like(xs)
    
    for index, xval in enumerate(xs):
        within_dx = (x > xval) & (x < xval + dx)
        if sum(within_dx) < 10:
            ys[index]    = np.nan
            ys_lo[index] = np.nan
            ys_hi[index] = np.nan
        else:
            ys[index]    = np.nanmedian(y[within_dx])
            ys_lo[index] = np.nanpercentile(y[within_dx], 16)
            ys_hi[index] = np.nanpercentile(y[within_dx], 84)
    
    return xs, ys, ys_lo, ys_hi

sn1_size_mass_x = []
sn2_size_mass_x = []
agn_size_mass_x = []

sn1_size_mass_y = []
sn2_size_mass_y = []
agn_size_mass_y = []

sn1_mass_metallicity_x = []
sn2_mass_metallicity_x = []
agn_mass_metallicity_x = []

sn1_mass_metallicity_y = []
sn2_mass_metallicity_y = []
agn_mass_metallicity_y = []

sn1_gas_mass_x = []
sn2_gas_mass_x = []
agn_gas_mass_x = []

sn1_gas_mass_y = []
sn2_gas_mass_y = []
agn_gas_mass_y = []

sn1_sfr_x = []
sn2_sfr_x = []
agn_sfr_x = []

sn1_sfr_y = []
sn2_sfr_y = []
agn_sfr_y = []

scatter_size = []
scatter_Zgas = []
scatter_Mgas = []
scatter_sfr  = []

n_samples = sum(tng_mask)
n_per_point = 100
colors = cmr.take_cmap_colors('cmr.rainforest', 31, cmap_range=(0.1, 0.9), return_fmt='hex')

sn1 = np.logspace(np.log10(0.25),np.log10(4.0),31)
sn2 = np.logspace(np.log10(0.5) ,np.log10(2.0),31)
agn = np.logspace(np.log10(0.25),np.log10(4.0),31)

print(f'Generating {n_samples*n_per_point:,} samples ({n_samples:,} total with {n_per_point:,} redundancy)')
batch_size = n_samples // 5

for jjj in range(2):
    if jjj == 0:
        continue
    ranges = [sn1, sn2, agn]
    var = [r'\bar{e}_w', r'\kappa_w', r'\epsilon_{f,\,{\rm high}}']
    names = ['sn1','sn2','agn']
    print(var[jjj])

    for index, mult in enumerate(ranges[jjj]):
        print(f'\t{index+1}/{len(ranges[jjj])}...')

        np.random.seed(67000 + jjj * 100 + index)

        # Determine variable multipliers for context matrix
        sn1_val = np.log10(fid_sn1 * mult) if jjj == 0 else np.log10(fid_sn1)
        sn2_val = np.log10(fid_sn2 * mult) if jjj == 1 else np.log10(fid_sn2)
        agn_val = np.log10(fid_agn * mult) if jjj == 2 else np.log10(fid_agn)

        sampled_indices = np.random.choice(len(tng_hm[tng_mask]), size=n_samples, replace=False)
        sampled_hm = tng_hm[tng_mask][sampled_indices]
        
        context = np.column_stack([
            sampled_hm,
            np.full(n_samples, fid_omega_m),
            np.full(n_samples, fid_sigma_8),
            np.full(n_samples, sn1_val),
            np.full(n_samples, sn2_val),
            np.full(n_samples, agn_val),
        ])
        if os.path.exists(f'./data/results_2/{names[jjj]}_{index}.npy'):
            ensemble_mean = np.load(f'./data/results_2/{names[jjj]}_{index}.npy')
        else:
            flow = emulation.emulator(features, labels, f'subfind_single')
            
            # Batched inference
            posterior_draws_list = []
            for i in range(0, n_samples, batch_size):
                print(f'\t\tBatch {i}')
                context_batch = context[i : i + batch_size]
                
                # Predict batch on flow model (using run 0 as in original)
                draws_batch = flow.make_prediction(context_batch, n_samples=n_per_point)
                posterior_draws_list.append(draws_batch)
                
            # Concatenate predictions along the point axis (axis 1)
            posterior_draws = np.concatenate(posterior_draws_list, axis=1)
        
            # Sample one draw per point for the ensemble mean
            n_points = posterior_draws.shape[1]
            chosen = np.random.randint(0, n_per_point, size=n_points)
            ensemble_mean = posterior_draws[chosen, np.arange(n_points)]
    
            np.save(f'./data/results_2/{names[jjj]}_{index}.npy', ensemble_mean)
        
        size_mass_x, size_mass_y, size_mass_lo, size_mass_hi = median( ensemble_mean[:, 2], ensemble_mean[:, 3] )
        mzr_x, mzr_y, mzr_lo, mzr_hi = median( ensemble_mean[:, 2], ensemble_mean[:, 4] )
        fgas_hm_x, fgas_hm_y, fgas_hm_lo, fgas_hm_hi = median( ensemble_mean[:,2], ensemble_mean[:, 0] )
        sfms_x, sfms_y, sfms_lo, sfms_hi = median( ensemble_mean[:, 2], ensemble_mean[:, 5] )

        axs[0,0].plot( size_mass_x, size_mass_y, color=colors[index], linestyle='-', lw=2.5 )
        axs[1,0].plot( mzr_x, mzr_y, color=colors[index], linestyle='-', lw=2.5 )
        axs[2,0].plot( fgas_hm_x, fgas_hm_y, color=colors[index], linestyle='-', lw=2.5 )
        axs[3,0].plot( sfms_x, sfms_y, color=colors[index], linestyle='-', lw=2.5 )
        
        if index == 15:
            mask = size_mass_x > 7
            scatter_per_bin = (size_mass_hi[mask] - size_mass_lo[mask]) / 2.0
            avg_scatter = np.nanmedian(scatter_per_bin)
            scatter_size.append(avg_scatter)

            mask = mzr_x > 7
            scatter_per_bin = (mzr_hi[mask] - mzr_lo[mask]) / 2.0
            avg_scatter = np.nanmedian(scatter_per_bin)
            scatter_Zgas.append(avg_scatter)

            mask = fgas_hm_x > 7
            scatter_per_bin = (fgas_hm_hi[mask] - fgas_hm_lo[mask]) / 2.0
            avg_scatter = np.nanmedian(scatter_per_bin)
            scatter_Mgas.append(avg_scatter)

            mask = sfms_x > 7
            scatter_per_bin = (sfms_hi[mask] - sfms_lo[mask]) / 2.0
            avg_scatter = np.nanmedian(scatter_per_bin)
            scatter_sfr.append(avg_scatter)
        
        if jjj == 0:
            sn1_size_mass_x.append(size_mass_x)
            sn1_size_mass_y.append(size_mass_y)

            sn1_mass_metallicity_x.append(mzr_x)
            sn1_mass_metallicity_y.append(mzr_y)

            sn1_gas_mass_x.append(fgas_hm_x)
            sn1_gas_mass_y.append(fgas_hm_y)

            sn1_sfr_x.append(sfms_x)
            sn1_sfr_y.append(sfms_y)
        elif jjj == 1:
            sn2_size_mass_x.append(size_mass_x)
            sn2_size_mass_y.append(size_mass_y)

            sn2_mass_metallicity_x.append(mzr_x)
            sn2_mass_metallicity_y.append(mzr_y)

            sn2_gas_mass_x.append(fgas_hm_x)
            sn2_gas_mass_y.append(fgas_hm_y)

            sn2_sfr_x.append(sfms_x)
            sn2_sfr_y.append(sfms_y)
        else:
            agn_size_mass_x.append(size_mass_x)
            agn_size_mass_y.append(size_mass_y)

            agn_mass_metallicity_x.append(mzr_x)
            agn_mass_metallicity_y.append(mzr_y)

            agn_gas_mass_x.append(fgas_hm_x)
            agn_gas_mass_y.append(fgas_hm_y)

            agn_sfr_x.append(sfms_x)
            agn_sfr_y.append(sfms_y)
    print()

print('Done with emulating...')

mvalues = [8, 9, 10, 11]
ls = ['-','-.','--',':']
labels = [r'$10^{%0.1f}~{\rm M}_\odot$' %m for m in mvalues]
masscolors = cmr.take_cmap_colors('cmr.dusk', len(mvalues), cmap_range=(0.2, 0.8), return_fmt='hex')

def get_mstar_at_val(all_x, all_y, x_val):
    y_vals = []
    for i, xs in enumerate(all_x):
        ys = all_y[i]

        index = np.nanargmin(np.abs( xs - x_val ))

        y_vals.append(ys[index])

    return np.array(y_vals)


for i, m in enumerate(mvalues):
    print(f'\tMstar = 10^{m:0.1f}...')

    axs[0,0].axvline(m,color=masscolors[i],ls=ls[i],zorder=-1)
    axs[1,0].axvline(m,color=masscolors[i],ls=ls[i],zorder=-1)
    axs[2,0].axvline(m,color=masscolors[i],ls=ls[i],zorder=-1)
    axs[3,0].axvline(m,color=masscolors[i],ls=ls[i],zorder=-1)

    # size_sn1 = get_mstar_at_val( sn1_size_mass_x, sn1_size_mass_y, m )
    size_sn2 = get_mstar_at_val( sn2_size_mass_x, sn2_size_mass_y, m )
    # size_agn = get_mstar_at_val( agn_size_mass_x, agn_size_mass_y, m )

    # size_sn1 -= size_sn1[15]
    size_sn2 -= size_sn2[15]
    # size_agn -= size_agn[15]

    # axs[0,1].plot( np.log10(sn1*fid_sn1), size_sn1, ls=ls[i], color=masscolors[i], lw=2.5 )
    axs[0,1].plot( np.log10(sn2*fid_sn2), size_sn2, ls=ls[i], color=masscolors[i], lw=2.5 )
    # axs[0,2].plot( np.log10(agn*fid_agn), size_agn, ls=ls[i], color=masscolors[i], lw=2.5 )

    # metal_sn1 = get_mstar_at_val( sn1_mass_metallicity_x, sn1_mass_metallicity_y, m )
    metal_sn2 = get_mstar_at_val( sn2_mass_metallicity_x, sn2_mass_metallicity_y, m )
    # metal_agn = get_mstar_at_val( agn_mass_metallicity_x, agn_mass_metallicity_y, m )

    # metal_sn1 -= metal_sn1[15]
    metal_sn2 -= metal_sn2[15]
    # metal_agn -= metal_agn[15]

    # axs[1,1].plot( np.log10(sn1*fid_sn1), metal_sn1, ls=ls[i], color=masscolors[i], lw=2.5 )
    axs[1,1].plot( np.log10(sn2*fid_sn2), metal_sn2, ls=ls[i], color=masscolors[i], lw=2.5 )
    # axs[1,2].plot( np.log10(agn*fid_agn), metal_agn, ls=ls[i], color=masscolors[i], lw=2.5 )

    # gas_sn1 = get_mstar_at_val( sn1_gas_mass_x, sn1_gas_mass_y, m )
    gas_sn2 = get_mstar_at_val( sn2_gas_mass_x, sn2_gas_mass_y, m )
    # gas_agn = get_mstar_at_val( agn_gas_mass_x, agn_gas_mass_y, m )

    # gas_sn1 -= gas_sn1[15]
    gas_sn2 -= gas_sn2[15]
    # gas_agn -= gas_agn[15]

    # axs[2,1].plot( np.log10(sn1*fid_sn1), gas_sn1, ls=ls[i], color=masscolors[i], lw=2.5 )
    axs[2,1].plot( np.log10(sn2*fid_sn2), gas_sn2, ls=ls[i], color=masscolors[i], lw=2.5 )
    # axs[2,2].plot( np.log10(agn*fid_agn), gas_agn, ls=ls[i], color=masscolors[i], lw=2.5 )

    # sfr_sn1 = get_mstar_at_val( sn1_sfr_x, sn1_sfr_y, m )
    sfr_sn2 = get_mstar_at_val( sn2_sfr_x, sn2_sfr_y, m )
    # sfr_agn = get_mstar_at_val( agn_sfr_x, agn_sfr_y, m )

    # sfr_sn1 -= sfr_sn1[15]
    sfr_sn2 -= sfr_sn2[15]
    # sfr_agn -= sfr_agn[15]

    # axs[3,1].plot( np.log10(sn1*fid_sn1), sfr_sn1, ls=ls[i], color=masscolors[i], lw=2.5 )
    axs[3,1].plot( np.log10(sn2*fid_sn2), sfr_sn2, ls=ls[i], color=masscolors[i], lw=2.5 )
    # axs[3,2].plot( np.log10(agn*fid_agn), sfr_agn, ls=ls[i], color=masscolors[i], lw=2.5 )


scatter_size = [0.26]
scatter_Zgas = [0.18]
scatter_Mgas = [0.31]
scatter_sfr  = [0.45]

axs[0,1].axhspan( -scatter_size[0], scatter_size[0], color='gray', alpha=0.25, zorder=-1 )
# axs[0,1].axhspan( -scatter_size[0], scatter_size[0], color='gray', alpha=0.25, zorder=-1 )
# axs[0,2].axhspan( -scatter_size[0], scatter_size[0], color='gray', alpha=0.25, zorder=-1 )

axs[1,1].axhspan( -scatter_Zgas[0], scatter_Zgas[0], color='gray', alpha=0.25, zorder=-1 )
# axs[1,1].axhspan( -scatter_Zgas[0], scatter_Zgas[0], color='gray', alpha=0.25, zorder=-1 )
# axs[1,2].axhspan( -scatter_Zgas[0], scatter_Zgas[0], color='gray', alpha=0.25, zorder=-1 )

axs[2,1].axhspan( -scatter_Mgas[0], scatter_Mgas[0], color='gray', alpha=0.25, zorder=-1 )
# axs[2,1].axhspan( -scatter_Mgas[0], scatter_Mgas[0], color='gray', alpha=0.25, zorder=-1 )
# axs[2,2].axhspan( -scatter_Mgas[0], scatter_Mgas[0], color='gray', alpha=0.25, zorder=-1 )

axs[3,1].axhspan( -scatter_sfr[0], scatter_sfr[0], color='gray', alpha=0.25, zorder=-1 )
# axs[3,1].axhspan( -scatter_sfr[0], scatter_sfr[0], color='gray', alpha=0.25, zorder=-1 )
# axs[3,2].axhspan( -scatter_sfr[0], scatter_sfr[0], color='gray', alpha=0.25, zorder=-1 )

axs[0,1].text(0.95,0.075,r'$\langle\sigma\rangle_{R_{\star}}=\pm%0.2f~{\rm dex}$' %scatter_size[0],
              transform=axs[0,1].transAxes,ha='right', color='gray')
axs[1,1].text(0.05,0.125,r'$\langle\sigma\rangle_{Z_{\rm gas}}=\pm%0.2f~{\rm dex}$' %scatter_Zgas[0],
              transform=axs[1,1].transAxes, color='gray')
axs[2,1].text(0.95,0.075,r'$\langle\sigma\rangle_{M_{\rm gas}}=\pm%0.2f~{\rm dex}$' %scatter_Mgas[0],
              transform=axs[2,1].transAxes,ha='right', color='gray')
axs[3,1].text(0.95,0.075,r'$\langle\sigma\rangle_{\rm SFR}=\pm%0.2f~{\rm dex}$' %scatter_sfr[0],
              transform=axs[3,1].transAxes,ha='right', color='gray')

xmin, xmax = axs[0,0].get_xlim()
for ax in axs[:,0]:
    ax.set_xlim(6.75, xmax)

ymin, ymax = axs[0,0].get_ylim()
axs[0,0].set_ylim(-0.75,ymax)

ymin, ymax = axs[1,0].get_ylim()
axs[1,0].set_ylim(6.75,ymax)

ymin, ymax = axs[2,0].get_ylim()
axs[2,0].set_ylim(7.6,ymax)

# for i in range(1):
axs[3,1].set_xlabel(r'$\log(%s)$' %var[1])

axs[0,1].set_ylabel(r'$\Delta \log(R_\star~[{\rm kpc}])$')
axs[1,1].set_ylabel(r'$\Delta Z_{\rm gas}~[{\rm dex}]$')
axs[2,1].set_ylabel(r'$\Delta M_{\rm gas}~[{\rm dex}]$')
axs[3,1].set_ylabel(r'$\Delta \log({\rm SFR}~[{\rm M}_\odot\,{\rm yr}^{-1}])$')

axs[0,0].set_ylabel(r'$\log(R_\star~[{\rm kpc}])$')
axs[1,0].set_ylabel(r'$\log({\rm O/H})+12~[{\rm dex}]$')
axs[2,0].set_ylabel(r'$M_{\rm gas}~[{\rm dex}]$')
axs[3,0].set_ylabel(r'$\log({\rm SFR}~[{\rm M}_\odot\,{\rm yr}^{-1}])$')

axs[3,0].set_xlabel(r'$\log(M_\star~[{\rm M}_\odot])$')

ymin, ymax = axs[3,1].get_ylim()
axs[3,1].set_ylim(-1.25,ymax)

for ax in axs[:,1].flatten():
    ax.axhline(0.0,color='gray',ls=':',alpha=0.5)

# for i in range(4):
    # axs[i,1].axvline(np.log10(3.6),color='gray',ls=':', alpha=0.5)
    # axs[i,1].axvline(np.log10(7.4),color='gray',ls=':', alpha=0.5)
    # axs[i,2].axvline(np.log10(0.1),color='gray',ls=':', alpha=0.5)

axs[0,0].text(0.05,0.85,r'$%s$' %var[1],transform=axs[0,0].transAxes, fontsize=18, bbox=dict(facecolor="white", edgecolor="none", pad=3.0))
axs[0,0].text(0.05,0.70,r'$({\rm SNe~Wind~Speed})$',
            transform=axs[0,0].transAxes, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=3.0))

axs[0,1].axvline(x=np.log10(7.4), ymin=0, ymax=0.15,color='darkgray',ls='-', alpha=1)
axs[0,1].axvline(x=np.log10(7.4), ymin=0.85, ymax=1,color='darkgray',ls='-', alpha=1)
axs[1,1].axvline(x=np.log10(7.4), ymin=0, ymax=0.15,color='darkgray',ls='-', alpha=1)
axs[1,1].axvline(x=np.log10(7.4), ymin=0.85, ymax=1,color='darkgray',ls='-', alpha=1)
axs[2,1].axvline(x=np.log10(7.4), ymin=0, ymax=0.15,color='darkgray',ls='-', alpha=1)
axs[2,1].axvline(x=np.log10(7.4), ymin=0.85, ymax=1,color='darkgray',ls='-', alpha=1)
axs[3,1].axvline(x=np.log10(7.4), ymin=0, ymax=0.15,color='darkgray',ls='-', alpha=1)
axs[3,1].axvline(x=np.log10(7.4), ymin=0.85, ymax=1,color='darkgray',ls='-', alpha=1)

axs[0,1].text(0.48,0.925,r'${\rm TNG~Fiducial}$',transform=axs[0,1].transAxes, fontsize=12, color='darkgray',va='top',ha='right')

custom_handles = [ Line2D([0], [0], linestyle='-', lw=2.5, color='white', label=r'$M_{\star}$') ]
custom_handles += [
    Line2D([0], [0], linestyle=ls[i], lw=2.5, color=masscolors[i], label=labels[i])
    for i in range(len(ls))
]

leg = axs[0,1].legend(
    handles=custom_handles, 
    # loc = 'upper right',
    bbox_to_anchor=(-0.22, 1.05), 
    frameon=False,
    labelspacing=0.1,
    fontsize=14
)

for n, text in enumerate( leg.texts ):
    if n == 0:
        text.set_color('k')
    else:
        text.set_color( masscolors[n-1] )

norm = mcolors.Normalize(vmin=0, vmax=1)
sm = plt.cm.ScalarMappable(cmap='cmr.rainforest', norm=norm)
sm.set_array([])  # Dummy array required for ScalarMappable

# 087->075
# 3. Create a custom axis in figure space for the colorbar [left, bottom, width, height]
cax = fig.add_axes([0.42, 0.085, 0.025, 0.7])  

# 4. Draw colorbar on the new axis
cbar = fig.colorbar(sm, cax=cax)

# 5. Customize the ticks and labels
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels([r'${\rm Low}$', r'${\rm Fiducial}$', r'${\rm High}$'])#,rotation=90)
# cbar.set_label(r'$\log(\bar{e}_w)$')


plt.tight_layout()
plt.subplots_adjust(hspace=0, wspace=0.75)
plt.savefig(f'./figs/FigureC2.pdf', bbox_inches='tight')
plt.close()