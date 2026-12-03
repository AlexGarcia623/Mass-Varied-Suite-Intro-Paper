import h5py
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


mass_floor   = 10**-3
size_floor   = 10**-4
metal_floor  = 10**-5
contam_floor = 10**-5


mvs = dreams_python.DREAMS('/standard/DREAMS',suite='varied_mass',DM_type='CDM',sobol_number=6)
params, header = mvs.read_param_file('TNG_SB6.txt')

with h5py.File('./data/single_target.hdf5') as f:
    halo_mass    = np.log10(f['GroupMass'][...]+1e5)
    stellar_mass = np.log10(f['SubhaloMassType4'][...]+mass_floor)
    bh_mass      = np.log10(f['SubhaloMassType5'][...]+mass_floor)
    gas_mass     = np.log10(f['SubhaloMassType0'][...]+mass_floor)
    sizes        = np.log10(f['SubhaloHalfmassRadType'][...]+size_floor)
    gas_metals   = f['SubhaloGasMetallicity'][...]+metal_floor
    sfrs         = np.log10(f['SubhaloSFR'][...]+size_floor)
    contam       = np.log10(f['DM_Contamination'][...]+contam_floor)

_labels_raw = np.column_stack([
    stellar_mass, bh_mass, gas_mass, sizes, gas_metals, sfrs
])
_finite_mask = np.all(~np.isnan(_labels_raw), axis=1)
n_bad = (~_finite_mask).sum()
if n_bad > 0:
    print(f"Dropping {n_bad}/{len(_finite_mask)} simulations with NaN/inf values.")
print(_finite_mask)

contam       = contam[_finite_mask]
halo_mass    = halo_mass[_finite_mask]
stellar_mass = stellar_mass[_finite_mask]
bh_mass      = bh_mass[_finite_mask]
gas_mass     = gas_mass[_finite_mask]
sizes        = sizes[_finite_mask]
gas_metals   = gas_metals[_finite_mask]
sfrs         = sfrs[_finite_mask]
params       = params[_finite_mask]  ## keep params in sync!!

gas_metals = np.log10( gas_metals * 0.35/0.76 * 1/16 ) + 12

features = np.array([
    halo_mass   ,
    params[:, 1],
    params[:, 2],
    np.log10(params[:, 3]), ## sn1, sn2, and AGN are log spaced
    np.log10(params[:, 4]),
    np.log10(params[:, 5]),
    contam
]).T
labels = np.column_stack([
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


fig, all_axs = plt.subplots(6, 2, figsize=(10, 9), gridspec_kw={'height_ratios':[1, 0.33, 1, 1, 1, 1]})#, sharex='col')

all_axs[1,0].axis('off')
all_axs[1,1].axis('off')

axs = all_axs[2:, :]

def median(x, y, xmax=None):
    if not xmax:
        xmax = np.nanmax(x)
    filter_infs = np.isfinite(y) & (x > 0)
    
    x = x[filter_infs]
    y = y[filter_infs]
    
    dx = 0.1
    xs = np.arange(np.nanmin(x), xmax, dx)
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

sn1_smhm_x = []
sn1_smhm_y = []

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
n_per_point = 10

sn1 = np.log10(np.linspace(10**(-4.5),0.05,31))
sn2 = np.log10(np.linspace(10**(-4.5),0.05,31))
agn = np.log10(np.linspace(10**(-4.5),0.05,31))

print(sn1)


colors = cmr.take_cmap_colors('cmr.ember', len(sn1), cmap_range=(0.1, 0.9), return_fmt='hex')

print(f'Generating {n_samples*n_per_point:,} samples ({n_samples:,} total with {n_per_point:,} redundancy)')
batch_size = n_samples // 5

for jjj in range(1):
    ranges = [sn1, sn2, agn]
    var = [r'{\rm Contamination}', r'\kappa_w', r'\epsilon_{f,\,{\rm high}}']
    names = ['contam','sn2','agn']
    print(var[jjj])

    for index, mult in enumerate(ranges[jjj]):
        print(f'\t{index+1}/{len(ranges[jjj])}...')

        np.random.seed(67000 + jjj * 100 + index)

        # Determine variable multipliers for context matrix
        sn1_val = np.log10(fid_sn1)
        sn2_val = np.log10(fid_sn2)
        agn_val = np.log10(fid_agn)

        sampled_indices = np.random.choice(len(tng_hm[tng_mask]), size=n_samples, replace=False)
        sampled_hm = tng_hm[tng_mask][sampled_indices]
        
        context = np.column_stack([
            sampled_hm,
            np.full(n_samples, fid_omega_m),
            np.full(n_samples, fid_sigma_8),
            np.full(n_samples, sn1_val),
            np.full(n_samples, sn2_val),
            np.full(n_samples, agn_val),
            np.full(n_samples, mult)
        ])
        if os.path.exists(f'./data/appendix_contam/{names[jjj]}_{index}.npy'):
            ensemble_mean = np.load(f'./data/appendix_contam/{names[jjj]}_{index}.npy')
        else:
            flow = emulation.emulator(features, labels, f'contamination_feature')
            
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
            # n_points = posterior_draws.shape[1]
            # chosen = np.random.randint(0, n_per_point, size=n_points)
            ensemble_mean = posterior_draws#[chosen, np.arange(n_points)]
            
            np.save(f'./data/appendix_contam/{names[jjj]}_{index}.npy', ensemble_mean)

        n_draws, n_pts, n_feat = ensemble_mean.shape
        ensemble_mean = ensemble_mean.reshape(-1, n_feat)
        
        sampled_hm = np.tile(sampled_hm, n_draws)
        
        smhm_x, smhm_y, smhm_lo, smhm_hi = median( sampled_hm, ensemble_mean[:, 2] )

        all_axs[0, jjj].plot( smhm_x, smhm_y, color=colors[index], linestyle='-', lw=2.5 )
        
        size_mass_x, size_mass_y, size_mass_lo, size_mass_hi = median( ensemble_mean[:, 2], ensemble_mean[:, 3], xmax=11.45 )
        mzr_x, mzr_y, mzr_lo, mzr_hi = median( ensemble_mean[:, 2], ensemble_mean[:, 4], xmax=11.45 )
        fgas_hm_x, fgas_hm_y, fgas_hm_lo, fgas_hm_hi = median( ensemble_mean[:,2], ensemble_mean[:, 0], xmax=11.45 )
        sfms_x, sfms_y, sfms_lo, sfms_hi = median( ensemble_mean[:, 2], ensemble_mean[:, 5], xmax=11.45 )

        axs[0,jjj].plot( size_mass_x, size_mass_y, color=colors[index], linestyle='-', lw=2.5 )
        axs[1,jjj].plot( mzr_x, mzr_y, color=colors[index], linestyle='-', lw=2.5 )
        axs[2,jjj].plot( fgas_hm_x, fgas_hm_y, color=colors[index], linestyle='-', lw=2.5 )
        axs[3,jjj].plot( sfms_x, sfms_y, color=colors[index], linestyle='-', lw=2.5 )
        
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
            sn1_smhm_x.append(smhm_x)
            sn1_smhm_y.append(smhm_y)
            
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

hmvalues = [9.5, 10.5, 11.5, 12.5]
hmlabels = [r'$10^{%0.1f}~{\rm M}_\odot$' %m for m in mvalues]
hmasscolors = cmr.take_cmap_colors('cmr.lavender', len(mvalues), cmap_range=(0.2, 0.8), return_fmt='hex')


def get_mstar_at_val(all_x, all_y, x_val):
    y_vals = []
    for i, xs in enumerate(all_x):
        ys = all_y[i]

        index = np.nanargmin(np.abs( xs - x_val ))

        y_vals.append(ys[index])

    return np.array(y_vals)

for i, m in enumerate(hmvalues):
    print(f'\tMhalo = 10^{m:0.1f}')
    
    sm_sn1 = get_mstar_at_val( sn1_smhm_x, sn1_smhm_y, m )
    sm_sn1 -= sm_sn1[0]

    all_axs[0,1].plot( 10**sn1, sm_sn1, ls=ls[i], color=hmasscolors[i], lw=2.5 )
    
for i, m in enumerate(mvalues):
    print(f'\tMstar = 10^{m:0.1f}...')

    size_sn1 = get_mstar_at_val( sn1_size_mass_x, sn1_size_mass_y, m )

    size_sn1 -= size_sn1[0]

    axs[0,1].plot( 10**sn1, size_sn1, ls=ls[i], color=masscolors[i], lw=2.5 )

    metal_sn1 = get_mstar_at_val( sn1_mass_metallicity_x, sn1_mass_metallicity_y, m )

    metal_sn1 -= metal_sn1[0]

    axs[1,1].plot( 10**sn1, metal_sn1, ls=ls[i], color=masscolors[i], lw=2.5 )

    gas_sn1 = get_mstar_at_val( sn1_gas_mass_x, sn1_gas_mass_y, m )

    gas_sn1 -= gas_sn1[0]

    axs[2,1].plot( 10**sn1, gas_sn1, ls=ls[i], color=masscolors[i], lw=2.5 )

    sfr_sn1 = get_mstar_at_val( sn1_sfr_x, sn1_sfr_y, m )

    sfr_sn1 -= sfr_sn1[0]

    axs[3,1].plot( 10**sn1, sfr_sn1, ls=ls[i], color=masscolors[i], lw=2.5 )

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
axs[3,1].set_xlabel(r'${\rm Contamination~Fraction}$')

all_axs[0,1].set_ylabel(r'$\Delta M_{\star}~[{\rm M}_\odot]$')
axs[0,1].set_ylabel(r'$\Delta \log(R_\star~[{\rm kpc}])$')
axs[1,1].set_ylabel(r'$\Delta Z_{\rm gas}~[{\rm dex}]$')
axs[2,1].set_ylabel(r'$\Delta M_{\rm gas}~[{\rm dex}]$')
axs[3,1].set_ylabel(r'$\Delta \log({\rm SFR}~[{\rm M}_\odot\,{\rm yr}^{-1}])$')

axs[0,0].set_ylabel(r'$\log(R_\star~[{\rm kpc}])$')
axs[1,0].set_ylabel(r'$\log({\rm O/H})+12~[{\rm dex}]$')
axs[2,0].set_ylabel(r'$M_{\rm gas}~[{\rm dex}]$')
axs[3,0].set_ylabel(r'$\log({\rm SFR}~[{\rm M}_\odot\,{\rm yr}^{-1}])$')

axs[3,0].set_xlabel(r'$\log(M_\star~[{\rm M}_\odot])$')

left_col = [all_axs[0,1], axs[0,1], axs[1,1], axs[2,1], axs[3,1]]
fig.align_ylabels(left_col)

for ax in axs[:,1].flatten():
    ax.axhline(0.0,color='gray',ls=':',alpha=0.5)

    ax.set_ylim(-0.31, 0.31)
    
all_axs[0,1].axhline(0.0,color='gray',ls=':',alpha=0.5)
all_axs[0,1].set_ylim(-0.31, 0.31)

all_axs[0,0].set_xlabel(r'$\log(M_{\rm Halo}~[{\rm M}_\odot])$')
all_axs[0,0].set_ylabel(r'$\log(M_{\star}~[{\rm M}_\odot])$')

norm = mcolors.Normalize(vmin=10**-5, vmax=0.05)
sm = plt.cm.ScalarMappable(cmap='cmr.ember', norm=norm)
sm.set_array([])

cax = fig.add_axes([0.42, 0.075, 0.025, 0.85])  

cbar = fig.colorbar(sm, cax=cax)

cbar.set_label(r'${\rm Contamination~Fraction}$')


plt.tight_layout()
plt.subplots_adjust(hspace=0, wspace=0.75)
plt.savefig(f'./figs/FigureA4.pdf', bbox_inches='tight')
plt.close()