import h5py
import sys, os
import numpy as np
from tqdm import tqdm

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors

import cmasher as cmr

import dreams_python
from dreams_python import emulation


plt.rcParams['text.usetex'] = True 
plt.rcParams['font.size'] = 15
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


name = 'contamination_feature'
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

tng_hm    = np.log10(np.load('./data/tng_all_hm.npy') + 1e5)

halo_mass_min = 9
halo_mass_max = 13
fid_omega_m   = 0.31
fid_sigma_8   = 0.8159
fid_sn1       = 3.6
fid_sn2       = 7.4
fid_agn       = 0.1

tng_mask = (tng_hm > halo_mass_min) & (tng_hm < halo_mass_max)

fig, axs = plt.subplots(3, 2, figsize=(9.5, 8))
axs[1, 0].sharex(axs[0, 0])
axs[2, 0].sharex(axs[0, 0])

axs[1, 1].sharey(axs[0, 1])
axs[2, 1].sharey(axs[0, 1])

axs = axs.flatten()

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

sn1_lines_x = []
sn2_lines_x = []
agn_lines_x = []

sn1_lines_y = []
sn2_lines_y = []
agn_lines_y = []

avg_scatter_fid = []

n_samples = sum(tng_mask)
n_per_point = 100
colors = cmr.take_cmap_colors('cmr.rainforest', 31, cmap_range=(0.1, 0.9), return_fmt='hex')

sn1 = np.logspace(np.log10(0.25),np.log10(4.0),31)
sn2 = np.logspace(np.log10(0.5) ,np.log10(2.0),31)
agn = np.logspace(np.log10(0.25),np.log10(4.0),31)

print(f'Generating {n_samples*n_per_point:,} samples ({n_samples:,} total with {n_per_point:,} redundancy)')
batch_size = n_samples // 5

for jjj in range(3):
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
            np.full(n_samples, -5)
        ])
        if os.path.exists(f'./emulator/precomputed/{names[jjj]}_{index}.npy'):
            ensemble_mean = np.load(f'./emulator/precomupted/{names[jjj]}_{index}.npy')
        else:
            # name = 'subfind_single_2'
            flow = emulation.emulator(features, labels, name)
            
        
            posterior_draws_list = []
            for i in range(0, n_samples, batch_size):
                print(f'\t\tBatch {i}')
                context_batch = context[i : i + batch_size]
                
                draws_batch = flow.make_prediction(context_batch, n_samples=n_per_point)
                posterior_draws_list.append(draws_batch)
                
            posterior_draws = np.concatenate(posterior_draws_list, axis=1)
        
            n_points = posterior_draws.shape[1]
            chosen = np.random.randint(0, n_per_point, size=n_points)
            ensemble_mean = posterior_draws[chosen, np.arange(n_points)]
    
            np.save(f'./emulator/precomputed/{names[jjj]}_{index}.npy', ensemble_mean)

        smhm_x, smhm_y, smhm_lo, smhm_hi = median(context[:, 0], ensemble_mean[:, 2])
        axs[2*jjj].plot(smhm_x, smhm_y, color=colors[index], linestyle='-', lw=2.5)
        
        if index == 15:
            scatter_per_bin = (smhm_hi - smhm_lo) / 2.0
            avg_scatter = np.nanmedian(scatter_per_bin)
            avg_scatter = 0.53 ## dex
            avg_scatter_fid.append(avg_scatter)
            
        
        if jjj == 0:
            sn1_lines_x.append(smhm_x)
            sn1_lines_y.append(smhm_y)
        elif jjj == 1:
            sn2_lines_x.append(smhm_x)
            sn2_lines_y.append(smhm_y)
        else:
            agn_lines_x.append(smhm_x)
            agn_lines_y.append(smhm_y)
    print()

print('Done with emulating...\n')

print(np.array(avg_scatter_fid))

mvalues = [9.5, 10.5, 11.5, 12.5]
ls = ['-','-.','--',':']
labels = [r'$10^{9.5}~{\rm M}_\odot$',r'$10^{10.5}~{\rm M}_\odot$', r'$10^{11.5}~{\rm M}_\odot$',r'$10^{12.5}~{\rm M}_\odot$']
masscolors = cmr.take_cmap_colors('cmr.lavender', len(mvalues), cmap_range=(0.2, 0.8), return_fmt='hex')

def get_mstar_at_val(all_x, all_y, x_val):
    y_vals = []
    for i, xs in enumerate(all_x):
        ys = all_y[i]

        index = np.nanargmin(np.abs( xs - x_val ))

        y_vals.append(ys[index])

    return np.array(y_vals)


for i, m in enumerate(mvalues):

    mstar_sn1 = get_mstar_at_val( sn1_lines_x, sn1_lines_y, m )
    mstar_sn2 = get_mstar_at_val( sn2_lines_x, sn2_lines_y, m )
    mstar_agn = get_mstar_at_val( agn_lines_x, agn_lines_y, m )

    mstar_sn1 -= mstar_sn1[15]
    mstar_sn2 -= mstar_sn2[15]
    mstar_agn -= mstar_agn[15]

    axs[1].plot( np.log10(sn1*fid_sn1), mstar_sn1, ls=ls[i], color=masscolors[i], lw=2.5 )
    axs[3].plot( np.log10(sn2*fid_sn2), mstar_sn2, ls=ls[i], color=masscolors[i], lw=2.5 )
    axs[5].plot( np.log10(agn*fid_agn), mstar_agn, ls=ls[i], color=masscolors[i], lw=2.5 )

    axs[1].axhspan( -avg_scatter_fid[0], avg_scatter_fid[0], color='gray', alpha=0.1, zorder=-1 )
    axs[3].axhspan( -avg_scatter_fid[0], avg_scatter_fid[0], color='gray', alpha=0.1, zorder=-1 )
    axs[5].axhspan( -avg_scatter_fid[0], avg_scatter_fid[0], color='gray', alpha=0.1, zorder=-1 )

for ax in [axs[0],axs[2],axs[4]]:
    ax.set_ylabel(r'$\log(M_\star~[{\rm M}_\odot])$')
axs[4].set_xlabel(r'$\log(M_{\rm Halo}~[{\rm M}_\odot])$')
for ax in [axs[3]]:
    ax.set_ylabel(r'$\Delta \log(M_\star) = \log(M_\star)-\log(M_{\star})_{\rm TNG,\,fiducial}~[{\rm dex}]$')

axs[1].text(-0.025,-0.60,r'$\langle\sigma\rangle=\pm%0.2f~{\rm dex}$' %avg_scatter_fid[0],
            ha='left',va='top', color='gray')

axs[1].axhline(0.0,color='gray',ls=':', alpha=0.5)
axs[3].axhline(0.0,color='gray',ls=':', alpha=0.5)
axs[5].axhline(0.0,color='gray',ls=':', alpha=0.5)

ymin, ymax = axs[1].get_ylim()

axs[1].axvline(x=np.log10(3.6), ymin=0, ymax=0.15,color='darkgray',ls='-', alpha=1)
axs[1].axvline(x=np.log10(3.6), ymin=0.85, ymax=1,color='darkgray',ls='-', alpha=1)
axs[3].axvline(x=np.log10(7.4), ymin=0, ymax=0.15,color='darkgray',ls='-', alpha=1)
axs[3].axvline(x=np.log10(7.4), ymin=0.85, ymax=1,color='darkgray',ls='-', alpha=1)
axs[5].axvline(x=np.log10(0.1), ymin=0, ymax=0.15,color='darkgray',ls='-', alpha=1)
axs[5].axvline(x=np.log10(0.1), ymin=0.85, ymax=1,color='darkgray',ls='-', alpha=1)


axs[1].text(0.52,0.925,r'${\rm TNG~Fiducial}$',transform=axs[1].transAxes, fontsize=12, color='darkgray',va='top')

axs[1].set_ylim(ymin, ymax)

axs[1].set_xlabel(r'$\log(%s)$' %var[0])
axs[3].set_xlabel(r'$\log(%s)$' %var[1])
axs[5].set_xlabel(r'$\log(%s)$' %var[2])

axs[0].text(0.05,0.85,r'$%s$' %var[0],transform=axs[0].transAxes, fontsize=18, bbox=dict(facecolor="white", edgecolor="none", pad=3.0))
axs[0].text(0.05,0.75,r'$({\rm SNe~Wind~Energy})$',
            transform=axs[0].transAxes, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=3.0))

axs[2].text(0.05,0.85,r'$%s$' %var[1],transform=axs[2].transAxes, fontsize=18, bbox=dict(facecolor="white", edgecolor="none", pad=3.0))
axs[2].text(0.05,0.75,r'$({\rm SNe~Wind~Speed})$',
            transform=axs[2].transAxes, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=3.0))

axs[4].text(0.05,0.85,r'$%s$' %var[2],transform=axs[4].transAxes, fontsize=18, bbox=dict(facecolor="white", edgecolor="none", pad=3.0))
axs[4].text(0.05,0.725,r'$({\rm Thermal~AGN})$',
            transform=axs[4].transAxes, fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=3.0))

norm = mcolors.Normalize(vmin=0, vmax=1)
sm = plt.cm.ScalarMappable(cmap='cmr.rainforest', norm=norm)
sm.set_array([])

cax = fig.add_axes([0.42, 0.125, 0.025, 0.8])  

cbar = fig.colorbar(sm, cax=cax)

cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels([r'${\rm Min}$', r'${\rm Fiducial}$', r'${\rm Max}$'])

cbar.ax.tick_params(axis='y', rotation=270, pad=12)
for label in cbar.ax.get_yticklabels():
    label.set_ha('center')
    label.set_va('center')

ymin,ymax = axs[2].get_ylim()
axs[0].set_ylim(ymin, ymax)

plt.tight_layout()
plt.subplots_adjust(wspace=0.7,hspace=0.2)
plt.savefig(f'./figs/Figure5.pdf', bbox_inches='tight')
plt.close()