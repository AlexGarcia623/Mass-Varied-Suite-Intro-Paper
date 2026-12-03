import sys, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
import h5py
from tqdm import tqdm

import cmasher as cmr

import dreams_python
from dreams_python import emulation



plt.rcParams['text.usetex'] = True 
plt.rcParams['font.size'] = 14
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

with h5py.File('./data/single_target.hdf5') as f:
    halo_mass    = np.log10(f['GroupMass'][...]+1e5)
    stellar_mass = np.log10(f['SubhaloMassType4'][...]+1e3)
    bh_mass      = np.log10(f['SubhaloMassType5'][...]+1e3)
    gas_mass     = np.log10(f['SubhaloMassType0'][...]+1e3)
    sizes        = np.log10(f['SubhaloHalfmassRadType'][...]+1e-4)
    gas_metals   = f['SubhaloGasMetallicity'][...]+1e-5
    sfrs         = np.log10(f['SubhaloSFR'][...]+1e-4)

_labels_raw = np.column_stack([
    stellar_mass, bh_mass, gas_mass, sizes, gas_metals, sfrs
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

gas_metals = np.log10( gas_metals * 0.35/0.76 * 1/16 ) + 12

features = np.array([
    halo_mass   ,
    params[:, 1],
    params[:, 2],
    np.log10(params[:, 3]), ## sn1, sn2, and AGN are log spaced
    np.log10(params[:, 4]),
    np.log10(params[:, 5])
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

tng_snap  = 99
tng_hm    = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_hm.npy') + 1e5)
tng_sm    = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_sm.npy') + 1e3)
tng_bhm   = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_bhm.npy') + 1e3)
tng_gm    = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_gm.npy') + 1e3)
tng_rstar = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_rstar.npy') + 1e-4)
tng_Zgas  = np.load(f'./data/tng_snap{tng_snap:03d}_all_Zgas.npy') + 1e-5
tng_sfr   = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_sfr.npy') + 1e-4)

tng_Zgas = np.log10( tng_Zgas * 0.35/0.76 * 1/16 ) + 12

halo_mass_min = 9
halo_mass_max = 13
fid_omega_m   = 0.31
fid_sigma_8   = 0.8159
fid_sn1       = 3.6
fid_sn2       = 7.4
fid_agn       = 0.1 

tng_mask = (tng_hm > halo_mass_min) & (tng_hm < halo_mass_max) 

tng_raw = np.column_stack([
    tng_sm[tng_mask],tng_bhm[tng_mask],tng_gm[tng_mask],tng_rstar[tng_mask],tng_Zgas[tng_mask],tng_sfr[tng_mask]
])

n_samples = sum(tng_mask)
n_per_point = 100

print(f'N samples: {n_samples}')

np.random.seed(42)
sampled_indices = np.random.choice(len(tng_hm[tng_mask]), size=n_samples, replace=False)
sampled_hm = tng_hm[tng_mask][sampled_indices]
sampled_sm = tng_sm[tng_mask][np.isfinite(tng_hm[tng_mask])][sampled_indices]
sampled_bh = tng_bhm[tng_mask][np.isfinite(tng_hm[tng_mask])][sampled_indices]
sampled_gm = tng_gm[tng_mask][np.isfinite(tng_hm[tng_mask])][sampled_indices]
sampled_rs = tng_rstar[tng_mask][np.isfinite(tng_hm[tng_mask])][sampled_indices]
sampled_zg = tng_Zgas[tng_mask][np.isfinite(tng_hm[tng_mask])][sampled_indices]
sampled_sf = tng_sfr[tng_mask][np.isfinite(tng_hm[tng_mask])][sampled_indices]

all_sampled = np.array([
    sampled_sm,
    sampled_bh,
    sampled_gm,
    sampled_rs,
    sampled_zg,
    sampled_sf
])

context = np.column_stack([
    # np.random.uniform(np.min(tng_hm[tng_mask]), np.max(tng_hm[tng_mask]), size=(n_samples)),
    sampled_hm,
    np.full(n_samples, fid_omega_m),
    np.full(n_samples, fid_sigma_8),
    np.full(n_samples, np.log10(fid_sn1)),
    np.full(n_samples, np.log10(fid_sn2)),
    np.full(n_samples, np.log10(fid_agn)),
])


def get_samples(name):
    flow = emulation.emulator( ## feed in simulation parameters (features) and data (labels)
        features, labels,
        name
    ) 
    
    name = f'results_1_{name}.npy'
    posterior_draws = np.ascontiguousarray(np.load(name))
    return posterior_draws
    

def median(x, y, min_val=4):
    filter_infs = np.isfinite(y)# & (x > 0)
    
    x = x[filter_infs]
    y = y[filter_infs]
    
    dx = 0.2
    xs = np.arange(min_val, 13+dx, dx)
    ys      = np.zeros_like(xs)
    ys_lo   = np.zeros_like(xs)
    ys_hi   = np.zeros_like(xs)
    
    for index, xval in enumerate(xs):
        within_dx = (x > xval) & (x < xval + dx)
        if sum(within_dx) < 5:
            ys[index]    = np.nan
            ys_lo[index] = np.nan
            ys_hi[index] = np.nan
        else:
            ys[index]    = np.nanmedian(y[within_dx])
            ys_lo[index] = np.nanpercentile(y[within_dx], 16)
            ys_hi[index] = np.nanpercentile(y[within_dx], 84)
    
    return xs, ys, ys_lo, ys_hi
    

fig, axs = plt.subplots(3, 2, figsize=(6,8))
axs = axs.flatten()

colors = ['k']
colors += list(cmr.take_cmap_colors('cmr.torch', 3, cmap_range=(0.25, 0.75), return_fmt='hex'))

names = ['subfind_single_2','floor_middle','floor_low','floor_crazy']
plt_labels = [r'${\rm Floor~I~(Fiducial)}$', r'${\rm Floor~II}$', r'${\rm Floor~III}$',r'${\rm Floor~IV}$']
min_vals = [4, 4, 4, 4]

aleatoric = []
epistemic_save = []

for i, name in enumerate(names):
    # print(name)
    np.random.seed(789 + i)

    sample = get_samples(name)
    
    n_points = sample.shape[1]
    chosen = np.random.randint(0, n_per_point, size=n_points)
    data_emulated = sample[chosen, np.arange(n_points)]
    
    data_emulated[:, [0, 2]] = data_emulated[:, [2, 0]]

    low = data_emulated[:,3] < -3
    print(name)

    ## SMHM
    x = sampled_hm
    y = data_emulated[:, 0]

    bhm_x, bhm_y, bhm_lo, bhm_hi = median( x, y )
    axs[0].plot(bhm_x, bhm_y, color=colors[i],lw=4,label=plt_labels[i])
    
    ## Mgas Mstar
    x = data_emulated[:, 0]
    y = data_emulated[:, 2]

    bhm_x, bhm_y, bhm_lo, bhm_hi = median( x, y, min_val=min_vals[i] )
    axs[1].plot(bhm_x, bhm_y, color=colors[i],lw=4)
    
    ## Size Mstar
    x = data_emulated[:, 0]
    y = data_emulated[:, 3]

    bhm_x, bhm_y, bhm_lo, bhm_hi = median( x, y, min_val=min_vals[i] )
    axs[2].plot(bhm_x, bhm_y, color=colors[i],lw=4)

    epistemic_save.append( bhm_y )
    
    ## MZR
    x = data_emulated[:, 0]
    y = data_emulated[:, 4]

    bhm_x, bhm_y, bhm_lo, bhm_hi = median( x, y, min_val=min_vals[i] )
    axs[3].plot(bhm_x, bhm_y, color=colors[i],lw=4)
    
    ## SFMS
    x = data_emulated[:, 0]
    y = data_emulated[:, 5]

    bhm_x, bhm_y, bhm_lo, bhm_hi = median( x, y, min_val=min_vals[i] )
    axs[4].plot(bhm_x, bhm_y, color=colors[i],lw=4)

    # break

epistemic_save = np.array(epistemic_save)
vals = ( np.nanpercentile(epistemic_save, 84, axis=0) - np.nanpercentile(epistemic_save, 16, axis=0) ) / 2
print(vals)
epistemic = np.nanmean( vals[5:] )
print(vals[5:])

print(epistemic)

axs[0].set_xlabel(r'$\log(M_{\rm Halo}~[{\rm M_\odot}])$')
for i in range(1,5):
    axs[i].set_xlabel(r'$\log(M_{\star}~[{\rm M_\odot}])$')

axs[0].set_ylabel(r'$\log(M_{\star}~[{\rm M_\odot}])$')
axs[1].set_ylabel(r'$\log(M_{\rm gas}~[{\rm M_\odot}])$')
axs[2].set_ylabel(r'$\log(R_\star~[{\rm kpc}])$')
axs[3].set_ylabel(r'$\log({\rm O/H})+12~[{\rm dex}]$')
axs[4].set_ylabel(r'$\log({\rm SFR}~[{\rm M}_\odot\,{\rm yr}^{-1}])$')

handles, labels = axs[0].get_legend_handles_labels()
leg=axs[-1].legend(handles, labels, frameon=False)

for n, text in enumerate(leg.texts):
    text.set_color(colors[n])

axs[-1].axis('off')

ymin, ymax = axs[0].get_ylim()
axs[0].set_ylim(4,ymax)

ymin, ymax = axs[1].get_ylim()
axs[1].set_ylim(5,12.4)

ymin, ymax = axs[2].get_ylim()
axs[2].set_ylim(-1.75,1.9)

ymin, ymax = axs[3].get_ylim()
axs[3].set_ylim( np.log10(1e-5*0.35/0.76 * 1.00/16.00) + 12 ,9.6)

ymin, ymax = axs[4].get_ylim()
axs[4].set_ylim( -4.1 ,1.8)

plt.tight_layout()
plt.savefig('./figs/FigureB3.pdf',bbox_inches='tight')
plt.close()