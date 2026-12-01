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

tng_snap  = 99
tng_hm    = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_hm.npy') + 1e5)
tng_sm    = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_sm.npy') + mass_floor)
tng_bhm   = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_bhm.npy')+ mass_floor)
tng_gm    = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_gm.npy') + mass_floor)
tng_rstar = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_rstar.npy') + size_floor)
tng_Zgas  = np.load(f'./data/tng_snap{tng_snap:03d}_all_Zgas.npy') + metal_floor
tng_sfr   = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_sfr.npy') + size_floor)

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
    np.full(n_samples, -5)
])


flow = emulation.emulator( ## feed in simulation parameters (features) and data (labels)
    features, labels,
    name
) 

name = f'./emulator/precomputed/results_1_{name}_-5.npy'
print(name, os.path.exists(name))

if os.path.exists(name):
    posterior_draws = np.ascontiguousarray(np.load(name))
else:
    batch_size = n_samples // 20
    posterior_draws_list = []
    
    for i in tqdm(range(0, n_samples, batch_size)):
        print(f'Batch {i}')
        context_batch = context[i : i + batch_size]
        
        # Run prediction on half the dataset at a time
        draws_batch = flow.make_prediction(context_batch, n_samples=n_per_point)
        posterior_draws_list.append(draws_batch)
    
    posterior_draws = np.ascontiguousarray(np.concatenate(posterior_draws_list, axis=1))
    
    np.save(name,posterior_draws)

n_points = posterior_draws.shape[1]
chosen = np.random.randint(0, n_per_point, size=n_points)
data_emulated = posterior_draws[chosen, np.arange(n_points)]

data_emulated[:, [0, 2]] = data_emulated[:, [2, 0]] ## emulator was trained with gas and stellar mass swapped

def median(x, y, min_val=4):
    filter_infs = np.isfinite(y) & (x > 0)
    
    x = x[filter_infs]
    y = y[filter_infs]
    
    dx = 0.2
    xs = np.arange(4.5, 13+dx, dx)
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
    

fig, axs = plt.subplots(5,2,figsize=(10,8),gridspec_kw={'height_ratios':[1,0.4,0.25,1,0.4]})
all_axs = axs.flatten()
axs = [ all_axs[0], all_axs[1], all_axs[6], all_axs[7] ]
axs_small = [ all_axs[2], all_axs[3], all_axs[8], all_axs[9] ]

blanks = [ all_axs[4], all_axs[5]]

colors = cmr.take_cmap_colors('cmr.torch', 2, cmap_range=(0.25, 0.75), return_fmt='hex')

for which_plot in range(5):
    if which_plot == 1:
        continue

    if which_plot > 1:
        x_raw = all_sampled[0]
        x_emu = data_emulated[:, 0]
        
        ax = axs[which_plot-1]
        ax_small = axs_small[which_plot-1]
    else:
        x_raw = sampled_hm
        x_emu = sampled_hm

        ax = axs[which_plot]
        ax_small = axs_small[which_plot]
    
    y_raw = all_sampled[which_plot]
    
    y_emu = data_emulated[:, which_plot]
    
    counts, xedges, yedges = np.histogram2d(x_emu, y_emu, bins=25)
    xcenters = (xedges[:-1] + xedges[1:]) / 2
    ycenters = (yedges[:-1] + yedges[1:]) / 2
    
    H = counts.T
    max_counts = np.max(H)
    
    counts, xedges, yedges = np.histogram2d(x_raw, y_raw, bins=25)
    xcenters = (xedges[:-1] + xedges[1:]) / 2
    ycenters = (yedges[:-1] + yedges[1:]) / 2
    
    H = counts.T
    max_counts = np.max(H)

    dcolor = 'firebrick'
    bhm_x, bhm_y, bhm_lo, bhm_hi = median(x_emu, y_emu)
    ax.plot(bhm_x, bhm_y, color=dcolor, lw=4)
    ax.fill_between(bhm_x, bhm_lo, bhm_hi, color=dcolor, alpha=0.33)
    
    dreams_x = bhm_x
    dreams_y = bhm_y
    dreams_lo = bhm_lo
    dreams_hi = bhm_hi
    dreams_scatter = (bhm_hi - bhm_lo) / 2
    
    bhm_x, bhm_y, bhm_lo, bhm_hi = median(x_raw, y_raw)
    ax.plot(bhm_x, bhm_y, color='k', ls='-', lw=4, zorder=-1)
    ax.fill_between(bhm_x, bhm_lo, bhm_hi, color='gray', zorder=-2, alpha=0.5)
    
    tng_x = bhm_x
    tng_y = bhm_y
    tng_scatter = (bhm_hi - bhm_lo) / 2
    
    ratio = dreams_y - tng_y
    ax_small.plot(dreams_x, ratio, color='firebrick', lw=4)

    ratio = tng_y - tng_y
    ax_small.plot(dreams_x, ratio, color='k', lw=4, zorder=-1)
    
    ax_small.set_ylim(-0.74, 0.74)
    ax_small.set_ylabel(r'$\Delta~[{\rm dex}]$')
    
    if which_plot == 0:
        xmin, xmax = ax.get_xlim()
        ax.plot([12, xmax], [4.75, 4.75], color='darkgray', linewidth=1, ls='--')
        ax.plot([12, xmax], [5.75, 5.75], color='darkgray', linewidth=1, ls='--')
        ax.plot([12, xmax], [6.75, 6.75], color='darkgray', linewidth=1, ls='--')
        ax.plot([12, xmax], [8.00, 8.00], color='darkgray', linewidth=1, ls='--', zorder=-1)
        ax.text(12.0,4.8,r'$N_\star\!=\!{\mathcal O}(1)$'  , va='bottom', color='gray', fontsize=9)
        ax.text(12.0,5.8,r'$N_\star\!=\!{\mathcal O}(10)$' , va='bottom', color='gray', fontsize=9)
        ax.text(12.0,6.8,r'$N_\star\!=\!{\mathcal O}(100)$', va='bottom', color='gray', fontsize=9)
        ax.text(11.6,8.05,r'${\rm Numerical~Heating}$', va='bottom', color='gray', fontsize=9)
        ax.set_xlim(xmin, xmax)
    else:
        xmin, xmax = ax.get_xlim()
        width = xmax - xmin
        loc1 = (4.75 - xmin) / width
        loc2 = (5.75 - xmin) / width
        loc3 = (6.75 - xmin) / width
        loc4 = (7.95 - xmin) / width
        
        ax.plot([loc1, loc1], [1.0, 0.75], color='darkgray', linewidth=1, ls='--', transform=ax.transAxes)
        ax.plot([loc2, loc2], [1.0, 0.75], color='darkgray', linewidth=1, ls='--', transform=ax.transAxes)
        ax.plot([loc3, loc3], [1.0, 0.75], color='darkgray', linewidth=1, ls='--', transform=ax.transAxes)
        ax.plot([loc4, loc4], [1.0, 0.75], color='darkgray', linewidth=1, ls='--', transform=ax.transAxes, zorder=-1)

        ax.text(loc1+0.01,0.95,r'$N_\star\!=\!{\mathcal O}(1)$'  , color='gray', va='top', fontsize=7, rotation=90, transform=ax.transAxes)
        ax.text(loc2+0.01,0.95,r'$N_\star\!=\!{\mathcal O}(10)$' , color='gray', va='top', fontsize=7, rotation=90, transform=ax.transAxes)
        ax.text(loc3+0.01,0.95,r'$N_\star\!=\!{\mathcal O}(100)$', color='gray', va='top', fontsize=7, rotation=90, transform=ax.transAxes)
        ax.text(loc4+0.01,0.95,r'${\rm Numerical}$', color='gray', va='top', fontsize=7, rotation=90, transform=ax.transAxes)
        ax.text(loc4+0.04,0.95,r'${\rm Heating}$', color='gray', va='top', fontsize=7, rotation=90, transform=ax.transAxes)


axs[0].set_ylabel(r'$\log(M_\star~[{\rm M}_\odot])$')
axs_small[0].set_xlabel(r'$\log(M_{\rm Halo}~[{\rm M}_\odot])$')

axs[1].set_ylabel(r'$\log(M_{\rm gas}~[{\rm M}_\odot])$')
axs_small[1].set_xlabel(r'$\log(M_\star~[{\rm M}_\odot])$')

axs[2].set_ylabel(r'$\log(R_\star~[{\rm kpc}])$')
axs_small[2].set_xlabel(r'$\log(M_\star~[{\rm M}_\odot])$')

axs[3].set_ylabel(r'$\log({\rm O/H})+12~[{\rm dex}]$')
axs_small[3].set_xlabel(r'$\log(M_\star~[{\rm M}_\odot])$')

for i in range(1,4):
    xmin,xmax = axs[i].get_xlim()

    xmin = 4.25
    if i == 4:
        xmin = 5.8
    axs[i].set_xlim(xmin,xmax)
    axs_small[i].set_xlim(xmin, xmax)

ymin, ymax = axs[0].get_ylim()
axs[0].set_ylim(4.25,ymax)

ymin, ymax = axs[1].get_ylim()
axs[1].set_ylim(4.25,12.4)

ymin, ymax = axs[2].get_ylim()
axs[2].set_ylim(-0.4,1.25)

axs[2].axhline( np.log10(0.290 * 2.8), color='k', linewidth=1, ls='--', zorder=-1)
axs[2].text(9.5,-0.08,r'$2.8\times\epsilon_{\rm soft,\,TNG50}$', va='bottom', color='k', fontsize=9)

axs[2].axhline( np.log10(0.183/0.6909 * 2.8), color='firebrick', linewidth=1, ls='--', zorder=-1, alpha=0.5 )
axs[2].text(9.5,-0.15,r'$2.8\times\epsilon_{\rm soft,\,DREAMS}$', va='top', color='firebrick', fontsize=9)

axs[2].annotate(
    "",
    xy=(0.15, 0.55),
    xytext=(0.5, 0.55),
    xycoords="axes fraction",
    arrowprops=dict(
        arrowstyle="->",
        lw=3,
        color="darkgray",
    ),
)
axs[2].text(0.35,0.6,r'${\rm Numerical~Heating}$', color='gray', ha='center', fontsize=9, transform=axs[2].transAxes)

ymin, ymax = axs[3].get_ylim()
axs[3].set_ylim( np.log10(1e-5*0.35/0.76 * 1.00/16.00) + 12 ,9.6)

for ax in blanks:
    ax.axis('off')

ls = ['-','-']
lw = [2.5,2.5]
masscolors = [dcolor,'black']
labels = [r'${\rm DREAMS~(Emulated)}$', r'${\rm TNG50}$']


custom_handles = [
    Line2D([0], [0], linestyle=ls[i], lw=lw[i], color=masscolors[i], label=labels[i])
    for i in range(len(ls))
]

leg = all_axs[0].legend(
    handles=custom_handles, 
    loc = 'upper left',
    frameon=False,
    labelspacing=0.01
)

for index, text in enumerate(leg.get_texts()):
    text.set_color(masscolors[index])

left_col = [axs[0], axs_small[0], axs[2], axs_small[2]]
right_col = [axs[1], axs_small[1], axs[3], axs_small[3]]
fig.align_ylabels(left_col)
fig.align_ylabels(right_col)

plt.tight_layout()
plt.subplots_adjust(hspace=0.05)
plt.savefig(f'./figs/Figure4.pdf', bbox_inches='tight')
plt.close()
