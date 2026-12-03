import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import ks_2samp, wasserstein_distance, iqr, wasserstein_distance_nd

import h5py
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

## create context to sample over
n_samples = 10_000
n_per_point = 100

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

num_repeats = 1  # Or whatever factor you want
n_samples = len(features) * num_repeats

print(f"Using true training distribution features ({n_samples:,} points)...")
# Tile the rows N times, and don't tile the columns (1)
context = np.tile(features, (num_repeats, 1))

## draw from ensemble of emulators
n_emulators = 1

name = 'subfind_single'
flow = emulation.emulator( ## feed in simulation parameters (features) and data (labels)
    features, labels,# sim_id,
    name
) 
posterior_draws = flow.make_prediction(context, n_samples=n_per_point)

n_points = posterior_draws.shape[1]
chosen = np.random.randint(0, n_per_point, size=n_points)
data_emulated = posterior_draws[chosen, np.arange(n_points)]

# data_emulated[:, 0] = context[:, 0]
print('')

#############################################
###  validation corner plot               ###
#############################################


corner_labels = [
    # r'$\log(M_{\rm Halo}~[{\rm M}_\odot])$',
    r'$\log(M_\star~[{\rm M}_\odot])$',
    r'$\log(M_{\rm BH}~[{\rm M}_\odot])$',
    r'$\log(M_{\rm gas}~[{\rm M}_\odot])$',
    r'$\log(R_\star~[{\rm kpc}])$',
    r'$\log({\rm O/H})+12~[{\rm dex}]$',
    r'$\log({\rm SFR}~[{\rm M}_\odot\,{\rm yr}^{-1}])$',
]

ndim = len(corner_labels)

RAW_SCAT_COLOR  = "dodgerblue"
RAW_HIST_COLOR  = "dodgerblue"
RAW_CONT_COLORS = ["red", "darkorange"]

EMU_SCAT_COLOR  = "grey"
EMU_HIST_COLOR  = "grey"
EMU_CONT_COLORS = ["mediumpurple", "plum"]

ALPHA_SCAT_RAW  = 0.5
ALPHA_SCAT_EMU  = 0.05
N_BINS          = 30

print("Building corner plot...")
fig = plt.figure(figsize=(12, 12))
gs  = gridspec.GridSpec(
    ndim, ndim, figure=fig,
    hspace=0.07, wspace=0.07,
    left=0.10, right=0.97, top=0.97, bottom=0.10,
)

axes = np.empty((ndim, ndim), dtype=object)

zeros = [1e5,1e5,1e6,1e3,1e-4,0,1e-4]
units = [r'${\rm dex}$',r'${\rm dex}$', r'${\rm dex}$', r'${\rm dex}$', r'$\log({\rm kpc})$', r'${\rm dex}$', r'$\log({\rm M_\odot}/{\rm yr})$']

def get_contour_levels(H, target_fractions=[0.6827, 0.9545]):
    """
    Find contour levels for filling regions.
    Returns levels array extended to include np.max(H) for contourf.
    """
    H_flat = H.flatten()
    sorted_H = np.sort(H_flat)[::-1]
    
    cum_H = np.cumsum(sorted_H)
    cum_H /= cum_H[-1]
    
    thresholds = []
    for frac in target_fractions:
        idx = np.searchsorted(cum_H, frac)
        if idx < len(sorted_H):
            thresholds.append(sorted_H[idx])
        else:
            thresholds.append(sorted_H[-1])
            
    # Sort thresholds in ascending order and append max density for filling
    unique_levels = np.sort(np.unique(thresholds))
    
    # Include peak density so contourf fills all the way to the core
    return np.append(unique_levels, np.max(H))

for row in range(ndim):
    for col in range(ndim):
        if col > row:
            continue

        sharex = axes[row - 1, col] if row > 0 and axes[row - 1, col] is not None else None
        sharey = axes[row, col - 1] if (col > 0 and row != col and axes[row, col - 1] is not None) else None

        ax = fig.add_subplot(gs[row, col], sharex=sharex, sharey=sharey)
        axes[row, col] = ax

        x_raw = raw[:, col]
        y_raw = raw[:, row]
        x_emu = data_emulated[:, col]
        y_emu = data_emulated[:, row]

        ## Diagonal
        if row == col:
            x_raw_fin = x_raw[np.isfinite(x_raw)]
            x_emu_fin = x_emu[np.isfinite(x_emu)]

            # Shared bin edges so histograms are directly comparable
            all_vals = np.concatenate([x_raw_fin, x_emu_fin])
            bins = np.linspace(np.nanmin(all_vals), np.nanmax(all_vals), N_BINS + 1)

            x_emu_fin_mask = x_emu_fin #[ x_emu_fin > np.log10(zeros[row]) ]
            x_raw_fin_mask = x_raw_fin #[ x_raw_fin > np.log10(zeros[row]) ]

            print(len(x_emu_fin_mask))
            w = wasserstein_distance( x_emu_fin_mask[::2], x_raw_fin_mask[::2] )
            w_norm = w
            print(w_norm)

            w_self = wasserstein_distance( x_raw_fin_mask[::2], x_raw_fin_mask[1::2] )
            print(w_self)
            
            ax.hist(x_raw_fin_mask, bins=bins, color='dodgerblue', alpha=0.5,
                    density=True, label='Simulated',histtype='step',linewidth=2)
            ax.hist(x_emu_fin_mask, bins=bins, color='maroon', alpha=0.5,
                    density=True, label='Emulated',histtype='step',linewidth=2)
            ax.set_yticks([])
            ax.set_yticklabels([])

            ax.set_yscale('log')
            
            # ax.text(0.5,1.05,r'$\bar{\rm EMD}=%0.2f$' %(w_norm*100) + r'$\%$', transform=ax.transAxes, ha='center')
            # if col != 0:
            ax.text(0.5,1.05,r'${\rm EMD}=%0.2f~$' %(w_norm), transform=ax.transAxes, ha='center')
            print('')

        ## Off-diagonal
        else:
            # Emulated — drawn first so raw sits on top
            mask_emu = np.isfinite(x_emu) & np.isfinite(y_emu)
            x_emu_fin, y_emu_fin = x_emu[mask_emu], y_emu[mask_emu]
            # ax.scatter(x_emu_fin, y_emu_fin, s=5, color=EMU_SCAT_COLOR,
            #            alpha=ALPHA_SCAT_EMU, linewidths=0, rasterized=True)
            ax.hist2d(x_emu_fin, y_emu_fin, cmap=plt.cm.Reds,norm='log',bins=30, rasterized=True, alpha=0.25)
    
            counts, xedges, yedges = np.histogram2d(x_emu_fin, y_emu_fin, bins=25)
            xcenters = (xedges[:-1] + xedges[1:]) / 2
            ycenters = (yedges[:-1] + yedges[1:]) / 2
            
            H = counts.T
            max_counts = np.max(H)
            
            if np.sum(H) > 0:
                levels = get_contour_levels(H, target_fractions=[0.68, 0.95, 0.99])
                
                if len(levels) >= 3:
                    ax.contour(
                        xcenters, ycenters, H,
                        levels=levels[:-1],
                        colors=['maroon', 'maroon','maroon'],
                        linewidths=[2.5, 2., 1.5][::-1],
                        linestyles=['-','-','-'][::-1],
                        alpha=0.8
                    )

            mask_raw = np.isfinite(x_raw) & np.isfinite(y_raw)
            x_raw_fin, y_raw_fin = x_raw[mask_raw], y_raw[mask_raw]
            # ax.hist2d(x_raw_fin, y_raw_fin, cmap=plt.cm.Blues, norm='log', bins=30, rasterized=True,zorder=-1, alpha=0.3)

            counts, xedges, yedges = np.histogram2d(x_raw_fin, y_raw_fin, bins=25)
            xcenters = (xedges[:-1] + xedges[1:]) / 2
            ycenters = (yedges[:-1] + yedges[1:]) / 2
            
            H = counts.T
            max_counts = np.max(H)
            
            if np.sum(H) > 0:
                levels = get_contour_levels(H, target_fractions=[0.68, 0.95, 0.99])
                
                if len(levels) >= 3:
                    ax.contour(
                        xcenters, ycenters, H,
                        levels=levels[:-1],
                        colors=['dodgerblue', 'dodgerblue','dodgerblue'],
                        linewidths=[2.5, 2., 1.5][::-1],
                        linestyles=['-','-','-'][::-1],
                        alpha=1,
                        zorder=-1
                    )

        if row == ndim - 1:
            ax.set_xlabel(corner_labels[col], labelpad=6)
        else:
            plt.setp(ax.get_xticklabels(), visible=False)

        if col == 0 and row != 0:
            ax.set_ylabel(corner_labels[row], labelpad=6)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)

from matplotlib.lines import Line2D

legend_ax = fig.add_subplot(gs[0, ndim - 1])
legend_ax.axis('off')

legend_handles = [
    Line2D([0], [0], color='dodgerblue', lw=2.5, alpha=0.75, label=r'${\rm Raw}$'),
    Line2D([0], [0], color='maroon',     lw=2.5, alpha=0.6,  label=r'${\rm Emulated}$'),
]

leg = legend_ax.legend(handles=legend_handles, frameon=False, loc='center', fontsize=20)

colors = ['dodgerblue','maroon']
for n, text in enumerate( leg.texts ):
    text.set_color( colors[n] )

plt.savefig(f'./figs/FigureB1.pdf', bbox_inches='tight')
plt.close()
