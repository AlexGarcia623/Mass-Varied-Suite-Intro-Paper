import sys, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.colors as mcolors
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

tng_hm    = np.log10(np.load('./data/FigB4/tng_test_box_hm_0000.npy')+1e5)#np.log10(np.load(tng_dir+'./data/tng_all_hm.npy') + 1e5)


halo_mass_min = 9
halo_mass_max = 13
fid_omega_m   = 0.31
fid_sigma_8   = 0.8159
fid_sn1       = 3.6
fid_sn2       = 7.4
fid_agn       = 0.1 #/ 3.5

tng_mask = (tng_hm > halo_mass_min) & (tng_hm < halo_mass_max)
print(tng_hm,sum(tng_mask))

fig, axs = plt.subplots(3, 2, figsize=(7.6, 6), sharey=True, sharex=True)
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

def smf(stellar_mass,boxsize=25):

    box_size = boxsize / 0.6774

    dm = 0.5
    masses = np.arange(7.75, 12, dm) + dm/2
    
    all_counts = np.zeros(len(masses))
    counts     = np.zeros(len(masses))
    for index, mbin in enumerate(masses):
        current_bin = (stellar_mass > mbin - dm/2) & (stellar_mass < mbin + dm/2)
        counts[index] = sum(current_bin)
    
    counts /= (box_size**3)
    counts /= dm

    return masses, np.log10(counts)
    

sn1_lines_x = []
sn2_lines_x = []
agn_lines_x = []

sn1_lines_y = []
sn2_lines_y = []
agn_lines_y = []


n_samples = sum(tng_mask)
n_per_point = 100
colors = cmr.take_cmap_colors('cmr.ember', 31, cmap_range=(0.1, 0.9), return_fmt='hex')

sn1 = np.logspace(np.log10(0.25),np.log10(4.0),31)
sn2 = np.logspace(np.log10(0.5) ,np.log10(2.0),31)
agn = np.logspace(np.log10(0.25),np.log10(4.0),31)
loading = np.logspace(np.log10(0.5) ,np.log10(2.0),31)

print(f'Generating {n_samples*n_per_point:,} samples ({n_samples:,} total with {n_per_point:,} redundancy)')
batch_size = n_samples // 5

fid_x = []
fid_y = []

for jjj in range(4):
    if jjj == 2:
        continue
    ranges = [sn1, sn2, agn, loading]
    var = [r'\bar{e}_w', r'\kappa_w', r'\epsilon_{f,\,{\rm high}}',r'123']
    names = ['sn1','sn2','agn','fixed_loading']
    print(var[jjj])

    for index, mult in enumerate(ranges[jjj]):

        do_this = False
        if jjj == 1:
            do_this = mult in [0.5, 1., 2.]
        if jjj == 0:
            do_this =  (index == 8) or ( index == 23 ) or ( index == 15 )
        if jjj == 3:
            do_this = mult in [0.5, 1., 2.]

        if not do_this:
            continue
        print('\t',mult)
        print(f'\t{index+1}/{len(ranges[jjj])}...')

        np.random.seed(67000 + jjj * 100 + index)

        # Determine variable multipliers for context matrix
        sn1_val = np.log10(fid_sn1 * mult) if jjj == 0 else np.log10(fid_sn1)
        sn2_val = np.log10(fid_sn2 * mult) if jjj == 1 else np.log10(fid_sn2)
        agn_val = np.log10(fid_agn * mult) if jjj == 2 else np.log10(fid_agn)

        if jjj == 3:
            sn2_val = np.log10(fid_sn2 * mult)

            
            sn1_val = np.log10(fid_sn1 * (mult**2) )
        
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
        if os.path.exists(f'./data/smf_contam/{names[jjj]}_{index}.npy'):
            ensemble_mean = np.load(f'./data/smf_contam/{names[jjj]}_{index}.npy')
        else:
            # name = 'subfind_single_2'
            flow = emulation.emulator(features, labels, name)
            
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
    
            np.save(f'./data/smf_contam/{names[jjj]}_{index}.npy', ensemble_mean)

        # ensemble_mean[:, [0, 2]] = ensemble_mean[:, [2, 0]]
        
        smhm_x, smhm_y = smf(ensemble_mean[:, 2])
        if index == 15:
            ls = '-'
        if index == 0 or index == 8:
            ls = ':'
        if index == 30 or index == 23:
            ls = '--'

        if jjj < 2:
            ax = axs[2*jjj]
        else:
            ax = axs[4]

        ax.plot(smhm_x, smhm_y, color=colors[index], linestyle=ls, lw=3)
    print()

print('Done with emulating...\n')


axs[0].set_ylabel(r'$\log(\phi~[{\rm Mpc^{-3}\,dex^{-1}}])$')
axs[2].set_ylabel(r'$\log(\phi~[{\rm Mpc^{-3}\,dex^{-1}}])$')
axs[4].set_ylabel(r'$\log(\phi~[{\rm Mpc^{-3}\,dex^{-1}}])$')
axs[4].set_xlabel(r'$\log(M_{\star}~[{\rm M}_\odot])$')
axs[5].set_xlabel(r'$\log(M_{\star}~[{\rm M}_\odot])$')


P18_fid_sm = np.log10(np.load('./data/tng_test_box_sm_0000.npy')[tng_mask])


P18_fid_x,P18_fid_y= smf(P18_fid_sm)

axs[1].plot(P18_fid_x, P18_fid_y, color='k', lw=3, zorder=-2)
axs[3].plot(P18_fid_x, P18_fid_y, color='k', lw=3, zorder=-2)
axs[5].plot(P18_fid_x, P18_fid_y, color='k', lw=3, zorder=-2)

# 0401    stronger winds
# 0402    weaker winds
# 0403    even stronger winds
# 0501    faster winds
# 0502    slower winds
# 0503    faster winds with fixed loading
# 0504    slower winds with fixed loading

ex2_hm = np.log10(np.load('./data/tng_test_box_hm_0401.npy'))
tng_mask = (ex2_hm > halo_mass_min) & (ex2_hm < halo_mass_max)

P18_ex2_sm = np.log10(np.load('./data/tng_test_box_sm_0401.npy')[tng_mask])
P18_ex2_x,P18_ex2_y = smf(P18_ex2_sm)


ex2_hm = np.log10(np.load('./data/tng_test_box_hm_0402.npy'))
tng_mask = (ex2_hm > halo_mass_min) & (ex2_hm < halo_mass_max)

axs[1].plot(P18_ex2_x, P18_ex2_y, color='gray', lw=3, ls='--', zorder=-2)

P18_ex2_sm = np.log10(np.load('./data/tng_test_box_sm_0402.npy')[tng_mask])
P18_ex2_x,P18_ex2_y= smf(P18_ex2_sm)

axs[1].plot(P18_ex2_x, P18_ex2_y, color='gray', lw=3, ls=':', zorder=-2)

kx2_hm = np.log10(np.load('./data/tng_test_box_hm_0501.npy'))
tng_mask = (kx2_hm > halo_mass_min) & (kx2_hm < halo_mass_max)

P18_kx2_sm = np.log10(np.load('./data/tng_test_box_sm_0501.npy')[tng_mask])
P18_kx2_x,P18_kx2_y= smf(P18_kx2_sm)

axs[3].plot(P18_kx2_x, P18_kx2_y, color='silver', lw=3, ls='--', zorder=-2)

kx2_hm = np.log10(np.load('./data/tng_test_box_hm_0502.npy'))
tng_mask = (kx2_hm > halo_mass_min) & (kx2_hm < halo_mass_max)

P18_kx2_sm = np.log10(np.load('./data/tng_test_box_sm_0502.npy')[tng_mask])
P18_kx2_x,P18_kx2_y= smf(P18_kx2_sm)

axs[3].plot(P18_kx2_x, P18_kx2_y, color='silver', lw=3, ls=':', zorder=-2)


kx2_hm = np.log10(np.load('./data/tng_test_box_hm_0503.npy'))
tng_mask = (kx2_hm > halo_mass_min) & (kx2_hm < halo_mass_max)

P18_kx2_sm = np.log10(np.load('./data/tng_test_box_sm_0503.npy')[tng_mask])
P18_kx2_x,P18_kx2_y= smf(P18_kx2_sm)

axs[5].plot(P18_kx2_x, P18_kx2_y, color='silver', lw=3, ls='--', zorder=-2)

kx2_hm = np.log10(np.load('./data/tng_test_box_hm_0504.npy'))
tng_mask = (kx2_hm > halo_mass_min) & (kx2_hm < halo_mass_max)

P18_kx2_sm = np.log10(np.load('./data/tng_test_box_sm_0504.npy')[tng_mask])
P18_kx2_x,P18_kx2_y= smf(P18_kx2_sm)

axs[5].plot(P18_kx2_x, P18_kx2_y, color='silver', lw=3, ls=':', zorder=-2)


axs[0].text(0.95,0.9,r'${\rm DREAMS~(Emulated)}$',transform=axs[0].transAxes, ha='right', color='firebrick',va='top')
axs[1].text(0.95,0.9,r'${\rm TNG~L25n512}$',transform=axs[1].transAxes, ha='right', color='k',va='top')


custom_handles = [ 
    Line2D([0], [0], linestyle='-', lw=3, color=colors[16], label=r'${\rm Fiducial}$'),
    Line2D([0], [0], linestyle='--', lw=3, color=colors[22], label=r'$\bar{e}_w\times2$'),
    Line2D([0], [0], linestyle=':', lw=3, color=colors[8]  , label=r'$\bar{e}_w\div2$'),
]

leg = axs[0].legend(
    handles=custom_handles, 
    loc = 'lower left',
    frameon=False,
    labelspacing=0.1
)
lcols = [colors[16], colors[22], colors[8]]
for n, text in enumerate( leg.texts ):
    text.set_color( lcols[n] )


custom_handles = [ 
    Line2D([0], [0], linestyle='-', lw=3, color='k', label=r'${\rm Fiducial}$'),
    Line2D([0], [0], linestyle='--', lw=3, color='gray' , label=r'$\bar{e}_w\times2$'),
    Line2D([0], [0], linestyle=':', lw=3, color='silver', label=r'$\bar{e}_w\div2$'),
]

leg = axs[1].legend(
    handles=custom_handles, 
    loc = 'lower left',
    frameon=False,
    labelspacing=0.1
)
lcols = ['k', 'gray', 'silver']
for n, text in enumerate( leg.texts ):
    text.set_color( lcols[n] )


custom_handles = [ 
    Line2D([0], [0], linestyle='-', lw=3, color=colors[16], label=r'${\rm Fiducial}$'),
    Line2D([0], [0], linestyle='--', lw=3, color=colors[30], label=r'$\kappa_w\times2$'),
    Line2D([0], [0], linestyle=':', lw=3, color=colors[0]  , label=r'$\kappa_w\div2$'),
]

leg = axs[2].legend(
    handles=custom_handles, 
    loc = 'lower left',
    frameon=False,
    labelspacing=0.1
)
lcols = [colors[16], colors[30], colors[0]]
for n, text in enumerate( leg.texts ):
    text.set_color( lcols[n] )


custom_handles = [ 
    Line2D([0], [0], linestyle='-', lw=3, color='k', label=r'${\rm Fiducial}$'),
    Line2D([0], [0], linestyle='--', lw=3, color='gray' , label=r'$\kappa_w\times2$'),
    Line2D([0], [0], linestyle=':', lw=3, color='silver', label=r'$\kappa_w\div2$'),
]

leg = axs[3].legend(
    handles=custom_handles, 
    loc = 'lower left',
    frameon=False,
    labelspacing=0.1
)
lcols = ['k', 'gray', 'silver']
for n, text in enumerate( leg.texts ):
    text.set_color( lcols[n] )


custom_handles = [ 
    Line2D([0], [0], linestyle='-', lw=3, color=colors[16], label=r'${\rm Fiducial}$'),
    Line2D([0], [0], linestyle='--', lw=3, color=colors[30], label=r'$\kappa_w\times2~~\bar{e}_w\div4$'),
    Line2D([0], [0], linestyle=':', lw=3, color=colors[0], label=r'$\kappa_w\div2~~\bar{e}_w\times4$'),
]

leg = axs[4].legend(
    handles=custom_handles, 
    loc = 'lower left',
    frameon=False,
    labelspacing=0.1
)
lcols = [colors[16], colors[30], colors[0]]
for n, text in enumerate( leg.texts ):
    text.set_color( lcols[n] )


custom_handles = [ 
    Line2D([0], [0], linestyle='-', lw=3, color='k', label=r'${\rm Fiducial}$'),
    Line2D([0], [0], linestyle='--', lw=3, color='gray', label=r'$\kappa_w\times2~~\bar{e}_w\div4$'),
    Line2D([0], [0], linestyle=':', lw=3, color='silver', label=r'$\kappa_w\div2~~\bar{e}_w\times4$'),
]

leg = axs[5].legend(
    handles=custom_handles, 
    loc = 'lower left',
    frameon=False,
    labelspacing=0.1
)
lcols = ['k', 'gray', 'silver']
for n, text in enumerate( leg.texts ):
    text.set_color( lcols[n] )



ymin, ymax = axs[0].get_ylim()
axs[0].set_ylim(-3.9, ymax)

plt.tight_layout()
plt.subplots_adjust(wspace=0.0,hspace=0.0)
plt.savefig(f'./figs/FigureB4.pdf', bbox_inches='tight')
plt.close()