import h5py
import numpy as np
import matplotlib.pyplot as plt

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

tng_snap = 99
tng_hm   = np.log10(np.load(f'./data/tng_snap{tng_snap:03d}_all_hm.npy') + 1e5)

fig, axs = plt.subplots(2,1,figsize=(5,6), sharex=True)

axs[0].hist( halo_mass, bins=np.arange(8.6, 14.5, 0.1), color='firebrick', label=r'${\rm DREAMS~Mass\!-\!Varied}$',
          histtype="step", lw=2 )
axs[0].hist( tng_hm   , bins=np.arange(9.0, 14.5, 0.1), color='k', label=r'${\rm TNG50}$', zorder=-1,
          histtype="step", lw=2 )

axs[0].set_yscale('log')

mass = np.load('./data/compute_mass.npy')
cpuh = np.load('./data/compute_time.npy')

order = np.argsort(mass[mass > 8]) 
mass_sorted = mass[mass > 8][order]
cpuh_cum = np.nancumsum(cpuh[mass > 8][order])

axs[1].plot(mass_sorted, cpuh_cum, color='firebrick',lw=2,label=r'${\rm Cumulative}$')
axs[1].scatter(mass, cpuh, color='firebrick', marker='+', s=20, alpha=0.5,label=r'${\rm Individual~Halos}$')
axs[1].axhline(130e6, color='k', lw=2, ls='--', alpha=0.5)
axs[1].axhline(np.nansum(cpuh), color='firebrick', lw=2, ls='--', alpha=0.5)

axs[1].set_yscale('log')

axs[0].set_ylabel(r'$N_{\rm halos}$')
axs[1].set_ylabel(r'${\rm Compute~[CPUh]}$')
axs[1].set_xlabel(r'$\log(M_{\rm Halo}~[{\rm M}_\odot])$')

axs[1].text(0.05,0.91,r'${\rm TNG50}\sim130~{\rm MCPUh}$', transform=axs[1].transAxes, fontsize=10)
axs[1].text(0.05,0.77,r'${\rm DREAMS~MVS}=%0.2f~{\rm MCPUh}$' %(np.nansum(cpuh)/1e6), transform=axs[1].transAxes, fontsize=10, color='firebrick')

ymin, ymax = axs[1].get_ylim()
axs[1].set_ylim(ymin, 10**8.9)

leg = axs[0].legend(frameon=False, fontsize=10)
for index, text in enumerate(leg.get_texts()):
    text.set_color(['firebrick','k','k'][index])

leg = axs[1].legend(frameon=False, fontsize=10)
for index, text in enumerate(leg.get_texts()):
    text.set_color(['k','k','firebrick'][index])

plt.tight_layout()
plt.subplots_adjust(hspace=0.1)
plt.savefig('./figs/Figure3.pdf',bbox_inches='tight')