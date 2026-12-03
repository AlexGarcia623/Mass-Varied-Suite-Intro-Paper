import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

snap = 90
base_path = '/standard/DREAMS/'

mpl.rcParams['text.usetex'] = True
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 20
mpl.rcParams['axes.linewidth'] = 2.25*1.25
mpl.rcParams['xtick.direction'] = 'in'
mpl.rcParams['ytick.direction'] = 'in'
mpl.rcParams['xtick.minor.visible'] = 'true'
mpl.rcParams['ytick.minor.visible'] = 'true'
mpl.rcParams['xtick.major.width'] = 1.5*1.25
mpl.rcParams['ytick.major.width'] = 1.5*1.25
mpl.rcParams['xtick.minor.width'] = 1.0*1.25
mpl.rcParams['ytick.minor.width'] = 1.0*1.25
mpl.rcParams['xtick.major.size'] = 8
mpl.rcParams['ytick.major.size'] = 8
mpl.rcParams['xtick.minor.size'] = 4.5
mpl.rcParams['ytick.minor.size'] = 4.5
mpl.rcParams['xtick.top']   = True
mpl.rcParams['ytick.right'] = True


mass_floor   = 10**-3
size_floor   = 10**-4
metal_floor  = 10**-5
contam_floor = 10**-5


with h5py.File('./data/single_target.hdf5') as f:
    halo_mass    = np.log10(f['GroupMass'][...]+1e5)
    stellar_mass = np.log10(f['SubhaloMassType4'][...]+mass_floor)
    bh_mass      = np.log10(f['SubhaloMassType5'][...]+mass_floor)
    gas_mass     = np.log10(f['SubhaloMassType0'][...]+mass_floor)
    sizes        = np.log10(f['SubhaloHalfmassRadType'][...]+size_floor)
    gas_metals   = f['SubhaloGasMetallicity'][...]+metal_floor
    sfrs         = np.log10(f['SubhaloSFR'][...]+size_floor)
    contam       = np.log10(f['DM_Contamination'][...]+contam_floor)

contam    = contam[halo_mass > 8]
halo_mass = halo_mass[halo_mass > 8]

fig, axs = plt.subplots(1,2,figsize=(6.4, 4.8), gridspec_kw={'width_ratios':[1,0.25]},sharey=True)

axs[0].scatter( halo_mass, contam, marker='+', s=10, color='k', alpha=0.5 )

tot_sims = sum(~np.isnan(contam))
f5 = sum(contam < np.log10(0.05)) / tot_sims
f1 = sum(contam < np.log10(0.01)) / tot_sims
f0 = sum(contam < np.log10(2e-5)) / tot_sims

print(f'0% contamination: {f0*100:0.1f}%')

axs[0].text(0.05,0.9,r'$f_{<5\%}$' + r'$=%0.1f$' %(f5*100) + r'$\%$', 
         transform=axs[0].transAxes, fontsize=16, color='dodgerblue')
axs[0].text(0.05,0.825,r'$f_{<1\%}$' + r'$=%0.1f$' %(f1*100) + r'$\%$', 
         transform=axs[0].transAxes, fontsize=16, color='orchid')
axs[0].text(0.375,0.9,r'$f_{0\%}$' + r'$=%0.1f$' %(f0*100) + r'$\%$', 
         transform=axs[0].transAxes, fontsize=16, color='k')

axs[0].axhline(np.log10(0.05), color='dodgerblue', ls='--', lw=2)
axs[1].axhline(np.log10(0.05), color='dodgerblue', ls='--', lw=2)
axs[0].axhline(np.log10(0.01), color='orchid', ls=':', lw=2)
axs[1].axhline(np.log10(0.01), color='orchid', ls=':', lw=2)

ymin, ymax = axs[0].get_ylim()
axs[0].set_ylim(ymin, 0.0)

axs[0].set_xlabel(r'$\log(M_{\rm Halo}~[{\rm M}_\odot])$')
axs[0].set_ylabel(r'$\log({\rm Contamination~Fraction})$')

bins = np.arange(-5.1,0,0.1)#np.arange(ymin, ymax, 0.3)
axs[1].hist( contam, bins=bins, orientation='horizontal', color='gray' )
axs[1].set_xlabel(r'$N_{\rm Halos}$')

axs[1].set_xscale('log')

plt.tight_layout()
plt.subplots_adjust(wspace=0.0)
plt.savefig('./figs/FigureA3.pdf',bbox_inches='tight')
