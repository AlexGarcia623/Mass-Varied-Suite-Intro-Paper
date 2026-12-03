import h5py
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import cmasher as cmr

mpl.rcParams['text.usetex'] = True
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 15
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


fig, axs = plt.subplots(2,1,figsize=(6,8), sharey=True, sharex=True)
fig = plt.figure(figsize=(6,4.5))
axs = [plt.gca()]

colors = cmr.take_cmap_colors('cmr.eclipse', 3, cmap_range=(0.25, 0.75), return_fmt='hex')

fname = './data/FigA2/DREAMS_env.hdf5'

with h5py.File(fname,'r') as f:
    delta1 = f['Overdensity_1Mpc'][...] + 1
    delta2 = f['Overdensity_2Mpc'][...] + 1
    delta5 = f['Overdensity_5Mpc'][...] + 1

bins = np.log10(np.logspace(np.log10(1), np.log10(500)))

no_nans = ~np.isnan(delta1)

axs[0].hist( np.log10(delta1[no_nans]), bins=bins, density=True, histtype='step', label=r'$1~{\rm Mpc}$', lw=3, color=colors[0] )
axs[0].hist( np.log10(delta2[no_nans]), bins=bins, density=True, histtype='step', label=r'$2~{\rm Mpc}$', lw=3, color=colors[1] )
axs[0].hist( np.log10(delta5[no_nans]), bins=bins, density=True, histtype='step', label=r'$5~{\rm Mpc}$', lw=3, color=colors[2] )

fname = './data/FigA2/TNG_env.hdf5'
with h5py.File(fname,'r') as f:
    delta1 = f['Overdensity_1Mpc'][...] + 1
    delta2 = f['Overdensity_2Mpc'][...] + 1
    delta5 = f['Overdensity_5Mpc'][...] + 1

axs[0].hist( np.log10(delta1), bins=bins, density=True, histtype='step', color=colors[0], lw=2, ls='--', alpha=0.75 )
axs[0].hist( np.log10(delta2), bins=bins, density=True, histtype='step', color=colors[1], lw=2, ls='--', alpha=0.75 )
axs[0].hist( np.log10(delta5), bins=bins, density=True, histtype='step', color=colors[2], lw=2, ls='--', alpha=0.75 )

ymin, ymax = axs[0].get_ylim()
xmin, xmax = axs[0].get_xlim()

axs[0].hist( np.ones(int(1e5))*1e5, bins=bins, color='k', ls='--', label=r'${\rm TNG50}$', alpha=0.75, histtype='step',lw=2 )

axs[0].set_ylim(ymin, ymax)
axs[0].set_xlim(xmin, xmax)

axs[0].legend(frameon=False,loc='upper right',fontsize=14)

axs[0].set_yscale('log')
ymin, ymax = axs[0].get_ylim()
axs[0].set_ylim(ymin, 8)

axs[0].set_xlabel(r'$\log({\delta}+1)$')
axs[0].set_ylabel(r'${\rm PDF}$')

plt.tight_layout()
plt.subplots_adjust(hspace=0.0)
plt.savefig('./figs/FigureA2.pdf',bbox_inches='tight')
plt.close()