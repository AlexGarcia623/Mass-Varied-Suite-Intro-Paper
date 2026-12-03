import sys, os
import numpy as np
import matplotlib.pyplot as plt
import cmasher as cmr

plt.rcParams['text.usetex'] = True 
plt.rcParams['font.size'] = 20
plt.rcParams['axes.linewidth'] = 2.25*2
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.minor.visible'] = 'true'
plt.rcParams['ytick.minor.visible'] = 'true'
plt.rcParams['xtick.major.width'] = 1.5*2
plt.rcParams['ytick.major.width'] = 1.5*2
plt.rcParams['xtick.minor.width'] = 1.0*2
plt.rcParams['ytick.minor.width'] = 1.0*2
plt.rcParams['xtick.major.size'] = 10
plt.rcParams['ytick.major.size'] = 10
plt.rcParams['xtick.minor.size'] = 6
plt.rcParams['ytick.minor.size'] = 6
plt.rcParams['xtick.top']   = True
plt.rcParams['ytick.right'] = True

fig = plt.figure(figsize=(8,6))
ax = plt.gca()

colors = list(cmr.take_cmap_colors('cmr.lavender', 5, cmap_range=(0.25, 0.75), return_fmt='hex'))

nsims   = np.load('./data/nsims.npy')
tot_err = np.load('./data/tot_err.npy')

ax.scatter(nsims, tot_err, marker='P', color='firebrick', s=150)

ax.set_xlabel(r'$N_{\rm sim}$')
ax.set_ylabel(r'${\rm RMS~offset~from~TNG}~[{\rm dex}]$')

ax.set_xscale('log')
# ax.set_yscale('log')
ax.set_xticks([])
xticks = [20,40,60,100,200,400,600]
ax.set_xticks(xticks)
ax.set_xticklabels([ r'$%s$' %s for s in xticks ])
ax.xaxis.set_minor_formatter(plt.NullFormatter())

plt.tight_layout()
plt.savefig(f'./figs/appendix_size2.pdf',bbox_inches='tight')
plt.close()