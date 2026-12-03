import numpy as np
import dreams_python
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


mvs = dreams_python.DREAMS(base_path, DM_type='CDM', suite='varied_mass', sobol_number=6)

params, header = mvs.read_param_file('TNG_SB6.txt')
target_masses  = params[:, 0]

mass = np.load('./data/FigA1/mass.npy')
cont = np.load('./data/FigA1/contamination.npy')

cpuh = np.load('./data/FigA1/MVS_cpu.npy')
ics  = np.load('./data/FigA1/MVS_ics.npy')

no_nans = (~np.isnan(mass)) & (cont < 0.1)

mass = mass [no_nans]
cont = cont [no_nans]
cpuh = cpuh [no_nans]
ics  = ics  [no_nans]

print(np.nansum(cpuh))

fig, axs = plt.subplots(1, 3, figsize=(13,4))

xs = np.arange(9,13.1,0.1)

axs[0].scatter( target_masses[no_nans], mass, marker='+', s=10, color='k', alpha=0.5 )
axs[0].plot(xs, xs, color='firebrick', ls='--', zorder=-1, lw=2)

# axs[0].scatter( mass, cpuh, marker='+', s=20, color='k', alpha=0.5 )

# axs[0].set_yscale('log')
axs[0].set_xlabel(r'${\rm Target~Mass~[\log({\rm M}_\odot)]}$')
axs[0].set_ylabel(r'${\rm Simulated~Mass~[\log({\rm M}_\odot)]}$')

axs[1].scatter( mass, ics , marker='+', s=20, color='k', alpha=0.5 )

axs[1].set_yscale('log')
axs[1].set_xlabel(r'${\rm Halo~Mass~[\log({\rm M}_\odot)]}$')
axs[1].set_ylabel(r'${\rm IC~Size}~[N_{\rm Prt1}]$')

axs[2].scatter( ics , cpuh, marker='+', s=20, color='k', alpha=0.5 )

axs[2].set_xscale('log')
axs[2].set_yscale('log')

axs[2].set_ylabel(r'${\rm Compute~[CPUh]}$')
axs[2].set_xlabel(r'${\rm IC~Size}~[N_{\rm Prt1}]$')

plt.tight_layout()
plt.savefig('compute_and_ics.pdf',bbox_inches='tight')