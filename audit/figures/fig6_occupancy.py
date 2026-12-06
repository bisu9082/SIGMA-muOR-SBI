import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json,numpy as np,matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
 'axes.titlesize':8.6,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':6.6,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':0.8,'axes.axisbelow':True,'axes.grid':True,'grid.linewidth':0.5,
 'grid.alpha':0.4,'legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight',
 'savefig.pad_inches':0.05})
import matplotlib.pyplot as plt, sys
sys.path.insert(0,'.'); from sigma_core import *
BLUE,ORANGE,PURPLE,PINK,GREEN='#648FFF','#FE6100','#785EF0','#DC267F','#009E73'
D=np.load(DATA+'/results/r1e.npz'); J=json.load(open(DATA+'/results/r1e_summary.json'))
P=json.load(open(DATA+'/chembl/paired.json'))['all']
ec=np.array([r['ecG'] for r in P]); occ=100.0/(100.0+ec)
KD=D['KD'].ravel(); LST=D['Lstar_dr'].ravel(); LS=D['LS']; rm=J['ratio_med']
fig,ax=plt.subplots(1,3,figsize=(7.2,2.85),constrained_layout=True)
a=ax[0]
a.loglog(KD,LST,'o',ms=3.4,color=PURPLE,alpha=0.75,mec='none')
xs=np.array([KD.min()*0.6,KD.max()*1.6])
a.loglog(xs,rm*xs,'-',lw=1.3,color=PINK,label=f'$[L]^*={rm:.2f}\\,K_D$')
a.axhline(100,ls='--',lw=1.1,color=ORANGE)
a.text(KD.min()*0.8,130,'reference 100 nM',fontsize=6.3,color=ORANGE)
a.set_xlabel(r'$K_D = k_{\mathrm{off}}/k_{\mathrm{on}}$  (nM)'); a.set_ylabel(r'optimal $[L]^*$  (nM)')
a.set_xlim(xs[0],xs[1]); a.legend(loc='lower right')
a.text(0.03,0.95,f"$K_D$ spans {J['KD_span']:.0e}$\\times$\n$[L]^*/K_D$ spans only {J['ratio_span']:.0f}$\\times$",
       transform=a.transAxes,va='top',fontsize=6.3,color='0.25')
a.set_title('(a) Optimum is an occupancy',loc='left')
a=ax[1]
for k in [kk for kk in D.files if kk.startswith('c_')]:
    v=D[k]; kon,koff,dr=v[0],v[1],v[2:]
    a.semilogx(LS/(koff/kon),dr,lw=0.9,color=BLUE,alpha=0.45)
a.axvline(rm,ls='-',lw=1.4,color=PINK)
a.text(rm*0.55,0.445,f'$[L]^*/K_D \\approx {rm:.2f}$',fontsize=6.4,color=PINK,va='top',ha='right')
a.axvspan(1,1e4,color=ORANGE,alpha=0.10,lw=0)
a.text(4e3,0.035,'saturating\n($>$50% occupancy)',fontsize=6.2,color=ORANGE,ha='right')
a.set_xlabel(r'$[L]/K_D$'); a.set_ylabel(r'dynamic range of Tol(72 h), $\tau\in[-2,+2]$')
a.set_xlim(1e-4,1e4); a.set_ylim(0,0.46)
a.set_title(r'(b) Curves collapse on $[L]/K_D$',loc='left')
a=ax[2]
a.hist(occ,bins=np.linspace(0,1,26),color=ORANGE,alpha=0.85,lw=0)
a.axvspan(0.05,0.15,color=PINK,alpha=0.25,lw=0)
a.axvline(0.8,ls='--',lw=1.0,color='0.35')
n80=int((occ>=0.8).sum())
a.text(0.78,a.get_ylim()[1]*0.92,f'{n80}/{len(occ)} compounds\n$\\geq$ 80% occupancy',
       fontsize=6.4,ha='right',va='top',color='0.2')
a.text(0.10,a.get_ylim()[1]*0.52,'optimal\nband',fontsize=6.2,color=PINK,ha='center')
a.set_xlabel('receptor occupancy at [L] = 100 nM'); a.set_ylabel('compounds')
a.set_xlim(0,1.0)
a.set_title(f'(c) {100*n80/len(occ):.0f}% of the 137 ligands sit in the flat zone',loc='left')
fig.savefig(_ROOT+'/figures/Fig6.png',dpi=300); fig.savefig(_ROOT+'/figures/Fig6.pdf')
print('n=',len(occ),'occ>=0.8:',n80,'median occ=',round(float(np.median(occ)),3))
