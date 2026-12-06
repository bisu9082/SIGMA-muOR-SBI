import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json, itertools, numpy as np, matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
 'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':0.8,'axes.axisbelow':True,'axes.grid':True,'grid.linewidth':0.5,
 'grid.alpha':0.4,'legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight',
 'savefig.pad_inches':0.05})
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import sys; from sigma_core import sample_prior

R1=json.load(open(DATA+'/results/r1_summary.json')); D1=np.load(DATA+'/results/r1_results.npz')
R2=json.load(open(DATA+'/results/r2_summary.json')); F=np.load(DATA+'/results/r1b_fine.npz')
tt=np.array(R1['tau_true']); hat=D1['hat']
CPD=["Sufentanil","Herkinorin","Oliceridine","Fentanyl","DAMGO","Morphine","Cebranopadol","Enkephalin"]
PUB={"Sufentanil":-0.44,"Herkinorin":0.60,"Oliceridine":0.64,"Fentanyl":0.64,
     "DAMGO":0.86,"Morphine":0.86,"Cebranopadol":0.90,"Enkephalin":1.41}
SH={c:('%+.2f'%PUB[c]) for c in CPD}
BLUE,ORANGE,PURPLE,PINK='#648FFF','#FE6100','#785EF0','#DC267F'

fig,axes=plt.subplots(1,3,figsize=(7.2,2.9),constrained_layout=True)

# ---------------- (a) saturation ----------------
ax=axes[0]
med=np.median(hat,axis=1); lo=np.percentile(hat,2.5,axis=1); hi=np.percentile(hat,97.5,axis=1)
ax.plot([-3,3],[-3,3],ls='--',lw=0.9,color='0.45',label='identity',zorder=1)
ax.fill_between(tt,lo,hi,color=BLUE,alpha=0.22,lw=0,label='95% across 30 seeds')
ax.plot(tt,med,'o-',ms=3.5,lw=1.5,color=BLUE,label=r'recovered $\hat{\tau}$',zorder=3)
ceil=med.max()
ax.axhline(ceil,ls=':',lw=1.0,color=PINK)
ax.annotate(f'ceiling  $\\hat{{\\tau}}_{{\\max}}={ceil:+.2f}$',xy=(1.9,ceil),xytext=(-0.55,2.45),
            fontsize=6.8,color=PINK,arrowprops=dict(arrowstyle='-',lw=0.7,color=PINK))
ax.axvspan(-0.44,1.41,color=ORANGE,alpha=0.10,lw=0)
ax.text(0.48,-2.78,'span of the 8 earlier\n$\\hat{\\tau}$ estimates',fontsize=6.4,color=ORANGE,ha='center')
ax.set_xlabel(r'true $\tau_{\mathrm{bias}}$'); ax.set_ylabel(r'recovered $\hat{\tau}_{\mathrm{bias}}$')
ax.set_xlim(-3,3); ax.set_ylim(-3,3); ax.set_xticks(np.arange(-3,3.1,1)); ax.set_yticks(np.arange(-3,3.1,1))
ax.set_title(r'(a) Estimator saturates',loc='left')
ax.legend(loc='upper left',fontsize=6.4)

# ---------------- (b) measured resolution curve ----------------
ax=axes[1]
rows=F['rows']; g=rows[:,0]; p=rows[:,1]
ax.plot(g,p,'-',lw=1.6,color=PURPLE)
ax.plot(g[::2],p[::2],'o',ms=3.2,color=PURPLE)
ax.axhline(0.90,ls='--',lw=0.9,color=PINK); ax.axhline(0.5,ls=':',lw=0.8,color='0.5')
dstar=json.load(open(DATA+'/results/r1b_summary.json'))['delta_star_fine']
ax.axvline(dstar,ls='--',lw=0.9,color=PINK)
ax.annotate(f'$\\Delta^*={dstar}$',xy=(dstar,0.62),xytext=(dstar+0.08,0.60),fontsize=7,color=PINK)
ax.text(2.18,0.912,'P = 0.90',color=PINK,fontsize=6.6,ha='right')
ax.text(0.03,0.513,'chance',color='0.45',fontsize=6.3)
gaps=np.array([abs(PUB[a]-PUB[b]) for a,b in itertools.combinations(CPD,2)])
ax2=ax.twinx(); ax2.grid(False)
ax2.hist(gaps,bins=np.arange(0,2.1,0.1),color=ORANGE,alpha=0.35,lw=0)
ax2.set_ylim(0,34); ax2.set_yticks([]); ax2.spines['right'].set_visible(False)
ax.text(1.02,0.66,'earlier pairwise\ngaps (n=28)',fontsize=6.4,color=ORANGE)
ax.set_xlabel(r'true gap  $|\Delta\tau_{\mathrm{bias}}|$'); ax.set_ylabel('P(correct pairwise order)')
ax.set_ylim(0.45,1.0); ax.set_xlim(0,2.0); ax.set_zorder(ax2.get_zorder()+1); ax.patch.set_visible(False)
ax.annotate('measured\n(fine grid)',xy=(0.62,0.835),xytext=(0.30,0.93),fontsize=6.5,color=PURPLE,
            arrowprops=dict(arrowstyle='-',lw=0.7,color=PURPLE))
ax.set_title('(b) Resolution limit',loc='left')

# ---------------- (d) REAL posterior vs prior ----------------
ax=axes[2]
E=F['Emax']; K=F['Khalf']
rng=np.random.default_rng(7); pri=sample_prior(len(E),rng)
bins=np.linspace(0.5,1.0,26)
ax.hist(pri['Emax'],bins=bins,density=True,color='0.72',alpha=0.75,lw=0,label='prior  $U[0.5,1.0]$')
ax.hist(E,bins=bins,density=True,histtype='step',lw=1.5,color=PINK,
        label=f'ABC posterior (n={len(E):,})')
ax.set_xlabel(r'$E_{\max}$   (an inferred ligand parameter)'); ax.set_ylabel('density')
ax.set_ylim(0,5.2); ax.set_xlim(0.5,1.0)
ax.text(0.512,5.0,f"$E_{{\\max}}$:  KS $p$ = {R1['ks_emax_p']:.2f}\n"
                   f"$K_{{\\mathrm{{half}}}}$:  KS $p$ = {R1['ks_khalf_p']:.2f}",fontsize=6.6,va='top')
ax.text(0.512,4.18,'posterior $\\equiv$ prior — neither\nparameter enters the ODE\nsystem or the observable',
        fontsize=6.3,va='top',color=PINK)
ax.legend(loc='upper right',bbox_to_anchor=(1.0,0.62),fontsize=6.0)
ax.set_title(r'(c) 2 of 5 parameters absent',loc='left')

fig.savefig(_ROOT+'/figures/Fig3.png',dpi=300); fig.savefig(_ROOT+'/figures/Fig3.pdf')
print('saved Fig_R1R2_v4.png/.pdf')
