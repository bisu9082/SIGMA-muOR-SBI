import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json, numpy as np, matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
 'axes.titlesize':8.6,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':6.6,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':0.8,'axes.axisbelow':True,'axes.grid':True,'grid.linewidth':0.5,
 'grid.alpha':0.4,'legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight',
 'savefig.pad_inches':0.05})
import matplotlib.pyplot as plt, sys
from sigma_core import *
BLUE,ORANGE,PURPLE,PINK,GREEN='#648FFF','#FE6100','#785EF0','#DC267F','#009E73'
J=json.load(open(DATA+'/results/r1d_summary.json')); D=np.load(DATA+'/results/r1d.npz')
fig,ax=plt.subplots(1,3,figsize=(7.2,2.85),constrained_layout=True)

# (a) Delta* tracks accepted-sample count k, not tolerance
a=ax[0]
rec=[v for v in J['q_sweep'].values()]
ks=np.array([r['k'] for r in rec]); ds=np.array([(r['delta_star'] if r['delta_star'] else 1.8) for r in rec])
tight=np.array([r['q']<0.02 for r in rec])
a.scatter(ks[~tight],ds[~tight],s=46,color=PURPLE,zorder=3)
a.scatter(ks[tight],ds[tight],s=52,facecolor='white',edgecolor=PINK,lw=1.5,zorder=3)
LAB=[("n=1.5k, q=0.05\n(reference)",(14,-9),'left'),
     ("n=1.5k, q=0.01",(14,3),'left'),
     ("n=1.5k, q=0.2",(0,11),'center'),
     ("n=12k, q=0.00625",(14,3),'left'),
     ("n=12k, q=0.05",(0,24),'center'),
     ("n=12k, q=0.1",(0,37),'center')]
for (k,d,(lab,off,ha)) in zip(ks,ds,LAB):
    a.annotate(lab,(k,d),textcoords='offset points',xytext=off,ha=ha,va='center',
               fontsize=5.9,color='0.25')
a.annotate(r'no $\Delta^*$ within 1.6',(ks[1],ds[1]),textcoords='offset points',
           xytext=(14,-9),fontsize=5.9,color=PINK,va='center')
a.text(0.97,0.05,r'open = tight tolerance ($q\leq0.0125$)',transform=a.transAxes,
       ha='right',fontsize=5.9,color=PINK)
a.set_xscale('log'); a.set_xlabel(r'accepted samples  $k=q\,n_{\mathrm{prior}}$')
a.set_ylabel(r'resolution limit  $\Delta^*$'); a.set_ylim(0.18,2.1); a.set_xlim(8,4000)
a.set_title(r'(a) $\Delta^*$ tracks $k$, not tolerance',loc='left')

# (b) information window moves with [L]
a=ax[1]
st=D['sens_tau']; cols={1:GREEN,10:BLUE,100:ORANGE,1000:'0.45'}
for L in [1,10,100,1000]:
    v=D[f'sens_{L}']; v=v/v[0]
    a.semilogy(st,v,lw=1.6,color=cols[L],label=f'[L] = {L:,} nM'+('  (reference)' if L==100 else ''))
    thr=np.where(v<0.10)[0]
    if len(thr): a.plot(st[thr[0]],0.10,marker='v',ms=4.5,color=cols[L],clip_on=False)
a.axhline(0.10,ls=':',lw=0.9,color='0.4')
a.text(-2.95,0.115,'10% of max',fontsize=6.2,color='0.35')
a.set_xlabel(r'$\tau_{\mathrm{bias}}$'); a.set_ylabel(r'relative sensitivity (norm. to $\tau=-3$)')
a.set_xlim(-3,3); a.set_ylim(3e-3,1.3); a.legend(loc='lower left')
a.set_title('(b) Lower [L] widens the window',loc='left')

# (c) absolute signal: dynamic range of Tol(72h)
a=ax[2]
KON,KOFF=np.exp(-6.9),np.exp(-3.0); Ls=[1.,10.,100.,1000.]
dr=[tol72(KON,KOFF,2,Lc=L)-tol72(KON,KOFF,-2,Lc=L) for L in Ls]
h=1e-3
dd=[abs(tol72(KON,KOFF,1+h,Lc=L)-tol72(KON,KOFF,1-h,Lc=L))/(2*h) for L in Ls]
x=np.arange(4)
bars=a.bar(x,dr,color=[cols[int(L)] for L in Ls],alpha=0.85,width=0.62)
for xi,v in zip(x,dr):
    a.annotate(f'{v:.3f}',(xi,v),textcoords='offset points',xytext=(0,3),ha='center',
               fontsize=6.4,fontweight='bold')
a.set_xticks(x); a.set_xticklabels([f'{int(L):,}' for L in Ls])
a.set_xlabel('ligand concentration [L]  (nM)')
a.set_ylabel(r'dynamic range of Tol(72 h), $\tau\in[-2,+2]$')
a.set_ylim(0,0.285)
a2=a.twinx(); a2.grid(False); a2.spines['top'].set_visible(False)
a2.plot(x,dd,'o--',ms=4,lw=1.3,color=PINK)
a2.set_ylabel(r'$|\partial \mathrm{Tol}/\partial\tau|$ at $\tau=+1$',color=PINK,fontsize=7.2)
a2.tick_params(axis='y',colors=PINK,labelsize=6.5); a2.set_ylim(0,0.033)
a.annotate('reference',(2,dr[2]),textcoords='offset points',xytext=(0,16),ha='center',
           fontsize=6.2,color=ORANGE,fontweight='bold')
a.set_title('(c) 100 nM halves the signal',loc='left')
fig.savefig(_ROOT+'/figures/Fig5.png',dpi=300); fig.savefig(_ROOT+'/figures/Fig5.pdf')
print('saved')
