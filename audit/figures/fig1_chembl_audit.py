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
import matplotlib.pyplot as plt
BLUE,ORANGE,PURPLE,PINK,GREEN='#648FFF','#FE6100','#785EF0','#DC267F','#009E73'
D=np.load(DATA+'/chembl/bfshift.npz'); J=json.load(open(DATA+'/chembl/r6_summary.json')); A=J['avail']
fig,ax=plt.subplots(2,2,figsize=(7.2,5.9),constrained_layout=True)

# (a) availability cliff
a=ax[0,0]
lab=[r'$\geq$1 / $\geq$1',r'$\geq$2 / $\geq$1',r'$\geq$1 / $\geq$2',r'$\geq$2 / $\geq$2',
     r'$\geq$3 / $\geq$2',r'$\geq$3 / $\geq$3']
val=[A['both_ge1'],A['G2'],A['A2'],A['both2'],A['g3a2'],A['both3']]
cols=[BLUE]+[ORANGE]*2+[PINK]*3
b=a.bar(range(6),val,color=cols,alpha=0.88,width=0.66)
for i,v in enumerate(val):
    a.annotate(str(v),(i,v),textcoords='offset points',xytext=(0,3),ha='center',
               fontsize=7,fontweight='bold')
a.set_xticks(range(6)); a.set_xticklabels(lab,rotation=30,ha='right',fontsize=6.6)
a.set_xlabel('required records (G protein / '+r'$\beta$-arrestin)')
a.set_ylabel('compounds in ChEMBL')
a.set_yscale('log'); a.set_ylim(1,300)
a.annotate('a CV computed from\none record is not a\nmeasure of anything',(3,9),textcoords='offset points',
           xytext=(12,34),fontsize=6.3,color=PINK,
           arrowprops=dict(arrowstyle='->',lw=0.8,color=PINK))
a.set_title(r'(a) Only 9 $\mu$OR ligands have replicates in both pathways',loc='left')

# (b) Emax by pathway
a=ax[0,1]
eg,ea=D['emaxG'],D['emaxA']
bins=np.linspace(0,160,33)
a.hist(eg,bins=bins,color=BLUE,alpha=0.62,lw=0,label=f'G protein (median {np.median(eg):.0f}%)')
a.hist(ea,bins=bins,color=PINK,alpha=0.62,lw=0,label=f'$\\beta$-arrestin (median {np.median(ea):.0f}%)')
a.axvline(np.median(eg),color=BLUE,lw=1.3,ls='--'); a.axvline(np.median(ea),color=PINK,lw=1.3,ls='--')
a.set_xlabel(r'$E_{\max}$  (% of reference agonist)'); a.set_ylabel('compounds')
a.set_xlim(0,160); a.set_ylim(0,31); a.legend(loc='upper right')
a.set_title(r'(b) $\beta$-arrestin $E_{\max}$ is systematically lower',loc='left')

# (c) ratio vs the equal-Emax assumption
a=ax[1,0]
r=D['ratios']
a.hist(r,bins=np.linspace(0,2.0,41),color='0.62',lw=0)
a.axvspan(0.9,1.1,color=GREEN,alpha=0.30,lw=0)
a.axvline(np.median(r),color=PINK,lw=1.4)
a.annotate(f'median {np.median(r):.2f}',(np.median(r),13.5),textcoords='offset points',
           xytext=(6,0),fontsize=6.6,color=PINK,va='center')
a.annotate(f"equal-$E_{{\\max}}$ assumption holds\nfor {J['n_equal_band']}/124 compounds",
           (1.0,16.2),textcoords='offset points',xytext=(26,8),fontsize=6.4,color='#00664D',
           arrowprops=dict(arrowstyle='->',lw=0.8,color='#00664D'))
a.set_xlabel(r'$E_{\max}^{\beta\mathrm{-arr}} / E_{\max}^{\mathrm{G}}$')
a.set_ylabel('compounds'); a.set_xlim(0,2.0); a.set_ylim(0,22)
a.set_title('(c) The assumption fails in 105 of 124',loc='left')

# (d) BF: assumed-equal vs measured Emax
a=ax[1,1]
x,y=D['bf_eq'],D['bf_me']
flip=(x*y)<0
a.axhspan(-2,0,xmin=0.5,color=ORANGE,alpha=0.09,lw=0)
a.axhspan(0,2,xmax=0.5,color=ORANGE,alpha=0.09,lw=0)
a.plot([-2,2],[-2,2],ls='--',lw=0.9,color='0.45')
a.axhline(0,lw=0.7,color='0.4'); a.axvline(0,lw=0.7,color='0.4')
a.scatter(x[~flip],y[~flip],s=15,color=BLUE,alpha=0.70,lw=0)
a.scatter(x[flip],y[flip],s=22,color=ORANGE,alpha=0.95,lw=0,
          label=f'bias direction reverses ({int(flip.sum())}/124)')
a.set_xlabel(r'bias factor, equal $E_{\max}$ assumed'); a.set_ylabel(r'bias factor, measured $E_{\max}$')
a.set_xlim(-1.8,1.8); a.set_ylim(-1.8,1.8); a.legend(loc='upper left')
a.text(0.97,0.06,f"median shift {J['shift_med']:.2f} log$_{{10}}$\nSpearman $\\rho$ = {J['rho']:.2f}",
       transform=a.transAxes,ha='right',fontsize=6.5,color='0.25')
a.set_title('(d) One in five ligands changes sign',loc='left')
fig.savefig(_ROOT+'/figures/Fig1.png',dpi=300); fig.savefig(_ROOT+'/figures/Fig1.pdf')
print('saved')
