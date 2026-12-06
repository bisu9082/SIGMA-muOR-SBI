import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json,numpy as np,matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
 'axes.titlesize':8.6,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':6.5,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':0.8,'axes.axisbelow':True,'axes.grid':True,'grid.linewidth':0.5,
 'grid.alpha':0.4,'legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight',
 'savefig.pad_inches':0.05})
import matplotlib.pyplot as plt
BLUE,ORANGE,PURPLE,PINK,GREEN='#648FFF','#FE6100','#785EF0','#DC267F','#009E73'
A=json.load(open(DATA+'/results/r3_summary.json')); B=json.load(open(DATA+'/results/r3b_summary.json'))
D=np.load(DATA+'/results/r3.npz'); D2=np.load(DATA+'/results/r3b.npz'); KD=np.array(A['KD'])
PUB=1.85
P=json.load(open(DATA+'/results/r7g_project.json'))
AL=json.load(open(DATA+'/results/r7f_alloc.json'))
fig,ax=plt.subplots(1,3,figsize=(7.2,2.75),constrained_layout=True,
                    gridspec_kw={'width_ratios':[1.30,0.95,1.0]})

a=ax[0]
series=[('fixed [L] = 100 nM (reference)',np.array(A['fixed']['med']),D['fixed'],ORANGE,'o-'),
        (r'occupancy-matched, $[L]=0.07K_D$',np.array(A['matched']['med']),D['matched'],PINK,'s-'),
        (r'series 1–1000 nM',np.array(B['series_fixed']['med']),D2['series_fixed'],PURPLE,'^-'),
        (r'series $0.03/0.3/3\times K_D$',np.array(B['series_KD']['med']),D2['series_KD'],GREEN,'d-')]
a.axhspan(-0.44,1.41,color='0.80',alpha=0.45,lw=0)
a.text(0.56,1.30,'span of the 8 earlier $\\hat{\\tau}$',fontsize=6.2,color='0.35',va='top')
a.axhline(0,lw=1.5,color='k',ls='--')
a.text(330,0.07,'truth: $\\tau=0$ for every ligand',fontsize=6.5,ha='right')
for lab,med,raw,c,mk in series:
    sd=raw.std(axis=1,ddof=1)
    a.plot(KD,med,mk,ms=3.4,lw=1.4,color=c,label=lab)
    a.fill_between(KD,med-sd,med+sd,color=c,alpha=0.13,lw=0)
a.set_xscale('log'); a.set_xlabel(r'ligand $K_D$  (nM)')
a.set_ylabel(r'apparent $\hat{\tau}_{\mathrm{bias}}$')
a.set_ylim(-2.2,1.8); a.set_xlim(0.4,650)
a.legend(loc='lower left',fontsize=6.2)
a.set_title('(a) Affinity alone manufactures bias',loc='left')

a=ax[1]
names=['fixed 100 nM\n(reference)','occupancy-\nmatched',r'series''\n''1–1000 nM',r'series''\n'r'$\times K_D$']
vals=[A['fixed']['spread'],A['matched']['spread'],B['series_fixed']['spread'],B['series_KD']['spread']]
cols=[ORANGE,PINK,PURPLE,GREEN]
y=np.arange(4)[::-1]
a.barh(y,vals,color=cols,alpha=0.88,height=0.6)
for yi,v in zip(y,vals):
    a.annotate(f'{v:.2f}  ({100*v/PUB:.0f}%)',(v,yi),textcoords='offset points',xytext=(19,0),
               va='center',fontsize=6.6,fontweight='bold')
a.axvline(PUB,ls='--',lw=1.3,color='0.25')
a.text(PUB-0.06,3.40,f'earlier span\n{PUB:.2f}',fontsize=6.3,ha='right',va='top',color='0.25')
sp=[AL['out'][k]['span'] for k in ('kon-only','balanced','koff-only')]
a.plot([min(sp),max(sp)],[y[0],y[0]],lw=1.1,color='0.15',zorder=5)
a.plot([min(sp),max(sp)],[y[0],y[0]],'|',ms=5,color='0.15',zorder=5)
a.text(max(sp)+0.42,y[0]-0.42,f'range over $k_{{on}}/k_{{off}}$\nallocations: {min(sp):.2f}–{max(sp):.2f}',
       fontsize=5.9,color='0.15',va='top')
a.set_yticks(y); a.set_yticklabels(names,fontsize=6.5)
a.set_xlabel(r'spurious spread in $\hat{\tau}$  (true spread = 0)')
a.set_xlim(0,4.0); a.grid(axis='y',alpha=0)
a.set_title('(b) No design removes it',loc='left')
# (c) projection onto the 137 real ChEMBL ligands
a=ax[2]
pr=np.array(P['proj_in'])
a.hist(pr,bins=np.linspace(-2.0,1.4,26),color=BLUE,alpha=0.85,edgecolor='w',linewidth=0.4)
a.axvline(0,lw=1.5,color='k',ls='--')
a.annotate('truth: $\\tau=0$\nfor every ligand',(0,0.5),xycoords=('data','axes fraction'),
           textcoords='offset points',xytext=(5,0),fontsize=6.3,va='center')
q=np.percentile(pr,[5,95])
a.annotate('', xy=(q[0],0.86), xytext=(q[1],0.86), xycoords=('data','axes fraction'),
           arrowprops=dict(arrowstyle='<->',lw=1.0,color=PINK))
a.text(np.mean(q),0.955,f'5–95th pct: {q[1]-q[0]:.2f} units',transform=a.get_xaxis_transform(),
       ha='center',fontsize=6.4,color=PINK,fontweight='bold')
a.set_ylim(0,a.get_ylim()[1]*1.38)
a.set_xlabel(r'projected spurious $\hat{\tau}_{\mathrm{bias}}$  at 100 nM')
a.set_ylabel('ligands  (of 116)')
a.set_xlim(-2.1,1.5)
a.set_title('(c) Real ligand set',loc='left')
fig.savefig(_ROOT+'/figures/Fig2.png',dpi=300); fig.savefig(_ROOT+'/figures/Fig2.pdf')
print('saved')
