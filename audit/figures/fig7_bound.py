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
PUB=3.0   # half the 6-unit prior range of tau_bias
FAC=1.2815515655446004*np.sqrt(2.0)
A=json.load(open(DATA+'/results/r7a_crb.json')); W=json.load(open(DATA+'/results/r7e_window.json')); H=json.load(open(DATA+'/results/r7h_fix.json'))
fig,ax=plt.subplots(1,3,figsize=(7.2,2.75),constrained_layout=True,
                    gridspec_kw={'width_ratios':[1.08,1.0,1.0]})

# (a) CRB SE(tau) vs tau at three concentrations
a=ax[0]
taus=np.array(A['taus'],float)
for lab,key,c,mk in ((r'$[L]=100$ nM (reference)','L100',ORANGE,'o-'),
                     (r'$[L]=10$ nM','L10',PURPLE,'s-'),
                     (r'$[L]=1$ nM','L1',GREEN,'^-')):
    y=np.array([A['rec'][key][f'{t:g}']['se_fix'] for t in taus])
    a.plot(taus,FAC*y,mk,ms=3.2,lw=1.4,color=c,label=lab)
a.axhline(PUB,lw=1.4,color='k',ls='--')
a.text(-3.1,PUB*1.14,'half the prior range of $\\tau_{\\mathrm{bias}}$',fontsize=6.2)
a.axhspan(PUB,60,color='0.80',alpha=0.45,lw=0)
a.text(3.05,4.2,'bound exceeds half\nthe prior range',fontsize=6.0,ha='right',va='bottom',color='0.25')
a.set_yscale('log'); a.set_ylim(0.08,80); a.set_xlim(-3.2,3.2)
a.set_xlabel(r'true $\tau_{\mathrm{bias}}$')
a.set_ylabel(r'Cram\'er--Rao limit on $\Delta^{*}$' if False else r'Cramér–Rao limit on $\Delta^{*}$')
a.legend(loc='lower right',fontsize=6.0)
a.set_title('(a) Estimator-independent bound',loc='left')

# (b) Delta* vs observation window, BOTH error models
a=ax[1]
S=json.load(open(DATA+'/results/r8c_signal.json'))
hs=np.array([float(k) for k in S],float); order=np.argsort(hs); hs=hs[order]
dm=np.array([S[f'{h:g}']['d_mult'] for h in hs]); da=np.array([S[f'{h:g}']['d_add'] for h in hs])
a.plot(hs,dm,'o-',ms=3.4,lw=1.5,color=ORANGE,label='multiplicative error')
a.plot(hs,da,'s-',ms=3.4,lw=1.5,color=PURPLE,label='additive error')
a.axvspan(4,12,color=GREEN,alpha=0.13,lw=0)
a.text(6.9,2.3,'robust\nwindow',fontsize=6.0,color='#00664D',ha='center',va='top')
a.axvline(72,lw=1.2,color=PINK,ls=':')
a.annotate('reference\n72 h',(72,0.33),textcoords='offset points',xytext=(-4,0),
           ha='right',fontsize=6.2,color=PINK)
a.axhline(PUB,lw=1.2,color='k',ls='--')
a.text(0.23,4.55,'dashed: half the prior range of $\\tau_{\\mathrm{bias}}$',fontsize=6.0,ha='left')
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(0.2,140); a.set_ylim(0.28,5.2)
a.set_xticks([0.25,1,6,24,72]); a.set_xticklabels(['0.25','1','6','24','72'])
a.set_yticks([0.3,0.5,1,2,4]); a.set_yticklabels(['0.3','0.5','1','2','4'])
a.minorticks_off()
a.set_xlabel('observation window  (h)'); a.set_ylabel(r'$\Delta^{*}$ at $\tau=0$')
a.legend(loc='lower left',fontsize=6.0)
a.set_title('(b) 72 h is poor under both',loc='left')

# (c) artefact span by design, ABC, with bootstrap CI
a=ax[2]
keys=['D1_published','D2_short','D3_ladder','D4_combined']
labs=['100 nM\n72 h\n(reference)','100 nM\n6 h',r'$\times K_D$ ladder'+'\n72 h',r'$\times K_D$ ladder'+'\n6 h']
cols=[ORANGE,PINK,PURPLE,GREEN]
v=np.array([H['out'][k]['span'] for k in keys])
ci=np.array([H['out'][k]['ci'] for k in keys])
y=np.arange(4)[::-1]
a.barh(y,v,color=cols,alpha=0.88,height=0.6)
a.errorbar(v,y,xerr=[v-ci[:,0],ci[:,1]-v],fmt='none',ecolor='0.2',elinewidth=1.0,capsize=2.4)
for yi,vv in zip(y,v):
    a.annotate(f'{vv:.2f}',(vv,yi),textcoords='offset points',xytext=(6,0),va='center',
               fontsize=6.8,fontweight='bold')
a.axvline(0,lw=1.5,color='k',ls='--')
a.text(0.06,-0.42,'truth: 0',fontsize=6.4)
a.set_yticks(y); a.set_yticklabels(labs,fontsize=6.3)
a.set_xlim(0,3.8); a.set_xlabel(r'spurious span in $\hat{\tau}_{\mathrm{bias}}$')
a.grid(axis='y',alpha=0)
a.set_title('(c) Both changes are needed',loc='left')
fig.savefig(_ROOT+'/figures/Fig7.pdf'); fig.savefig(_ROOT+'/figures/Fig7.png')
print("Fig7 written")
