import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json, numpy as np, matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
 'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
 'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':7,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':0.8,'axes.axisbelow':True,'axes.grid':True,'grid.linewidth':0.5,
 'grid.alpha':0.4,'legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight',
 'savefig.pad_inches':0.05})
import matplotlib.pyplot as plt
BLUE,ORANGE,PURPLE,PINK,GREEN='#648FFF','#FE6100','#785EF0','#DC267F','#009E73'
J=json.load(open(DATA+'/results/r1c_summary.json')); D=np.load(DATA+'/results/r1c_sweep.npz')
NP=[1500,6000,24000]
dstar=[J['sweep'][str(n)]['delta_star'] for n in NP]
bias0=[J['sweep'][str(n)]['bias0'] for n in NP]
TAU=np.array(J['tau_grid'])
bias_hi=[J['sweep'][str(n)]['med'][-1]-TAU[-1] for n in NP]

RL=json.load(open(DATA+'/results/r7d_ratelimit.json'))
DC=json.load(open(DATA+'/results/r7c_decomp.json'))
TP=json.load(open(DATA+'/results/r9_topology.json'))
fig,axg=plt.subplots(2,2,figsize=(7.2,5.4),constrained_layout=True)
ax=axg.ravel()

# (a) design sweep: variance improves, bias does not
a=ax[0]
a.plot(NP,dstar,'o-',ms=4.5,lw=1.6,color=PURPLE,label=r'resolution $\Delta^*$')
a.set_xscale('log'); a.minorticks_off(); a.set_xticks(NP); a.set_xticklabels([f'{n:,}' for n in NP])
a.set_xlabel(r'ABC design size  $n_{\mathrm{prior}}$  ($q=0.05$ fixed)')
a.set_ylabel(r'resolution limit  $\Delta^*$',color=PURPLE)
a.tick_params(axis='y',colors=PURPLE); a.set_ylim(0,1.0)
for x,y in zip(NP,dstar): a.annotate(f'{y:.1f}',(x,y),textcoords='offset points',xytext=(0,7),
                                     ha='center',fontsize=6.8,color=PURPLE)
b=a.twinx(); b.grid(False)
b.plot(NP,np.abs(bias0),'s--',ms=4,lw=1.4,color=PINK,label=r'$|$bias$|$ at $\tau=0$')
b.plot(NP,np.abs(bias_hi),'^--',ms=4,lw=1.4,color=ORANGE,label=r'$|$bias$|$ at $\tau=1.2$')
b.set_ylabel(r'$|$recovery bias$|$',color='0.3'); b.set_ylim(0,0.55)
b.spines['top'].set_visible(False)
h1,l1=a.get_legend_handles_labels(); h2,l2=b.get_legend_handles_labels()
a.legend(h1+h2,l1+l2,loc='lower left',fontsize=6.4)
a.set_title('(a) More simulation halves the variance, not the bias',loc='left')

# (b) information content vs tau
a=ax[1]
st=D['sens_tau']; sv=D['sens']
a.semilogy(st,sv,'-',lw=1.8,color=BLUE)
a.axvspan(-3,-0.5,color='#009E73',alpha=0.10,lw=0)
a.axvspan(1.0,3,color=PINK,alpha=0.10,lw=0)
a.text(-2.9,0.0032,'G protein-biased:\ninformative',fontsize=6.4,color='#00664D',va='bottom')
a.text(2.9,0.42,'$\\beta$-arrestin-biased:\nforward map flat',
       fontsize=6.0,color=PINK,ha='right',va='top')
PUB=[-0.44,0.60,0.64,0.64,0.86,0.86,0.90,1.41]
for p in PUB: a.plot(p,0.0030,marker='v',ms=4.5,color=ORANGE,clip_on=False,zorder=5)
a.text(1.55,0.0046,'8 earlier $\\hat{\\tau}$',fontsize=6.4,color=ORANGE,ha='left')
a.set_xlabel(r'$\tau_{\mathrm{bias}}$'); a.set_ylabel(r'relative sensitivity of $s(\tau)$  (normalised)')
a.set_xlim(-3,3); a.set_ylim(3e-3,1.6)
a.set_title('(b) Information falls 240$\\times$ across the prior range',loc='left')
# (c) the collapse is set by the slowest downstream rate, not by the sigmoid
a=ax[2]
tt=np.array(DC['L100'])
tau_d=np.array([r['tau'] for r in DC['L100']])
rep=np.array([r['repar'] for r in DC['L100']]); mech=np.array([r['mech'] for r in DC['L100']])
rep=rep/rep[np.argmin(abs(tau_d+3))]; mech=mech/mech[np.argmin(abs(tau_d+3))]
a.semilogy(tau_d,rep,'o--',ms=3.6,lw=1.4,color=PURPLE,
           label=r"reparameterisation  $k_p\sigma'(\tau)$")
a.semilogy(tau_d,mech,'s-',ms=3.6,lw=1.6,color=ORANGE,
           label=r'mechanistic  $\partial\mathrm{Tol}/\partial k_{p,\mathrm{eff}}$')
a.semilogy(tau_d,rep*mech,'^-',ms=3.6,lw=1.8,color=BLUE,label=r'product $=\partial\mathrm{Tol}/\partial\tau$')
a.set_xlim(-3.2,3.2); a.set_ylim(3e-3,120)
a.set_xlabel(r'$\tau_{\mathrm{bias}}$'); a.set_ylabel(r'factor, relative to $\tau=-3$')
a.legend(loc='lower left',fontsize=5.9)
ins=a.inset_axes([0.60,0.70,0.37,0.27])
kr=np.array([RL['rows'][f'kr_x{m:g}']['k_r'] for m in (0.1,1.0,10.0)])
co=np.array([RL['rows'][f'kr_x{m:g}']['collapse'] for m in (0.1,1.0,10.0)])
ins.loglog(kr,co,'o-',ms=3,lw=1.2,color='#DC267F')
ins.set_xlabel(r'$k_r$ (s$^{-1}$)',fontsize=5.5,labelpad=1)
ins.set_ylabel('collapse',fontsize=5.5,labelpad=1)
ins.tick_params(labelsize=5,pad=1); ins.minorticks_off()
ins.set_xticks(kr); ins.set_xticklabels(['$10^{-4}$','$10^{-3}$','$10^{-2}$'])
ins.set_yticks([80,200,400]); ins.set_yticklabels(['80','200','400'])
a.set_title('(c) Rate limitation, not saturation',loc='left')
# (d) rank collapse across topologies
a=ax[3]
wins=['1 h','6 h','24 h','72 h']; x=np.arange(4)
styles={'A':(ORANGE,'o-','5-state (reference)'),'B':(PURPLE,'s-','two-step phosphorylation'),
        'D':(BLUE,'^-','arrestin-independent'),'C':(GREEN,'d--','no recycling ($k_r=0$)')}
for t in ('A','B','D','C'):
    c,mk,lab=styles[t]
    y=[TP['out'][t][w]['r2'] for w in wins]
    a.semilogy(x,y,mk,ms=3.6,lw=1.5,color=c,label=lab)
a.axhline(1e-6,lw=1.1,color='0.3',ls=':')
a.text(0.04,1.6e-6,'rank-deficiency threshold',fontsize=5.7,color='0.3')
a.set_xticks(x); a.set_xticklabels(wins,fontsize=7)
a.set_ylim(1e-13,1); a.set_xlim(-0.25,3.25)
a.set_xlabel('observation window'); a.set_ylabel(r'$s_{2}/s_{1}$')
a.legend(loc='lower left',fontsize=6.2)
a.set_title('(d) The collapse is not specific to this topology',loc='left')
fig.savefig(_ROOT+'/figures/Fig4.png',dpi=300); fig.savefig(_ROOT+'/figures/Fig4.pdf')
print('ok', sv[np.argmin(abs(st+3))]/sv[np.argmin(abs(st-3))])
