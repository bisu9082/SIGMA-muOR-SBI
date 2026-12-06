"""Profile-style practical identifiability: for each candidate tau, re-optimise (kon,koff)
within the prior support to match the reference summary statistics, and report both the
summary-statistic residual and the maximum trajectory discrepancy."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np,json,sys
from scipy.optimize import minimize
from sigma_core import *
KON0,KOFF0,TAU0,L=np.exp(-6.9),np.exp(-3.0),0.0,100.0
LB=np.array([-6.9-3*1.5,-3.0-3*1.0]); UB=np.array([-6.9+3*1.5,-3.0+3*1.0])
s_ref=summary_stats(KON0,KOFF0,TAU0,Lc=L)
Y_ref=solve_closed_form(KON0,KOFF0,THETA_CELL['k_p']*sigma(TAU0),TS)[:,3]
def obj(p,tau):
    p=np.clip(p,LB,UB); kon,koff=np.exp(p)
    return float(discrepancy(summary_stats(kon,koff,tau,Lc=L),s_ref))
print(f"{'tau':>6}{'summary resid':>16}{'max |dTol|':>14}{'rel.':>10}{'kon':>12}{'koff':>12}")
rows=[]
for tau in np.arange(-3,3.01,0.25):
    best=(1e9,None)
    for st in [(-6.9,-3.0),(-5.5,-2.2),(-8.3,-3.8),(-6.2,-2.6),(-7.6,-3.4),(-4.5,-1.5)]:
        r=minimize(obj,np.array(st),args=(tau,),method='Nelder-Mead',
                   options=dict(xatol=1e-10,fatol=1e-14,maxiter=6000,maxfev=6000))
        if r.fun<best[0]: best=(float(r.fun),np.exp(np.clip(r.x,LB,UB)))
    d,(kon,koff)=best
    Y=solve_closed_form(kon,koff,THETA_CELL['k_p']*sigma(tau),TS)[:,3]
    mx=float(np.max(np.abs(Y-Y_ref))); rel=mx/float(np.max(np.abs(Y_ref)))
    rows.append([float(tau),d,mx,rel,float(kon),float(koff)])
    print(f"{tau:>+6.2f}{d:>16.3e}{mx:>14.3e}{rel:>10.2e}{kon:>12.3e}{koff:>12.3e}")
r=np.array(rows)
good=r[r[:,1]<1e-6]
print(f"\n요약통계를 잔차 <1e-6 으로 재현하는 tau 구간: {good[:,0].min():+.2f} ~ {good[:,0].max():+.2f} ({len(good)}/{len(r)})")
print(f"  그 구간의 최대 궤적 차이: {good[:,2].max():.3e} Tol 단위 ({100*good[:,3].max():.4f}% of max Tol)")
print(f"  즉 tau가 {good[:,0].max()-good[:,0].min():.2f} 단위 움직여도 관측 궤적은 {100*good[:,3].max():.3f}% 이내로 동일")
json.dump(dict(rows=rows,tau_lo=float(good[:,0].min()),tau_hi=float(good[:,0].max()),
               max_traj=float(good[:,2].max()),max_rel=float(good[:,3].max())),
          open(DATA+'/results/si_profile.json','w'),indent=2)
