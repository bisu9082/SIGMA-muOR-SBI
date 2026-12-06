"""R1b: fine tau grid over the region where the published tau_hat values live,
so the rank-probability curve is MEASURED at the gaps the paper actually claims
(<0.5), not extrapolated. Also stores the real accepted Emax/Khalf draws."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys
from sigma_core import *
TAU=np.round(np.arange(-0.6,1.61,0.1),2); N_SEED=30
KON_T,KOFF_T=np.exp(-6.9),np.exp(-3.0)
hat=np.empty((len(TAU),N_SEED)); E=[]; K=[]
for i,tt in enumerate(TAU):
    s_obs=summary_stats(KON_T,KOFF_T,tt)
    for s in range(N_SEED):
        rng=np.random.default_rng(300000+i*1000+s)
        a=abc_run(s_obs,rng); hat[i,s]=np.median(a['tau'])
        if s<6: E.append(a['Emax']); K.append(a['Khalf'])
    print(f"tau={tt:+.2f} hat={np.median(hat[i]):+.3f} SD={hat[i].std(ddof=1):.3f}",flush=True)
E=np.concatenate(E); K=np.concatenate(K)
rows=[]
for gi in range(1,len(TAU)):
    gap=round(float(TAU[gi]-TAU[0]),2)
    ok=tot=0
    for a in range(len(TAU)-gi):
        A,B=hat[a],hat[a+gi]
        ok+=int((A[:,None]<B[None,:]).sum()); tot+=A.size*B.size
    rows.append((gap,ok/tot))
for g,p in rows[:12]: print(f"  gap={g:.1f} P={p:.3f}")
star=next((g for g,p in rows if p>=0.90),None)
print(f"Delta*(fine)={star}")
np.savez(DATA+'/results/r1b_fine.npz',tau=TAU,hat=hat,Emax=E,Khalf=K,rows=np.array(rows))
json.dump(dict(delta_star_fine=star,rows=rows),open(DATA+'/results/r1b_summary.json','w'),indent=2)
