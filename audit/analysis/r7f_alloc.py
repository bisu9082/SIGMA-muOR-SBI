"""R7f: does the affinity artefact depend on HOW K_D variation is allocated
between k_on and k_off? Three allocations, same K_D ladder, same true tau=0.
Also: project the artefact function onto the 137 real ChEMBL ligands."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import summary_stats, sample_prior, discrepancy
MU_KON,MU_KOFF,SD_KON,SD_KOFF=-6.9,-3.0,1.5,1.0
KD_LIST=np.logspace(np.log10(0.5),np.log10(500),10); NS=15
W_BAL=SD_KOFF**2/(SD_KOFF**2+SD_KON**2)

def pars(KD,w):
    d=np.log(KD)-(MU_KOFF-MU_KON)
    return np.exp(MU_KON-(1-w)*d), np.exp(MU_KOFF+w*d)

def infer(kon,koff,L,seed):
    s_obs=summary_stats(kon,koff,0.0,Lc=L)
    rng=np.random.default_rng(seed); th=sample_prior(1500,rng)
    S=np.array([summary_stats(th['kon'][k],th['koff'][k],th['tau'][k],Lc=L) for k in range(1500)])
    return float(np.median(th['tau'][np.argsort(discrepancy(S,s_obs))[:75]]))

out={}
for name,w in (('koff-only',1.0),('balanced',W_BAL),('kon-only',0.0)):
    med=[]
    for i,KD in enumerate(KD_LIST):
        kon,koff=pars(KD,w)
        v=[infer(kon,koff,100.0,920000+int(w*7)*5000+i*101+s) for s in range(NS)]
        med.append(np.median(v))
    med=np.array(med); out[name]=dict(w=w,med=med.tolist(),span=float(med.max()-med.min()))
    print(f"{name:10s} (w_koff={w:.3f}): span={med.max()-med.min():.3f}  "
          f"tau_hat {med.min():+.2f} .. {med.max():+.2f}")
json.dump(dict(KD=KD_LIST.tolist(),out=out,n_seed=NS),open(DATA+'/results/r7f_alloc.json','w'),indent=2)
print("\nsaved r7f_alloc.json")
