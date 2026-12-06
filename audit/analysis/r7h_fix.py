"""R7h (capstone): does the prescription that the CRB analysis implies actually
remove the affinity artefact inside the SAME ABC pipeline?
Designs, all with true tau=0 for all 10 ligands (K_D 0.5-500 nM):
  D1  published:        [L]=100 nM, 72 h window
  D2  short window:     [L]=100 nM,  6 h window
  D3  K_D ladder:       [L]=0.03/0.3/3 x K_D, 72 h window
  D4  combined:         [L]=0.03/0.3/3 x K_D,  6 h window
Summary statistics recomputed on the truncated window; multi-concentration
designs concatenate the five statistics per concentration.
"""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from multiprocessing import Pool
from sigma_core import solve_closed_form, THETA_CELL, sigma, sample_prior

NT=400; NP=1500; K=75; NS=25
KD_LIST=np.logspace(np.log10(0.5),np.log10(500),10)
MU_KON,MU_KOFF,SD_KON,SD_KOFF=-6.9,-3.0,1.5,1.0
W=SD_KOFF**2/(SD_KOFF**2+SD_KON**2)
def pars(KD):
    d=np.log(KD)-(MU_KOFF-MU_KON)
    return np.exp(MU_KON-(1-W)*d), np.exp(MU_KOFF+W*d)

def stats(kon,koff,tau,Tend,Lc):
    ts=np.linspace(0.0,Tend,NT)
    Y=solve_closed_form(kon,koff,THETA_CELL['k_p']*float(sigma(tau)),ts,THETA_CELL,Lc)
    fi=Y[:,3]; SG=1.0-fi
    tgt=SG[0]-0.5*(SG[0]-SG[-1]); th=ts[int(np.argmin(np.abs(SG-tgt)))]
    return np.array([th,SG[int(0.9*NT):].mean(),np.trapezoid(fi,ts),fi.max(),(SG[1]-SG[0])/(ts[1]-ts[0])])

def vec(kon,koff,tau,Tend,Ls):
    return np.concatenate([stats(kon,koff,tau,Tend,L) for L in Ls])

DESIGNS={'D1_published':(72*3600.0,'fixed'),'D2_short':(6*3600.0,'fixed'),
         'D3_ladder':(72*3600.0,'ladder'),'D4_combined':(6*3600.0,'ladder')}

def job(a):
    name,i,s=a; Tend,mode=DESIGNS[name]; KD=KD_LIST[i]; kon,koff=pars(KD)
    Ls=[100.0] if mode=='fixed' else [0.03*KD,0.3*KD,3.0*KD]
    s_obs=vec(kon,koff,0.0,Tend,Ls)
    rng=np.random.default_rng(770000+hash(name)%9991*7+i*131+s)
    th=sample_prior(NP,rng)
    S=np.array([vec(th['kon'][k],th['koff'][k],th['tau'][k],Tend,Ls) for k in range(NP)])
    d=np.sqrt((((S-s_obs)/(np.abs(s_obs)+1e-12))**2).sum(axis=1))
    return name,i,float(np.median(th['tau'][np.argsort(d)[:K]]))

if __name__=='__main__':
    tasks=[(n,i,s) for n in DESIGNS for i in range(len(KD_LIST)) for s in range(NS)]
    with Pool(4) as p: res=p.map(job,tasks,chunksize=4)
    H={n:[[] for _ in KD_LIST] for n in DESIGNS}
    for n,i,v in res: H[n][i].append(v)
    out={}
    print(f"{'design':>14}{'span':>8}{'bootstrap 95% CI':>22}{'vs published span':>19}")
    rng=np.random.default_rng(5)
    for n in DESIGNS:
        med=np.array([np.median(x) for x in H[n]])
        A=np.array(H[n])
        bs=[]
        for _ in range(2000):
            idx=rng.integers(0,NS,(len(KD_LIST),NS))
            m=np.array([np.median(A[j][idx[j]]) for j in range(len(KD_LIST))])
            bs.append(m.max()-m.min())
        lo,hi=np.percentile(bs,[2.5,97.5]); sp=med.max()-med.min()
        out[n]=dict(span=float(sp),ci=[float(lo),float(hi)],med=med.tolist())
        print(f"{n:>14}{sp:>8.3f}   [{lo:>5.2f}, {hi:>5.2f}]{100*sp/1.85:>17.0f}%")
    json.dump(dict(KD=KD_LIST.tolist(),out=out,n_seed=NS),open(DATA+'/results/r7h_fix.json','w'),indent=2)
    print("\nsaved r7h_fix.json")
