"""R3b: can a concentration SERIES break the affinity/tau degeneracy?
Same zero-bias synthetic ligands. s_obs is now the concatenation of the five
summary statistics measured at several [L]; the ABC simulates the same design."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys
from multiprocessing import Pool
from sigma_core import *
KD_LIST=np.logspace(np.log10(0.5),np.log10(500),10)
N_SEED=25; TAU_TRUE=0.0
MU_KON,SD_KON=-6.9,1.5; MU_KOFF,SD_KOFF=-3.0,1.0
W=SD_KOFF**2/(SD_KOFF**2+SD_KON**2)
def pars(KD):
    delta=np.log(KD)-(MU_KOFF-MU_KON)
    return np.exp(MU_KON-(1-W)*delta), np.exp(MU_KOFF+W*delta)
ARMS={'series_fixed':[1.,10.,100.,1000.],      # fixed ladder, ligand-independent
      'series_KD':None}                         # ligand-specific ladder: 0.03,0.3,3 x K_D
def conc(arm,KD):
    return ARMS[arm] if ARMS[arm] else [0.03*KD,0.3*KD,3.0*KD]
def stack(kon,koff,tau,Ls):
    return np.concatenate([summary_stats(kon,koff,tau,Lc=L) for L in Ls])
def job(a):
    i,KD,arm,s=a
    kon,koff=pars(KD); Ls=conc(arm,KD)
    s_obs=stack(kon,koff,TAU_TRUE,Ls)
    rng=np.random.default_rng(930000+i*1013+(0 if arm=='series_fixed' else 400)+s)
    th=sample_prior(1500,rng); S=np.empty((1500,5*len(Ls)))
    for k in range(1500): S[k]=stack(th['kon'][k],th['koff'][k],th['tau'][k],Ls)
    idx=np.argsort(discrepancy(S,s_obs))[:75]
    return i,arm,float(np.median(th['tau'][idx]))
if __name__=='__main__':
    tasks=[(i,KD,arm,s) for i,KD in enumerate(KD_LIST) for arm in ARMS for s in range(N_SEED)]
    with Pool(2) as p: res=p.map(job,tasks,chunksize=1)
    H={a:np.empty((len(KD_LIST),N_SEED)) for a in ARMS}; c={a:[0]*len(KD_LIST) for a in ARMS}
    for i,a,v in res: H[a][i,c[a][i]]=v; c[a][i]+=1
    prev=json.load(open(DATA+'/results/r3_summary.json'))
    print(f"{'K_D (nM)':>10}{'fixed 100nM':>14}{'occ-matched':>14}{'series 1-1000':>15}{'series xK_D':>14}")
    for i,KD in enumerate(KD_LIST):
        print(f"{KD:>10.2f}{prev['fixed']['med'][i]:>+14.3f}{prev['matched']['med'][i]:>+14.3f}"
              f"{np.median(H['series_fixed'][i]):>+15.3f}{np.median(H['series_KD'][i]):>+14.3f}")
    out={}
    for a in ARMS:
        med=np.median(H[a],axis=1)
        out[a]=dict(spread=float(med.max()-med.min()),sd=float(med.std(ddof=1)),med=med.tolist())
    print(f"\n  겉보기 tau_hat 범위 (진짜 차이 = 0):")
    print(f"    고정 100 nM        : {prev['fixed']['spread']:.3f}")
    print(f"    점유율 정합 단일농도: {prev['matched']['spread']:.3f}")
    print(f"    농도계열 1-1000 nM : {out['series_fixed']['spread']:.3f}")
    print(f"    농도계열 x K_D     : {out['series_KD']['spread']:.3f}")
    print(f"\n  prior range (6 units) fraction: 고정 {100*prev['fixed']['spread']/6.0:.0f}% / "
          f"계열(고정) {100*out['series_fixed']['spread']/6.0:.0f}% / 계열(K_D) {100*out['series_KD']['spread']/6.0:.0f}%")
    json.dump(out,open(DATA+'/results/r3b_summary.json','w'),indent=2); np.savez(DATA+'/results/r3b.npz',KD=KD_LIST,**H)
    print("saved")
