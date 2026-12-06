"""R3: how much apparent ligand-specific desensitization is produced by affinity
alone? All synthetic ligands share tau_true = 0 (no true difference in the
phosphorylation branch) and differ ONLY in K_D. Assay them (i) at the published
single concentration [L]=100 nM, and (ii) at matched sub-saturating occupancy
[L] = 0.07 K_D (the R1e prescription)."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys
from multiprocessing import Pool
from sigma_core import *

KD_LIST=np.logspace(np.log10(0.5),np.log10(500),10)
N_SEED=25; TAU_TRUE=0.0; RATIO=0.073
MU_KON,SD_KON=-6.9,1.5; MU_KOFF,SD_KOFF=-3.0,1.0
W=SD_KOFF**2/(SD_KOFF**2+SD_KON**2)          # split the K_D deviation between the two priors

def pars(KD):
    delta=np.log(KD)-(MU_KOFF-MU_KON)
    koff=np.exp(MU_KOFF+W*delta); kon=np.exp(MU_KON-(1-W)*delta)
    return kon,koff

def job(args):
    i,KD,mode,s=args
    kon,koff=pars(KD)
    L=100.0 if mode=='fixed' else RATIO*KD
    s_obs=summary_stats(kon,koff,TAU_TRUE,Lc=L)
    rng=np.random.default_rng(810000+i*1009+(0 if mode=='fixed' else 500)+s)
    th=sample_prior(1500,rng); S=np.empty((1500,5))
    for k in range(1500):
        S[k]=summary_stats(th['kon'][k],th['koff'][k],th['tau'][k],Lc=L)
    idx=np.argsort(discrepancy(S,s_obs))[:75]
    return i,mode,float(np.median(th['tau'][idx]))

if __name__=='__main__':
    tasks=[(i,KD,m,s) for i,KD in enumerate(KD_LIST) for m in ('fixed','matched') for s in range(N_SEED)]
    with Pool(2) as p: res=p.map(job,tasks,chunksize=1)
    H={'fixed':np.empty((len(KD_LIST),N_SEED)),'matched':np.empty((len(KD_LIST),N_SEED))}
    for i,m,v in res: pass
    cnt={'fixed':[0]*len(KD_LIST),'matched':[0]*len(KD_LIST)}
    for i,m,v in res:
        H[m][i,cnt[m][i]]=v; cnt[m][i]+=1
    print(f"{'K_D (nM)':>10}{'occ@100nM':>11}{'tau_hat (fixed)':>18}{'tau_hat (matched)':>19}")
    for i,KD in enumerate(KD_LIST):
        occ=100.0/(100.0+KD)
        print(f"{KD:>10.2f}{occ:>11.3f}{np.median(H['fixed'][i]):>+13.3f}±{H['fixed'][i].std(ddof=1):.3f}"
              f"{np.median(H['matched'][i]):>+14.3f}±{H['matched'][i].std(ddof=1):.3f}")
    out={}
    for m in ('fixed','matched'):
        med=np.median(H[m],axis=1)
        out[m]=dict(spread=float(med.max()-med.min()),sd=float(med.std(ddof=1)),
                    bias=float(np.median(med)),med=med.tolist())
        print(f"\n  {m:8s}: 겉보기 tau_hat 범위 = {med.max()-med.min():.3f}  (SD={med.std(ddof=1):.3f}, 중앙 {np.median(med):+.3f})")
    PUB_SPREAD=6.0   # prior range of tau_bias, U[-3,+3]
    print(f"\n  발표된 8종 tau_hat 범위 = {PUB_SPREAD:.2f}")
    print(f"  => 고정 100 nM에서 친화도만으로 생기는 가짜 범위가 발표 범위의 "
          f"{100*out['fixed']['spread']/PUB_SPREAD:.0f}%")
    print(f"  => 점유율 정합 시 가짜 범위는 {100*out['matched']['spread']/out['fixed']['spread']:.0f}%로 축소")
    json.dump(dict(KD=KD_LIST.tolist(),**out,pub_spread=PUB_SPREAD,ratio=RATIO),
              open(DATA+'/results/r3_summary.json','w'),indent=2)
    np.savez(DATA+'/results/r3.npz',KD=KD_LIST,fixed=H['fixed'],matched=H['matched'])
    print("saved r3_summary.json / r3.npz")
