"""R1c: does enlarging the ABC design fix the resolution limit?
Nested design: draw ONE prior sample of size N_MAX per (tau_true, seed), compute
summary stats once, then evaluate n_prior in {1500, 6000, 24000} as prefixes.
Acceptance quantile q=0.05 held at the published value throughout."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, itertools
from multiprocessing import Pool
from sigma_core import *

TAU=np.round(np.arange(-0.4,1.21,0.2),2)
N_SEED=12; N_MAX=24000; NPRIORS=[1500,6000,24000]; Q=0.05
KON_T,KOFF_T=np.exp(-6.9),np.exp(-3.0)

def job(args):
    ti,tt,s=args
    s_obs=summary_stats(KON_T,KOFF_T,tt)
    rng=np.random.default_rng(900000+ti*997+s)
    th=sample_prior(N_MAX,rng)
    S=np.empty((N_MAX,5))
    for i in range(N_MAX):
        S[i]=summary_stats(th['kon'][i],th['koff'][i],th['tau'][i])
    d=discrepancy(S,s_obs)
    out={}
    for n in NPRIORS:
        k=max(1,int(round(Q*n)))
        idx=np.argsort(d[:n])[:k]
        out[n]=float(np.median(th['tau'][idx]))
    return ti,s,out

if __name__=='__main__':
    tasks=[(ti,tt,s) for ti,tt in enumerate(TAU) for s in range(N_SEED)]
    with Pool(2) as p: res=p.map(job,tasks,chunksize=1)
    hat={n:np.empty((len(TAU),N_SEED)) for n in NPRIORS}
    for ti,s,out in res:
        for n in NPRIORS: hat[n][ti,s]=out[n]
    summary={}
    print(f"{'n_prior':>8} {'accepted':>9} {'ceiling':>9} {'bias@tau=0':>11} {'Delta*':>8}")
    for n in NPRIORS:
        H=hat[n]; med=np.median(H,axis=1)
        rows=[]
        for gi in range(1,len(TAU)):
            gap=round(float(TAU[gi]-TAU[0]),2); ok=tot=0
            for a in range(len(TAU)-gi):
                A,B=H[a],H[a+gi]; ok+=int((A[:,None]<B[None,:]).sum()); tot+=A.size*B.size
            rows.append((gap,ok/tot))
        star=next((g for g,pp in rows if pp>=0.90),None)
        i0=int(np.argmin(np.abs(TAU-0.0)))
        summary[n]=dict(ceiling=float(med.max()),bias0=float(med[i0]-TAU[i0]),
                        delta_star=star,rows=rows,med=med.tolist())
        print(f"{n:>8} {int(Q*n):>9} {med.max():>+9.3f} {med[i0]-TAU[i0]:>+11.3f} {str(star):>8}")
        print("      P(gap): "+"  ".join(f"{g:.1f}:{pp:.2f}" for g,pp in rows))
    # ---- sensitivity of the summary statistics to tau ----
    print("\n=== 요약통계의 tau 민감도 (정규화, 유한차분) ===")
    taus=np.arange(-3,3.01,0.25); h=1e-3; sens=[]
    for t in taus:
        sp=summary_stats(KON_T,KOFF_T,t+h); sm=summary_stats(KON_T,KOFF_T,t-h)
        s0=summary_stats(KON_T,KOFF_T,t)
        sens.append(np.sqrt((((sp-sm)/(2*h))/(np.abs(s0)+1e-12))**2).sum())
    sens=np.array(sens); sens/=sens.max()
    for t,v in zip(taus[::2],sens[::2]): print(f"  tau={t:+.2f}  rel.sensitivity={v:.4f}")
    json.dump(dict(sweep={str(k):v for k,v in summary.items()},
                   tau_grid=TAU.tolist(),sens_tau=taus.tolist(),sens=sens.tolist()),
              open(DATA+'/results/r1c_summary.json','w'),indent=2)
    np.savez(DATA+'/results/r1c_sweep.npz',TAU=TAU,**{f'hat{n}':hat[n] for n in NPRIORS},
             sens_tau=taus,sens=sens)
    print("\nsaved r1c_summary.json / r1c_sweep.npz")
