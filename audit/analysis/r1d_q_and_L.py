"""R1d: (A) decouple tolerance (q) from posterior sample size (k=q*n);
         (B) does the ligand concentration [L] move the information window?
E3: n-sweep at fixed q confounds tolerance shrinkage with sample size.
E4: the 240x information collapse is conditional on [L]=100 nM."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys
from multiprocessing import Pool
from sigma_core import *

TAU=np.round(np.arange(-0.4,1.21,0.2),2)   # 9 values, 0.2 spacing
N_SEED=10; N_MAX=12000
KON_T,KOFF_T=np.exp(-6.9),np.exp(-3.0)

def job(args):
    ti,tt,s=args
    s_obs=summary_stats(KON_T,KOFF_T,tt)
    rng=np.random.default_rng(550000+ti*811+s)
    th=sample_prior(N_MAX,rng)
    S=np.empty((N_MAX,5))
    for i in range(N_MAX):
        S[i]=summary_stats(th['kon'][i],th['koff'][i],th['tau'][i])
    d=discrepancy(S,s_obs)
    return ti,s,d.astype(np.float32),th['tau'].astype(np.float32)

def delta_star(H):
    rows=[]
    for gi in range(1,len(TAU)):
        gap=round(float(TAU[gi]-TAU[0]),2); ok=tot=0
        for a in range(len(TAU)-gi):
            A,B=H[a],H[a+gi]; ok+=int((A[:,None]<B[None,:]).sum()); tot+=A.size*B.size
        rows.append((gap,ok/tot))
    return next((g for g,p in rows if p>=0.90),None), rows

if __name__=='__main__':
    tasks=[(ti,tt,s) for ti,tt in enumerate(TAU) for s in range(N_SEED)]
    with Pool(2) as p: res=p.map(job,tasks,chunksize=1)
    D=np.empty((len(TAU),N_SEED,N_MAX),np.float32); T=np.empty_like(D)
    for ti,s,d,t in res: D[ti,s]=d; T[ti,s]=t

    print("=== (A) 허용오차(q) vs 사후표본수(k) 분리 ===")
    print(f"{'n_prior':>8}{'q':>8}{'k=q*n':>8}{'Delta*':>9}{'bias@0':>9}{'bias@1.2':>10}")
    combos=[(1500,0.05),(1500,0.01),(1500,0.20),(12000,0.00625),(12000,0.05),(12000,0.10)]
    out={}
    for n,q in combos:
        k=max(1,int(round(q*n)))
        H=np.empty((len(TAU),N_SEED))
        for ti in range(len(TAU)):
            for s in range(N_SEED):
                idx=np.argsort(D[ti,s,:n])[:k]
                H[ti,s]=np.median(T[ti,s,idx])
        ds,rows=delta_star(H); med=np.median(H,axis=1)
        i0=int(np.argmin(np.abs(TAU-0.0)))
        out[f"{n}_{q}"]=dict(n=n,q=q,k=k,delta_star=ds,bias0=float(med[i0]),
                             bias_hi=float(med[-1]-TAU[-1]),rows=rows)
        print(f"{n:>8}{q:>8.5g}{k:>8}{str(ds):>9}{med[i0]-TAU[i0]:>+9.3f}{med[-1]-TAU[-1]:>+10.3f}")

    print("\n=== (B) 리간드 농도 [L]이 정보창을 옮기는가 ===")
    taus=np.arange(-3,3.01,0.25); h=1e-3
    Ls=[1.0,10.0,100.0,1000.0]; sens={}
    for L in Ls:
        v=[]
        for t in taus:
            sp=summary_stats(KON_T,KOFF_T,t+h,Lc=L); sm=summary_stats(KON_T,KOFF_T,t-h,Lc=L)
            s0=summary_stats(KON_T,KOFF_T,t,Lc=L)
            v.append(np.sqrt((((sp-sm)/(2*h))/(np.abs(s0)+1e-12))**2).sum())
        v=np.array(v); sens[L]=v
        rng_ratio=v[0]/v[-1]
        # tau at which sensitivity falls to 10% of its value at tau=-3
        thr=0.10*v[0]; idx=np.where(v<thr)[0]
        tau_10=taus[idx[0]] if len(idx) else np.nan
        print(f"  [L]={L:>7.0f} nM  sens(-3)/sens(+3)={rng_ratio:>7.1f}x   "
              f"tau where sens<10% of max: {tau_10:+.2f}   abs sens@tau=+1: {v[np.argmin(abs(taus-1))]:.4g}")
    json.dump(dict(q_sweep=out,tau_grid=TAU.tolist(),L_list=Ls,
                   sens_tau=taus.tolist(),sens={str(L):sens[L].tolist() for L in Ls}),
              open(DATA+'/results/r1d_summary.json','w'),indent=2)
    np.savez(DATA+'/results/r1d.npz',TAU=TAU,sens_tau=taus,**{f'sens_{int(L)}':sens[L] for L in Ls})
    print("\nsaved r1d_summary.json / r1d.npz")
