"""R8d: does the Cramer-Rao prediction match the pipeline's actual behaviour?
Run the ABC pipeline with 10% multiplicative noise on the observed summary
statistics (the same error model the CRB assumes) and measure Delta* empirically.
CRB predicts D* = 2.66 at 100 nM / 72 h and 0.49 at 100 nM / 6 h."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from multiprocessing import Pool
from sigma_core import solve_closed_form, THETA_CELL, sigma, sample_prior
NP=1500; K=75; NREP=40; C=0.10; NT=400
TAUS=[-1.0,-0.5,0.0,0.5,1.0,1.5,2.0,2.5]
MU_KON,MU_KOFF=-6.9,-3.0
def stats(kon,koff,tau,Tend,Lc):
    ts=np.linspace(0.0,Tend,NT)
    Y=solve_closed_form(kon,koff,THETA_CELL['k_p']*float(sigma(tau)),ts,THETA_CELL,Lc)
    fi=Y[:,3]; SG=1.0-fi
    tgt=SG[0]-0.5*(SG[0]-SG[-1]); th=ts[int(np.argmin(np.abs(SG-tgt)))]
    return np.array([th,SG[int(0.9*NT):].mean(),np.trapezoid(fi,ts),fi.max(),(SG[1]-SG[0])/(ts[1]-ts[0])])
def job(a):
    ti,Tend,r=a; tau=TAUS[ti]
    rng=np.random.default_rng(640000+ti*997+int(Tend)%7919+r*13)
    s=stats(np.exp(MU_KON),np.exp(MU_KOFF),tau,Tend,100.0)
    s_obs=s*np.exp(rng.normal(0,C,5))
    th=sample_prior(NP,rng)
    S=np.array([stats(th['kon'][k],th['koff'][k],th['tau'][k],Tend,100.0) for k in range(NP)])
    d=np.sqrt((((S-s_obs)/(np.abs(s_obs)+1e-12))**2).sum(axis=1))
    return ti,int(Tend),float(np.median(th['tau'][np.argsort(d)[:K]]))
if __name__=='__main__':
    T72=72*3600.0; T6=6*3600.0
    tasks=[(i,T,r) for i in range(len(TAUS)) for T in (T72,T6) for r in range(NREP)]
    with Pool(2) as p: res=p.map(job,tasks,chunksize=4)
    H={}
    for ti,T,v in res: H.setdefault((T,ti),[]).append(v)
    out={}
    for T,lab in ((int(T72),'72h'),(int(T6),'6h')):
        # pairwise ordering probability vs true gap
        gaps={}
        for i in range(len(TAUS)):
            for j in range(i+1,len(TAUS)):
                g=round(TAUS[j]-TAUS[i],2)
                a=np.array(H[(T,i)]); b=np.array(H[(T,j)])
                p_ok=float(np.mean(b[:,None]>a[None,:]))
                gaps.setdefault(g,[]).append(p_ok)
        gs=sorted(gaps); pr=[float(np.mean(gaps[g])) for g in gs]
        ds=None
        for g,p_ in zip(gs,pr):
            if p_>=0.90: ds=g; break
        out[lab]=dict(gaps=gs,p=pr,delta_star=ds)
        print(f"\n[{lab}] empirical P(correct order) vs true gap, 10% noise, n={NREP} runs/point")
        for g,p_ in zip(gs,pr): print(f"   gap {g:>4.1f} : P = {p_:.3f}")
        print(f"   empirical Delta* = {ds}")
    json.dump(dict(taus=TAUS,nrep=NREP,cv=C,out=out),open(DATA+'/results/r8d_noisyabc.json','w'),indent=2)
    print("\nsaved r8d_noisyabc.json")
