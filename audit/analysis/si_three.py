import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np,json,sys
from multiprocessing import Pool
from sigma_core import *
# ---------- (1) SBC ----------
def sbc_job(i):
    rng=np.random.default_rng(600000+i)
    th0=sample_prior(1,rng)
    s_obs=summary_stats(th0['kon'][0],th0['koff'][0],th0['tau'][0])
    acc=abc_run(s_obs,rng)
    return int((acc['tau']<th0['tau'][0]).sum()), float(th0['tau'][0])
if __name__=='__main__':
    with Pool(2) as p: res=p.map(sbc_job,range(200),chunksize=4)
    ranks=np.array([r[0] for r in res]); K=75
    from scipy import stats as st
    u=(ranks+0.5)/(K+1)
    ks=st.kstest(u,'uniform')
    exp=len(ranks)/10; obs,_=np.histogram(u,bins=10,range=(0,1))
    chi=((obs-exp)**2/exp).sum(); pchi=1-st.chi2.cdf(chi,9)
    print("=== (1) Simulation-based calibration (L=200, K=75) ===")
    print(f"  rank 히스토그램(10구간): {obs.tolist()}  기대 {exp:.0f}")
    print(f"  KS vs Uniform: D={ks.statistic:.4f}, p={ks.pvalue:.4f}")
    print(f"  chi2(9) = {chi:.2f}, p = {pchi:.4f}")
    print(f"  평균 rank {ranks.mean():.1f} / {K} (기대 {K/2:.1f})  → "
          + ("보정 통과" if ks.pvalue>0.05 and pchi>0.05 else "보정 실패: 사후분포가 잘못 보정됨"))
    json.dump(dict(obs=obs.tolist(),ks_D=float(ks.statistic),ks_p=float(ks.pvalue),
                   chi2=float(chi),chi2_p=float(pchi),mean_rank=float(ranks.mean()),K=K,L=200),
              open(DATA+'/results/si_sbc.json','w'),indent=2)
    # ---------- (2) bootstrap CI on spurious spreads ----------
    print("\n=== (2) 가짜 폭의 부트스트랩 95% CI ===")
    A=np.load(DATA+'/results/r3.npz'); B=np.load(DATA+'/results/r3b.npz')
    rng=np.random.default_rng(7)
    out={}
    for nm,H in [('fixed 100 nM',A['fixed']),('occupancy-matched',A['matched']),
                 ('series 1-1000',B['series_fixed']),('series x K_D',B['series_KD'])]:
        bs=[]
        for _ in range(4000):
            idx=rng.integers(0,H.shape[1],H.shape[1])
            med=np.median(H[:,idx],axis=1); bs.append(med.max()-med.min())
        bs=np.array(bs); med0=np.median(H,axis=1); sp=med0.max()-med0.min()
        lo,hi=np.percentile(bs,[2.5,97.5])
        out[nm]=[float(sp),float(lo),float(hi)]
        print(f"  {nm:20s} {sp:.3f}  [{lo:.3f}, {hi:.3f}]  ({100*sp/6.0:.0f}% of prior range)")
    json.dump(out,open(DATA+'/results/si_spread_ci.json','w'),indent=2)
