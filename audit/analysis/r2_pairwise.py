"""R2: pairwise resolvability of the eight published tau_hat values.
Treat each reported tau_hat (Table 1) as the true value, regenerate s_obs from
the model, re-run the published ABC design with independent seeds, and count how
often the pairwise ordering is recovered. Per descriptor-audit Step 0b: the gate
is applied to the DIFFERENCES, which is what the paper's rank-order claim rests on."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, itertools
from sigma_core import *

CPD = [("Sufentanil",-0.44,-1.20),("Herkinorin",0.60,-0.42),("Oliceridine",0.64,-0.50),
       ("Fentanyl",0.64,-0.50),("DAMGO",0.86,-0.67),("Morphine",0.86,0.00),
       ("Cebranopadol",0.90,-0.09),("Enkephalin",1.41,1.64)]
N_SEED=40
KON_T,KOFF_T=np.exp(-6.9),np.exp(-3.0)

hats={}
for i,(nm,th,bf) in enumerate(CPD):
    s_obs=summary_stats(KON_T,KOFF_T,th)
    h=[]
    for s in range(N_SEED):
        rng=np.random.default_rng(700000+i*1000+s)
        h.append(np.median(abc_run(s_obs,rng)['tau']))
    hats[nm]=np.array(h)
    print(f"{nm:14s} tau_published={th:+.2f}  re-inferred med={np.median(h):+.3f}  SD={np.std(h,ddof=1):.3f}",flush=True)

print("\n=== 28쌍 순위 복원 확률 (P(correct order)) ===")
rows=[]
for (na,ta,_),(nb,tb,_) in itertools.combinations(CPD,2):
    A,B=hats[na],hats[nb]
    gap=tb-ta
    p=float((A[:,None]<B[None,:]).mean()) if gap>0 else (0.5 if gap==0 else float((A[:,None]>B[None,:]).mean()))
    rows.append((na,nb,abs(gap),p))
rows.sort(key=lambda r:-r[2])
res_ok=sum(1 for *_ ,p in [(r[0],r[1],r[2],r[3]) for r in rows] if p>=0.90)
for na,nb,g,p in rows:
    flag="OK " if p>=0.90 else ("~  " if p>=0.75 else "X  ")
    print(f"  {flag} {na:13s} vs {nb:13s} gap={g:.2f}  P={p:.3f}")
n_res=sum(1 for *_,p in rows if p>=0.90)
print(f"\n  해상 가능(P>=0.90): {n_res}/28 쌍   |  0.75~0.90: {sum(1 for *_,p in rows if 0.75<=p<0.90)}/28  |  <0.75: {sum(1 for *_,p in rows if p<0.75)}/28")

# Spearman of published tau_hat vs BF, and of re-inferred medians vs BF
from scipy import stats as st
th_pub=np.array([c[1] for c in CPD]); bf=np.array([c[2] for c in CPD])
re_med=np.array([np.median(hats[c[0]]) for c in CPD])
print(f"\n  published tau_hat vs BF : Pearson r={st.pearsonr(th_pub,bf)[0]:.3f} (p={st.pearsonr(th_pub,bf)[1]:.3f})  Spearman rho={st.spearmanr(th_pub,bf)[0]:.3f} (p={st.spearmanr(th_pub,bf)[1]:.3f})")
json.dump(dict(pairs=[(a,b,g,p) for a,b,g,p in rows], n_resolvable=n_res,
               reinferred={k:[float(np.median(v)),float(np.std(v,ddof=1))] for k,v in hats.items()}),
          open(DATA+'/results/r2_summary.json','w'),indent=2)
np.savez(DATA+'/results/r2_results.npz',**{k:v for k,v in hats.items()})
print("saved r2_summary.json / r2_results.npz")
