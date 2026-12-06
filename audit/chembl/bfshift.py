import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json,math,numpy as np
P=json.load(open(DATA+'/chembl/paired.json')); R=P['all']
ref=next(r for r in R if r['mol']=='CHEMBL70')
def lt(r,use):     # log10 (Emax/EC50) per pathway -> transduction proxy
    eG=(r['emaxG'] if use and r['emaxG'] else 100.0)
    eA=(r['emaxA'] if use and r['emaxA'] else 100.0)
    return math.log10((eG/r['ecG'])/(eA/r['ecA']))
both=[r for r in R if r['emaxG'] and r['emaxA']]
print(f"양 경로 Emax 확보 화합물: {len(both)}")
bf_eq=np.array([lt(r,False)-lt(ref,False) for r in both])
bf_me=np.array([lt(r,True)-lt(ref,True)   for r in both])
sh=bf_me-bf_eq
print(f"  BF(동일가정) 범위 {bf_eq.min():+.2f}~{bf_eq.max():+.2f}  SD={bf_eq.std(ddof=1):.3f}")
print(f"  BF(Emax실측) 범위 {bf_me.min():+.2f}~{bf_me.max():+.2f}  SD={bf_me.std(ddof=1):.3f}")
print(f"  이동량 |Δ|: 중앙값 {np.median(abs(sh)):.3f}, 90퍼센타일 {np.percentile(abs(sh),90):.3f}, 최대 {abs(sh).max():.3f} log10")
print(f"  0.3 log10 (2배) 이상 이동: {int((abs(sh)>0.3).sum())}/{len(sh)} ({100*np.mean(abs(sh)>0.3):.0f}%)")
print(f"  부호가 바뀌는(편향 방향 역전) 화합물: {int(((bf_eq*bf_me)<0).sum())}/{len(sh)}")
from scipy import stats as st
rho=st.spearmanr(bf_eq,bf_me)
print(f"  두 BF의 순위상관 Spearman rho={rho.statistic:.3f}")
# rank changes
r1=st.rankdata(bf_eq); r2=st.rankdata(bf_me)
print(f"  순위 변동 중앙값 {np.median(abs(r1-r2)):.1f}계단, 최대 {abs(r1-r2).max():.0f}계단 (n={len(sh)})")
ratios=np.array([r['emaxA']/r['emaxG'] for r in both])
np.savez(DATA+'/chembl/bfshift.npz',bf_eq=bf_eq,bf_me=bf_me,sh=sh,ratios=ratios,
         emaxG=np.array([r['emaxG'] for r in both]),emaxA=np.array([r['emaxA'] for r in both]))
avail=dict(both_ge1=sum(1 for r in R if r['nG']>=1 and r['nA']>=1),
           G2=sum(1 for r in R if r['nG']>=2 and r['nA']>=1),
           A2=sum(1 for r in R if r['nG']>=1 and r['nA']>=2),
           both2=sum(1 for r in R if r['nG']>=2 and r['nA']>=2),
           g3a2=sum(1 for r in R if r['nG']>=3 and r['nA']>=2),
           both3=sum(1 for r in R if r['nG']>=3 and r['nA']>=3))
json.dump(dict(avail=avail,n_both_emax=len(both),
               shift_med=float(np.median(abs(sh))),shift_max=float(abs(sh).max()),
               frac_gt03=float(np.mean(abs(sh)>0.3)),sign_flip=int(((bf_eq*bf_me)<0).sum()),
               rho=float(rho.statistic),ratio_med=float(np.median(ratios)),
               n_equal_band=int(((ratios>0.9)&(ratios<1.1)).sum())),open(DATA+'/chembl/r6_summary.json','w'),indent=2)
print(avail)
