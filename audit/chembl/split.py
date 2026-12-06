"""E1: the G protein pathway pools cAMP and GTPgammaS assays, which differ in amplification.
Does the choice of sub-assay change the compound's apparent G protein potency?"""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json,re,collections,numpy as np
d=json.load(open(DATA+'/chembl/raw_activities.json'))
EXCL=re.compile(r'counterscreen|heterodimer|htr2a|image-based|binding affinity|displacement',re.I)
ARR=re.compile(r'arrestin|pathhunter|tango',re.I)
CAMP=re.compile(r'camp',re.I); GTP=re.compile(r'gtp',re.I)
rec=collections.defaultdict(lambda: collections.defaultdict(list))
for a in d['EC50']:
    t=a.get('assay_description') or ''
    if not t or EXCL.search(t) or ARR.search(t): continue
    v=a.get('standard_value'); u=a.get('standard_units'); rel=a.get('standard_relation')
    if v is None or u!='nM' or rel not in ('=',None): continue
    v=float(v)
    if not (0<v<=10000): continue
    sub='cAMP' if CAMP.search(t) else ('GTP' if GTP.search(t) else None)
    if sub: rec[a['molecule_chembl_id']][sub].append(v)
both={m:p for m,p in rec.items() if 'cAMP' in p and 'GTP' in p}
print(f"cAMP·GTPgammaS 양쪽 기록을 모두 가진 화합물: {len(both)}")
rat=[]
for m,p in both.items():
    gc=10**np.mean(np.log10(p['cAMP'])); gg=10**np.mean(np.log10(p['GTP']))
    rat.append(np.log10(gc/gg))
rat=np.array(rat)
print(f"  log10(EC50_cAMP / EC50_GTPgS): 중앙값 {np.median(rat):+.3f}, IQR {np.percentile(rat,25):+.3f}~{np.percentile(rat,75):+.3f}")
print(f"  |차이| > 0.3 log10 (2배): {int((np.abs(rat)>0.3).sum())}/{len(rat)} ({100*np.mean(np.abs(rat)>0.3):.0f}%)")
print(f"  |차이| > 0.7 log10 (5배): {int((np.abs(rat)>0.7).sum())}/{len(rat)} ({100*np.mean(np.abs(rat)>0.7):.0f}%)")
from scipy import stats as st
w=st.wilcoxon(rat)
print(f"  Wilcoxon(중앙=0): p={w.pvalue:.3g}  → cAMP 분석이 체계적으로 {'더 강한 역가' if np.median(rat)<0 else '더 약한 역가'}를 보고")
n=len(rec); nc=sum(1 for p in rec.values() if 'cAMP' in p); ng=sum(1 for p in rec.values() if 'GTP' in p)
print(f"\n  G단백 경로 기록 보유 화합물 {n}종 중 cAMP만 {nc-len(both)}, GTPgS만 {ng-len(both)}, 둘 다 {len(both)}")
json.dump(dict(n_both=len(both),median=float(np.median(rat)),
               iqr=[float(np.percentile(rat,25)),float(np.percentile(rat,75))],
               frac_gt03=float(np.mean(np.abs(rat)>0.3)),frac_gt07=float(np.mean(np.abs(rat)>0.7)),
               wilcoxon_p=float(w.pvalue),n_G=n,n_camp_only=nc-len(both),n_gtp_only=ng-len(both)),
          open(DATA+'/chembl/split_summary.json','w'),indent=2)
