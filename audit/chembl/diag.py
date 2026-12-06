import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json,re,collections,numpy as np
d=json.load(open(DATA+'/chembl/raw_activities.json'))
EXCL=re.compile(r'counterscreen|heterodimer|htr2a|image-based|binding affinity|displacement',re.I)
ARR=re.compile(r'arrestin|pathhunter|tango',re.I)
GPR=re.compile(r'gtp|camp|\bgi\b|g\s*protein|gtpgammas',re.I)
f=[a for a in d['EC50'] if a['molecule_chembl_id']=='CHEMBL231779']
print('펜타닐 EC50 레코드 총',len(f))
c=collections.Counter(); others=[]; arrs=[]
for a in f:
    t=a.get('assay_description') or ''
    if EXCL.search(t): c['EXCL']+=1
    elif ARR.search(t): c['arr']+=1; arrs.append(a)
    elif GPR.search(t): c['G']+=1
    else: c['OTHER']+=1; others.append(t[:120])
print(' 분류:',dict(c))
for t in others[:5]: print('   OTHER -',t)
for a in arrs[:5]:
    print('   ARR -',(a.get('assay_description') or '')[:100],'|',a.get('standard_value'),a.get('standard_units'),repr(a.get('standard_relation')))

print()
print('=== 경로별 Emax 분포 (짝지은 137종 중 Emax 확보분) ===')
P=json.load(open(DATA+'/chembl/paired.json'))
eg=[r['emaxG'] for r in P['all'] if r['emaxG']]
ea=[r['emaxA'] for r in P['all'] if r['emaxA']]
for nm,v in [('G protein',eg),('beta-arrestin',ea)]:
    v=np.array(v)
    print(f'  {nm:14s} n={len(v):3d}  중앙값={np.median(v):6.1f}%  IQR={np.percentile(v,25):5.1f}-{np.percentile(v,75):5.1f}  범위={v.min():.1f}-{v.max():.1f}')
both=[(r['mol'],r['emaxG'],r['emaxA']) for r in P['all'] if r['emaxG'] and r['emaxA']]
rat=np.array([a/g for _,g,a in both])
print(f'  양 경로 모두 확보: {len(both)}종, Emax_arr/Emax_G 중앙값={np.median(rat):.3f}, 범위={rat.min():.3f}-{rat.max():.3f}')
print(f'  => 동일 Emax 가정(비율=1)을 만족하는 종(0.9-1.1): {int(((rat>0.9)&(rat<1.1)).sum())}/{len(both)}')
