import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json,re,math,collections,numpy as np
d=json.load(open(DATA+'/chembl/raw_activities.json'))

EXCL=re.compile(r'counterscreen|heterodimer|htr2a|image-based|binding affinity|displacement',re.I)
ARR=re.compile(r'arrestin|pathhunter|tango',re.I)
GPR=re.compile(r'gtp|camp|\bgi\b|g\s*protein|gtpgammas|gtp\W?s',re.I)

def pathway(desc):
    if not desc or EXCL.search(desc): return None
    if ARR.search(desc): return 'arr'
    if GPR.search(desc): return 'G'
    return None

def collect(stype):
    out=collections.defaultdict(lambda: collections.defaultdict(list))
    for a in d.get(stype,[]):
        p=pathway(a.get('assay_description'))
        if p is None: continue
        v=a.get('standard_value'); u=a.get('standard_units'); rel=a.get('standard_relation')
        if v is None: continue
        try: v=float(v)
        except: continue
        if v<=0: continue
        if stype=='EC50':
            if u!='nM' or rel not in ('=',None): continue
            if v>10000: continue           # paper's 10 uM filter
        else:
            if u not in ('%',None): continue
            if not (0<v<=200): continue
        out[a['molecule_chembl_id']][p].append((v,a.get('document_chembl_id')))
    return out

EC=collect('EC50')
EM=collect('Emax'); EF=collect('Efficacy')
for m,pp in EF.items():
    for p,vals in pp.items(): EM[m][p]+=vals

def gmean_cv(vals):
    l=np.log10([v for v,_ in vals])
    g=10**l.mean()
    cv=100*l.std(ddof=1)/abs(l.mean()) if len(l)>1 and abs(l.mean())>1e-9 else 0.0
    labs=len({doc for _,doc in vals if doc})
    return g,cv,len(l),labs

rows=[]
for m,pp in EC.items():
    if 'G' not in pp or 'arr' not in pp: continue
    gG,cvG,nG,labG=gmean_cv(pp['G']); gA,cvA,nA,labA=gmean_cv(pp['arr'])
    emG=np.median([v for v,_ in EM.get(m,{}).get('G',[])]) if EM.get(m,{}).get('G') else None
    emA=np.median([v for v,_ in EM.get(m,{}).get('arr',[])]) if EM.get(m,{}).get('arr') else None
    rows.append(dict(mol=m,ecG=gG,cvG=cvG,nG=nG,labG=labG,ecA=gA,cvA=cvA,nA=nA,labA=labA,
                     emaxG=emG,emaxA=emA))
print(f"짝지은 경로 데이터가 있는 화합물: {len(rows)}")
q=[r for r in rows if r['cvG']<=100 and r['cvA']<=100]
print(f"  CV<=100% 통과          : {len(q)}")
q2=[r for r in q if r['nG']>=2 and r['nA']>=2]
print(f"  경로별 기록 2건 이상    : {len(q2)}")
q3=[r for r in q2 if r['emaxG'] is not None and r['emaxA'] is not None]
print(f"  양 경로 Emax 확보       : {len(q3)}")
json.dump(dict(all=rows,qc=q2,emax=q3),open(DATA+'/chembl/paired.json','w'),indent=1)

# bias factor, morphine reference (CHEMBL70)
ref=next((r for r in rows if r['mol']=='CHEMBL70'),None)
print("\n모르핀(CHEMBL70) 참조:",{k:(round(v,3) if isinstance(v,float) else v) for k,v in ref.items()} if ref else "없음")
def bf(r,use_emax):
    eG = (r['emaxG'] if use_emax and r['emaxG'] else 100.0)
    eA = (r['emaxA'] if use_emax and r['emaxA'] else 100.0)
    return math.log10((eG/r['ecG'])/(eA/r['ecA']))
if ref:
    for label,use in [("Emax 동일 가정(논문 방식)",False),("Emax 실측 적용",True)]:
        b0=bf(ref,use)
        vals=[(r['mol'],bf(r,use)-b0) for r in q3]
        arr=np.array([v for _,v in vals])
        print(f"  {label}: n={len(vals)}  BF 범위 {arr.min():+.2f}~{arr.max():+.2f}  SD={arr.std(ddof=1):.3f}")
    # per-compound shift
    shifts=[(r['mol'],bf(r,True)-bf(ref,True)-(bf(r,False)-bf(ref,False))) for r in q3]
    s=np.array([v for _,v in shifts])
    print(f"  Emax 적용 시 BF 이동: 중앙값 {np.median(np.abs(s)):+.3f}, 최대 {np.abs(s).max():.3f} (log10 단위)")
