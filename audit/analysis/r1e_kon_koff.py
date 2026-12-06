"""R1e: is the low-[L] recommendation robust across ligand binding parameters?
Hypothesis (E2 objection): the information optimum is set by receptor OCCUPANCY,
not by an absolute concentration, so a single 'standard' [L] cannot be right for
ligands spanning orders of magnitude in affinity."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys
from sigma_core import *

# prior-consistent grid: kon LogN(-6.9,1.5), koff LogN(-3.0,1.0)
KON=np.exp(np.linspace(-6.9-2.5*1.5,-6.9+2.5*1.5,11))
KOFF=np.exp(np.linspace(-3.0-2.5*1.0,-3.0+2.5*1.0,11))
LS=np.logspace(-2,4,49)      # 0.01 nM .. 10000 nM
h=1e-3

def dyn_range(kon,koff,L):
    return tol72(kon,koff,2.0,Lc=L)-tol72(kon,koff,-2.0,Lc=L)
def dtol_hi(kon,koff,L):
    return abs(tol72(kon,koff,1+h,Lc=L)-tol72(kon,koff,1-h,Lc=L))/(2*h)

Lstar_dr=np.zeros((len(KON),len(KOFF))); Lstar_hi=np.zeros_like(Lstar_dr)
KD=np.zeros_like(Lstar_dr); DRmax=np.zeros_like(Lstar_dr); DR100=np.zeros_like(Lstar_dr)
curves={}
for i,kon in enumerate(KON):
    for j,koff in enumerate(KOFF):
        dr=np.array([dyn_range(kon,koff,L) for L in LS])
        hi=np.array([dtol_hi(kon,koff,L) for L in LS])
        Lstar_dr[i,j]=LS[int(np.argmax(dr))]; Lstar_hi[i,j]=LS[int(np.argmax(hi))]
        KD[i,j]=koff/kon; DRmax[i,j]=dr.max()
        DR100[i,j]=dr[int(np.argmin(np.abs(LS-100.)))]
        if i%3==0 and j%3==0: curves[(i,j)]=(kon,koff,dr)
r=(Lstar_dr/KD).ravel()
print("=== 최적 농도 L* 와 해리상수 KD의 관계 ===")
print(f"  KD 범위          : {KD.min():.3g} ~ {KD.max():.3g} nM  ({KD.max()/KD.min():.3g}배)")
print(f"  L*(동적범위) 범위 : {Lstar_dr.min():.3g} ~ {Lstar_dr.max():.3g} nM ({Lstar_dr.max()/Lstar_dr.min():.3g}배)")
print(f"  L*/KD            : 중앙값 {np.median(r):.3f}, 사분위 {np.percentile(r,25):.3f}~{np.percentile(r,75):.3f}, "
      f"변동폭 {r.max()/r.min():.3g}배")
print(f"  => L*은 KD에 비례. 고정 농도 권고는 성립하지 않음.")
loss=DR100/DRmax
print(f"\n=== 표준 100 nM에서 잃는 신호 (DR(100nM)/DRmax) ===")
print(f"  중앙값 {np.median(loss):.3f}  |  최악 {loss.min():.3f}  |  50% 미만인 격자점 {100*np.mean(loss<0.5):.0f}%")

# 8 compounds: receptor occupancy at the published [L]=100 nM, using G-protein EC50
CPD=[("Sufentanil",1.30),("Cebranopadol",0.76),("Enkephalin",1.30),("Oliceridine",5.47),
     ("Fentanyl",9.55),("Morphine",21.0),("DAMGO",24.25),("Herkinorin",500.0)]
print("\n=== 발표된 [L]=100 nM에서 8개 화합물의 추정 점유율 (EC50_G 기준) ===")
for n,ec in CPD:
    occ=100.0/(100.0+ec); print(f"  {n:14s} EC50={ec:7.2f} nM   occupancy={occ:.3f}")
occs=np.array([100.0/(100.0+ec) for _,ec in CPD])
print(f"  => 8개 중 {int((occs>=0.8).sum())}개가 80% 이상 포화. EC50 범위 {max(e for _,e in CPD)/min(e for _,e in CPD):.0f}배")
np.savez(DATA+'/results/r1e.npz',KON=KON,KOFF=KOFF,LS=LS,Lstar_dr=Lstar_dr,Lstar_hi=Lstar_hi,
         KD=KD,DRmax=DRmax,DR100=DR100,
         **{f'c_{i}_{j}':np.concatenate(([k1,k2],d)) for (i,j),(k1,k2,d) in curves.items()})
json.dump(dict(ratio_med=float(np.median(r)),ratio_iqr=[float(np.percentile(r,25)),float(np.percentile(r,75))],
               KD_span=float(KD.max()/KD.min()),Lstar_span=float(Lstar_dr.max()/Lstar_dr.min()),
               ratio_span=float(r.max()/r.min()),loss_med=float(np.median(loss)),loss_min=float(loss.min()),
               frac_below_half=float(np.mean(loss<0.5)),
               occupancy={n:100.0/(100.0+ec) for n,ec in CPD}),open(DATA+'/results/r1e_summary.json','w'),indent=2)
print("\nsaved r1e.npz / r1e_summary.json")
