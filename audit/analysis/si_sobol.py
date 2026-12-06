"""Global variance-based sensitivity of the two quantities our conclusions rest on,
with respect to the seven fixed cell-type parameters (+-50% around nominal)."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np,json,sys
from sigma_core import *
from SALib.sample import saltelli
from SALib.analyze import sobol
NOM=dict(k_p=0.050,k_dp=0.005,k_beta=0.100,k_mbeta=0.020,k_e=0.003,k_r=0.001,c_beta=50.0)
NAMES=list(NOM)
prob={'num_vars':7,'names':NAMES,'bounds':[[0.5*NOM[n],1.5*NOM[n]] for n in NAMES]}
KON,KOFF=np.exp(-6.9),np.exp(-3.0); KD=KOFF/KON
X=saltelli.sample(prob,512,calc_second_order=False)
print("표본 수:",X.shape)
LS=np.logspace(-2,4,49)
Y1=np.empty(len(X)); Y2=np.empty(len(X))
for i,row in enumerate(X):
    p=dict(zip(NAMES,row))
    Y1[i]=tol72(KON,KOFF,2.0,p=p,Lc=100.0)-tol72(KON,KOFF,-2.0,p=p,Lc=100.0)
    dr=[tol72(KON,KOFF,2.0,p=p,Lc=L)-tol72(KON,KOFF,-2.0,p=p,Lc=L) for L in LS]
    Y2[i]=np.log10(LS[int(np.argmax(dr))]/KD)
S1=sobol.analyze(prob,Y1,calc_second_order=False,print_to_console=False)
S2=sobol.analyze(prob,Y2,calc_second_order=False,print_to_console=False)
print(f"\nY1 = Tol(72h) 동적범위 @100 nM   (평균 {Y1.mean():.4f}, SD {Y1.std(ddof=1):.4f})")
print(f"{'param':10s}{'S1':>9}{'ST':>9}")
for j,n in enumerate(NAMES): print(f"{n:10s}{S1['S1'][j]:>9.3f}{S1['ST'][j]:>9.3f}")
print(f"\nY2 = log10([L]*/K_D)   (평균 {Y2.mean():+.3f}, SD {Y2.std(ddof=1):.3f})")
print(f"{'param':10s}{'S1':>9}{'ST':>9}")
for j,n in enumerate(NAMES): print(f"{n:10s}{S2['S1'][j]:>9.3f}{S2['ST'][j]:>9.3f}")
json.dump(dict(names=NAMES,
  Y1=dict(mean=float(Y1.mean()),sd=float(Y1.std(ddof=1)),S1=[float(x) for x in S1['S1']],ST=[float(x) for x in S1['ST']]),
  Y2=dict(mean=float(Y2.mean()),sd=float(Y2.std(ddof=1)),S1=[float(x) for x in S2['S1']],ST=[float(x) for x in S2['ST']]),
  n_samples=int(X.shape[0])),open(DATA+'/results/si_sobol.json','w'),indent=2)
print("\nsaved si_sobol.json")
