"""R7e: if the slowest downstream rate (recycling, k_r) sets the informative
window, then a SHORTER observation window should be more informative, because
over a short window recycling has not yet become rate-limiting.
Reports CRB SE(tau) (binding rates known, mult. noise c=10%) vs window length,
using summary statistics recomputed on the truncated window.
"""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import solve_closed_form, THETA_CELL, sigma
Z=1.2815515655446004; FAC=Z*np.sqrt(2.0); C=0.10
MU_KON,MU_KOFF=-6.9,-3.0

def stats(lkon,lkoff,tau,Tend,Lc,nt=400):
    ts=np.linspace(0.0,Tend,nt)
    Y=solve_closed_form(np.exp(lkon),np.exp(lkoff),THETA_CELL['k_p']*float(sigma(tau)),ts,THETA_CELL,Lc)
    fi=Y[:,3]; SG=1.0-fi; Tol=fi
    tgt=SG[0]-0.5*(SG[0]-SG[-1]); th=ts[int(np.argmin(np.abs(SG-tgt)))]
    return np.array([th,SG[int(0.9*nt):].mean(),np.trapezoid(Tol,ts),Tol.max(),(SG[1]-SG[0])/(ts[1]-ts[0])])

def se(tau,Tend,Lc,h=1e-4):
    base=np.array([MU_KON,MU_KOFF,tau],float); J=np.empty((5,3))
    for a in range(3):
        p=base.copy(); m=base.copy(); p[a]+=h; m[a]-=h
        J[:,a]=(np.log(np.abs(stats(*p,Tend,Lc)))-np.log(np.abs(stats(*m,Tend,Lc))))/(2*h)
    F=(J.T@J)/C**2
    return 1.0/np.sqrt(F[2,2]) if F[2,2]>0 else np.inf

HOURS=[2,4,6,12,24,48,72,120]
print("CRB SE(tau=0) and Delta* vs observation window  (binding rates known, c=10%)")
print(f"{'window h':>9}" + "".join(f"{'SE@'+str(int(L))+'nM':>12}{'D*':>7}" for L in (100,10)))
rows={}
for h in HOURS:
    T=h*3600.0; r=[]
    for L in (100.0,10.0):
        s=se(0.0,T,L); r.append(s)
    rows[str(h)]=[float(x) for x in r]
    print(f"{h:>9d}" + "".join(f"{x:>12.4f}{FAC*x:>7.2f}" for x in r))
b=min(HOURS,key=lambda h: rows[str(h)][0])
print(f"\nbest window at [L]=100 nM: {b} h  (SE={rows[str(b)][0]:.4f}, D*={FAC*rows[str(b)][0]:.2f})"
      f"  vs 72 h SE={rows['72'][0]:.4f}  -> {rows['72'][0]/rows[str(b)][0]:.1f}x improvement")
b2=min(HOURS,key=lambda h: rows[str(h)][1])
print(f"best window at [L]= 10 nM: {b2} h (SE={rows[str(b2)][1]:.4f}, D*={FAC*rows[str(b2)][1]:.2f})"
      f"  vs 72 h SE={rows['72'][1]:.4f}  -> {rows['72'][1]/rows[str(b2)][1]:.1f}x improvement")
json.dump(dict(hours=HOURS,rows=rows,cv=C),open(DATA+'/results/r7e_window.json','w'),indent=2)
print("\nsaved r7e_window.json")
