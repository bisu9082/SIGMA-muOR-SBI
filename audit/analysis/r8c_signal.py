"""R8c: is the short window usable in practice?
(i) how much tolerance has developed by then (signal magnitude),
(ii) does the window recommendation survive an ADDITIVE error model, where a
small signal is penalised (the multiplicative model never penalises it)."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import solve_closed_form, summary_stats, THETA_CELL, sigma
FAC=1.2815515655446004*np.sqrt(2.0); C=0.10; MU_KON,MU_KOFF=-6.9,-3.0
kon,koff=np.exp(MU_KON),np.exp(MU_KOFF)
# additive noise scale fixed once, from the 72 h / 100 nM reference run
SREF=np.abs(summary_stats(kon,koff,0.0,ts=np.linspace(0,72*3600,400),Lc=100.0))

def stats(v,Tend,Lc,nt=400):
    ts=np.linspace(0.0,Tend,nt)
    Y=solve_closed_form(np.exp(v[0]),np.exp(v[1]),THETA_CELL['k_p']*float(sigma(v[2])),ts,THETA_CELL,Lc)
    fi=Y[:,3]; SG=1.0-fi
    tgt=SG[0]-0.5*(SG[0]-SG[-1]); th=ts[int(np.argmin(np.abs(SG-tgt)))]
    return np.array([th,SG[int(0.9*nt):].mean(),np.trapezoid(fi,ts),fi.max(),(SG[1]-SG[0])/(ts[1]-ts[0])])

def se(Tend,Lc,kind,h=1e-4):
    base=np.array([MU_KON,MU_KOFF,0.0]); Jl=[]; Ja=[]
    for a in range(3):
        p=base.copy(); m=base.copy(); p[a]+=h; m[a]-=h
        sp=stats(p,Tend,Lc); sm=stats(m,Tend,Lc)
        Ja.append((sp-sm)/(2*h)); Jl.append((np.log(np.abs(sp))-np.log(np.abs(sm)))/(2*h))
    if kind=='mult':
        J=np.column_stack(Jl); F=(J.T@J)/C**2
    else:
        J=np.column_stack(Ja); F=J.T@np.diag(1.0/(C*SREF)**2)@J
    return 1.0/np.sqrt(F[2,2]) if F[2,2]>0 else np.inf

print("signal size and resolution by window, [L]=100 nM\n")
print(f"{'window':>9}{'Tol at end':>12}{'% of 72 h':>11}{'D* mult':>10}{'D* add':>9}")
rows={}
for h in (0.25,0.5,1,2,4,6,12,24,48,72):
    T=h*3600.0
    tol=solve_closed_form(kon,koff,THETA_CELL['k_p']*0.5,np.array([0.0,T]),THETA_CELL,100.0)[-1,3]
    tol72=solve_closed_form(kon,koff,THETA_CELL['k_p']*0.5,np.array([0.0,72*3600.]),THETA_CELL,100.0)[-1,3]
    m=se(T,100.,'mult'); a=se(T,100.,'add')
    rows[str(h)]=dict(tol=float(tol),frac=float(tol/tol72),d_mult=float(FAC*m),d_add=float(FAC*a))
    lab=f"{h:g} h" if h>=1 else f"{h*60:g} min"
    print(f"{lab:>9}{tol:>12.4f}{100*tol/tol72:>10.1f}%{FAC*m:>10.2f}{FAC*a:>9.2f}")
best_m=min(rows,key=lambda k: rows[k]['d_mult']); best_a=min(rows,key=lambda k: rows[k]['d_add'])
print(f"\nbest window: multiplicative {best_m} h (D*={rows[best_m]['d_mult']:.2f}), "
      f"additive {best_a} h (D*={rows[best_a]['d_add']:.2f})")
print(f"72 h: D* mult {rows['72']['d_mult']:.2f}, add {rows['72']['d_add']:.2f}")
json.dump(rows,open(DATA+'/results/r8c_signal.json','w'),indent=2); print("saved r8c_signal.json")
