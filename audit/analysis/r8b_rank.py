"""R8b: the 72 h tolerance trajectory is a RANK-ONE observable in
(log kon, log koff, tau) -- every time point carries the same relative
information, so curve SHAPE contains nothing about the ligand parameters.
Reason: the binding and phosphorylation modes equilibrate within minutes, after
which Tol(t) = (ligand-dependent amplitude) x (function of k_e, k_r only).
Question: at what window does the observable regain rank?"""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import solve_closed_form, build_A_b, THETA_CELL, sigma
MU_KON,MU_KOFF=-6.9,-3.0
def tolv(v,ts,Lc):
    return solve_closed_form(np.exp(v[0]),np.exp(v[1]),THETA_CELL['k_p']*float(sigma(v[2])),ts,THETA_CELL,Lc)[:,3]
def jac(ts,Lc,h=1e-4):
    base=np.array([MU_KON,MU_KOFF,0.0]); cols=[]
    for a in range(3):
        p=base.copy(); m=base.copy(); p[a]+=h; m[a]-=h
        cols.append((np.log(tolv(p,ts,Lc))-np.log(tolv(m,ts,Lc)))/(2*h))
    return np.column_stack(cols)

A,b=build_A_b(np.exp(MU_KON),np.exp(MU_KOFF),THETA_CELL['k_p']*0.5,THETA_CELL,100.0)
w=np.linalg.eigvals(A)
print("eigenvalues of A (1/s) and time constants:")
for ev in sorted(w.real):
    print(f"   lambda = {ev: .5e}   tau = {-1/ev/60:9.2f} min = {-1/ev/3600:7.3f} h")
print()
print(f"{'window':>12}{'s1':>11}{'s2/s1':>12}{'s3/s1':>12}{'eff. rank':>11}")
rows={}
for mins in (1,5,15,30,60,120,360,1440,4320):
    ts=np.linspace(mins*60/40,mins*60,40)
    J=jac(ts,100.0); s=np.linalg.svd(J,compute_uv=False)
    er=int((s/s[0]>1e-6).sum())
    lab=f"{mins} min" if mins<120 else f"{mins/60:.0f} h"
    rows[lab]=dict(s=s.tolist(),ratio2=float(s[1]/s[0]),ratio3=float(s[2]/s[0]),rank=er)
    print(f"{lab:>12}{s[0]:>11.4f}{s[1]/s[0]:>12.3e}{s[2]/s[0]:>12.3e}{er:>11d}")
json.dump(dict(eig=[float(x) for x in sorted(w.real)],rows=rows),open(DATA+'/results/r8b_rank.json','w'),indent=2)
print("\nsaved r8b_rank.json")
