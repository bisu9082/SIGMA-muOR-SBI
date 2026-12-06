"""R7d: test the rate-limiting explanation of the sensitivity collapse.
Prediction: the collapse factor is set by how far k_p,eff sits ABOVE the slowest
downstream rate (k_e internalisation, k_r recycling). Raising k_e should move the
informative window to higher tau; lowering it should shrink the window.
If true, the collapse is a property of ANY series topology, not of the sigmoid.
"""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import solve_closed_form, THETA_CELL, sigma, T_END
MU_KON,MU_KOFF=-6.9,-3.0; kon,koff=np.exp(MU_KON),np.exp(MU_KOFF)
kp=THETA_CELL['k_p']

def dtol_dtau(tau,p,Lc=100.0,h=1e-5):
    f=lambda t: solve_closed_form(kon,koff,kp*float(sigma(t)),np.array([0.0,T_END]),p,Lc)[-1,3]
    return (f(tau+h)-f(tau-h))/(2*h)

TAUS=np.linspace(-3,3,25)
print("collapse factor |dTol/dtau|(-3) / |dTol/dtau|(+3) as k_e varies")
print(f"{'k_e (1/s)':>11}{'k_p/k_e':>9}{'collapse':>11}{'tau at 10% of max':>20}")
rows={}
for mult in (0.1,0.3,1.0,3.0,10.0,30.0):
    p=dict(THETA_CELL); p['k_e']=THETA_CELL['k_e']*mult
    d=np.array([abs(dtol_dtau(t,p)) for t in TAUS])
    thr=0.10*d.max(); idx=np.where(d>=thr)[0]
    tmax=TAUS[idx[-1]] if len(idx) else np.nan
    print(f"{p['k_e']:>11.4f}{kp/p['k_e']:>9.1f}{d[0]/d[-1]:>11.1f}{tmax:>+20.2f}")
    rows[f"ke_x{mult:g}"]=dict(k_e=p['k_e'],collapse=float(d[0]/d[-1]),tau10=float(tmax),
                               d=d.tolist())
print("\nsame, varying k_r (recycling):")
print(f"{'k_r (1/s)':>11}{'k_p/k_r':>9}{'collapse':>11}{'tau at 10% of max':>20}")
for mult in (0.1,1.0,10.0):
    p=dict(THETA_CELL); p['k_r']=THETA_CELL['k_r']*mult
    d=np.array([abs(dtol_dtau(t,p)) for t in TAUS])
    thr=0.10*d.max(); idx=np.where(d>=thr)[0]
    tmax=TAUS[idx[-1]] if len(idx) else np.nan
    print(f"{p['k_r']:>11.4f}{kp/p['k_r']:>9.1f}{d[0]/d[-1]:>11.1f}{tmax:>+20.2f}")
    rows[f"kr_x{mult:g}"]=dict(k_r=p['k_r'],collapse=float(d[0]/d[-1]),tau10=float(tmax))
# where does k_p,eff cross k_e ?
print(f"\nk_p,eff = k_p*sigma(tau);  k_e = {THETA_CELL['k_e']:g}, k_r = {THETA_CELL['k_r']:g}")
for t in (-3,-2.75,-2,-1,-0.75,0):
    print(f"  tau={t:>+6.2f}:  k_p,eff={kp*float(sigma(t)):.5f}  "
          f"= {kp*float(sigma(t))/THETA_CELL['k_e']:.1f} x k_e  = {kp*float(sigma(t))/THETA_CELL['k_r']:.1f} x k_r")
json.dump(dict(taus=TAUS.tolist(),rows=rows),open(DATA+'/results/r7d_ratelimit.json','w'),indent=2)
print("\nsaved r7d_ratelimit.json")
