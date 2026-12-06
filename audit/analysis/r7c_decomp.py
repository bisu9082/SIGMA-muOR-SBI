"""R7c: decompose the ~240-fold sensitivity collapse into
  (i) a reparameterisation factor  k_p * sigma'(tau) = k_p sigma(1-sigma)  -- MODEL-INDEPENDENT
 (ii) a mechanistic factor  dTol/dk_p,eff                                  -- model-dependent
Since tau enters ONLY via k_p,eff = k_p sigma(tau), the chain rule is exact:
  dTol/dtau = (dTol/dk_p,eff) * k_p * sigma(tau)(1-sigma(tau)).
Any model in which a ligand scalar acts through a bounded sigmoid transfer
inherits factor (i), whose decay is exp(-|tau|) in both tails.
"""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import solve_closed_form, THETA_CELL, sigma, T_END
MU_KON,MU_KOFF=-6.9,-3.0
kon,koff=np.exp(MU_KON),np.exp(MU_KOFF); kp=THETA_CELL['k_p']

def tol(kpe,Lc=100.0):
    return solve_closed_form(kon,koff,kpe,np.array([0.0,T_END]),THETA_CELL,Lc)[-1,3]

def d_dkpe(kpe,Lc,h=None):
    h=h or max(1e-9,1e-4*kpe)
    return (tol(kpe+h,Lc)-tol(kpe-h,Lc))/(2*h)

TAUS=np.array([-3,-2,-1,0,1,2,3],float)
print("exact chain-rule decomposition of dTol(72h)/dtau at [L]=100 nM\n")
print(f"{'tau':>6}{'sigma':>9}{'kp*s(1-s)':>12}{'dTol/dkpe':>12}{'dTol/dtau':>12}"
      f"{'repar.rel':>11}{'mech.rel':>10}{'total rel':>11}")
rows={}
for Lc in (100.0,10.0):
    if Lc!=100.0: print(f"\n[L]={Lc:g} nM")
    rec=[]
    for t in TAUS:
        s=float(sigma(t)); rp=kp*s*(1-s); kpe=kp*s
        dm=d_dkpe(kpe,Lc); dt=dm*rp
        rec.append(dict(tau=float(t),sigma=s,repar=rp,mech=float(dm),total=float(dt)))
    r0=rec[0]
    for r in rec:
        print(f"{r['tau']:>+6.1f}{r['sigma']:>9.4f}{r['repar']:>12.3e}{r['mech']:>12.4f}"
              f"{r['total']:>12.3e}{r['repar']/r0['repar']:>11.4f}{r['mech']/r0['mech']:>10.4f}"
              f"{r['total']/r0['total']:>11.5f}")
    rows[f"L{Lc:g}"]=rec
r=rows['L100']
print(f"\n[L]=100 nM, tau -3 -> +3:")
print(f"  reparameterisation factor falls {r[0]['repar']/r[-1]['repar']:.1f}x  (model-independent, = exp(6)/... )")
print(f"  mechanistic factor falls        {r[0]['mech']/r[-1]['mech']:.2f}x")
print(f"  product                         {r[0]['total']/r[-1]['total']:.1f}x")
print(f"  analytic bound on factor (i): sigma'(-3)/sigma'(+3) = 1 exactly (symmetric);")
print(f"  decay from the CENTRE: sigma'(0)/sigma'(3) = {0.25/(sigma(3)*(1-sigma(3))):.2f}x")
json.dump(rows,open(DATA+'/results/r7c_decomp.json','w'),indent=2)
print("\nsaved r7c_decomp.json")
