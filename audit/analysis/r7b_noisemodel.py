"""R7b: is the information-optimal concentration an artefact of the noise model?
Compare multiplicative (relative, log-scale) vs additive (absolute) noise.
Additive: sigma_j = c * s_j(reference ligand at [L]=100 nM)  -> fixed absolute scale.
"""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import summary_stats
Z=1.2815515655446004; FAC=Z*np.sqrt(2.0)
MU_KON,MU_KOFF=-6.9,-3.0; KD=np.exp(MU_KOFF-MU_KON); C=0.10
SREF=np.abs(summary_stats(np.exp(MU_KON),np.exp(MU_KOFF),0.0,Lc=100.0))

def jacs(tau,Lc,h=1e-4):
    base=np.array([MU_KON,MU_KOFF,tau],float)
    Jl=np.empty((5,3)); Ja=np.empty((5,3))
    for a in range(3):
        p=base.copy(); m=base.copy(); p[a]+=h; m[a]-=h
        sp=summary_stats(np.exp(p[0]),np.exp(p[1]),p[2],Lc=Lc)
        sm=summary_stats(np.exp(m[0]),np.exp(m[1]),m[2],Lc=Lc)
        Ja[:,a]=(sp-sm)/(2*h)
        Jl[:,a]=(np.log(np.abs(sp))-np.log(np.abs(sm)))/(2*h)
    return Jl,Ja

def se(tau,Lc,kind):
    Jl,Ja=jacs(tau,Lc)
    if kind=='mult': F=(Jl.T@Jl)/C**2
    else:
        W=np.diag(1.0/(C*SREF)**2); F=Ja.T@W@Ja
    return 1.0/np.sqrt(F[2,2]) if F[2,2]>0 else np.inf

Ls=np.logspace(np.log10(0.001*KD),np.log10(20*KD),50)
res={}
for kind in ('mult','add'):
    s=np.array([se(0.0,L,kind) for L in Ls]); i=int(np.argmin(s))
    res[kind]=dict(Ls=Ls.tolist(),se=s.tolist(),Lopt=float(Ls[i]),ratio=float(Ls[i]/KD),
                   se_opt=float(s[i]),se_100=float(s[np.argmin(np.abs(Ls-100))]))
    print(f"{kind:5s}: [L]*={Ls[i]:.3g} nM  [L]*/K_D={Ls[i]/KD:.4f}  occ={100*Ls[i]/(Ls[i]+KD):.2f}%"
          f"  SE_opt={s[i]:.4f}  SE_100nM={s[np.argmin(np.abs(Ls-100))]:.4f}"
          f"  penalty={s[np.argmin(np.abs(Ls-100))]/s[i]:.1f}x")

print("\nDelta* (P=0.90, binding rates KNOWN, c=10%) by concentration, multiplicative noise:")
print(f"{'[L] nM':>9}{'[L]/K_D':>10}{'occ %':>8}{'SE(tau=0)':>11}{'D*':>7}{'D* vs 1.85 span':>18}")
for L in (100.0,30.0,10.0,3.0,1.0,0.3,0.15):
    s=se(0.0,L,'mult')
    print(f"{L:>9.2f}{L/KD:>10.4f}{100*L/(L+KD):>8.2f}{s:>11.4f}{FAC*s:>7.2f}"
          f"{'  '+('resolvable' if FAC*s<1.85 else 'NOT resolvable'):>18}")
json.dump(dict(KD=float(KD),cv=C,res=res,sref=SREF.tolist()),open(DATA+'/results/r7b_noise.json','w'),indent=2)
print("\nsaved r7b_noise.json")
