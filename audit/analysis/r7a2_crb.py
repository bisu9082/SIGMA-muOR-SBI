"""R7a (v2): Fisher information geometry of the 5-summary-statistic observable.
Reports (i) CRB with binding rates KNOWN (finite, interpretable),
(ii) the FIM eigenstructure showing the near-null compensation direction,
(iii) the nuisance inflation factor SE_profile/SE_fixed.
"""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import summary_stats
Z=1.2815515655446004; FAC=Z*np.sqrt(2.0)

def logstats(v, Lc):
    s = summary_stats(np.exp(v[0]), np.exp(v[1]), v[2], Lc=Lc)
    return np.log(np.abs(s))

def fim(lkon,lkoff,tau,Lc,c,h=1e-4):
    base=np.array([lkon,lkoff,tau],float); J=np.empty((5,3))
    for a in range(3):
        p=base.copy(); m=base.copy(); p[a]+=h; m[a]-=h
        J[:,a]=(logstats(p,Lc)-logstats(m,Lc))/(2*h)
    return (J.T@J)/c**2, J

MU_KON,MU_KOFF=-6.9,-3.0
TAUS=np.array([-3,-2,-1,-0.75,-0.5,0,0.5,1,2,3],float)
C=0.10
print(f"log-normal CV c = {C:.0%} on each summary statistic\n")
print(f"{'tau':>6}{'SE|kon,koff known':>20}{'D*':>7}{'cond(FIM)':>12}{'lam_min/lam_max':>18}{'SE_prof/SE_fix':>16}")
rec={}
for Lc in (100.0,10.0,1.0):
    print(f"\n[L] = {Lc:g} nM")
    rr={}
    for t in TAUS:
        F,J=fim(MU_KON,MU_KOFF,t,Lc,C)
        se_fix=1.0/np.sqrt(F[2,2])
        ev=np.linalg.eigvalsh(F); cond=ev[-1]/max(ev[0],1e-300)
        Ci=np.linalg.pinv(F); se_pro=np.sqrt(abs(Ci[2,2]))
        w,V=np.linalg.eigh(F); nullv=V[:,0]/np.abs(V[:,0]).max()
        rr[f"{t:g}"]=dict(se_fix=float(se_fix),se_pro=float(se_pro),cond=float(cond),
                          lam_min=float(ev[0]),lam_max=float(ev[-1]),nullvec=nullv.tolist())
        print(f"{t:>+6.2f}{se_fix:>20.4f}{FAC*se_fix:>7.2f}{cond:>12.2e}{ev[0]/ev[-1]:>18.2e}{se_pro/se_fix:>16.3g}")
    rec[f"L{Lc:g}"]=rr
# null direction at tau=0, [L]=100
F,J=fim(MU_KON,MU_KOFF,0.0,100.0,C); w,V=np.linalg.eigh(F)
nv=V[:,0]/V[:,2] if abs(V[2,0])>1e-12 else V[:,0]
print(f"\nnear-null eigenvector at tau=0, [L]=100 nM (normalised on tau component):")
print(f"   d(log kon) : d(log koff) : d(tau) = {nv[0]:+.4f} : {nv[1]:+.4f} : {nv[2]:+.4f}")
print(f"   lambda_min = {w[0]:.3e}   lambda_max = {w[-1]:.3e}   ratio = {w[0]/w[-1]:.2e}")
# information-optimal [L] from SE_fix, independent cross-check of 0.07 K_D
KD=np.exp(MU_KOFF-MU_KON)
Ls=np.logspace(np.log10(0.003*KD),np.log10(30*KD),60)
ses=[]
for L in Ls:
    F,_=fim(MU_KON,MU_KOFF,0.0,L,C); ses.append(1.0/np.sqrt(F[2,2]))
ses=np.array(ses); i=int(np.argmin(ses))
print(f"\nFisher-optimal concentration (tau=0): [L]* = {Ls[i]:.3g} nM, K_D = {KD:.3g} nM")
print(f"   [L]*/K_D = {Ls[i]/KD:.4f}   (occupancy {100*Ls[i]/(Ls[i]+KD):.1f}%)")
print(f"   SE at [L]* = {ses[i]:.4f} vs at 100 nM = {ses[np.argmin(np.abs(Ls-100))]:.4f}"
      f"  ({ses[np.argmin(np.abs(Ls-100))]/ses[i]:.1f}x worse)")
json.dump(dict(cv=C,taus=TAUS.tolist(),rec=rec,factor=FAC,KD=float(KD),
               Ls=Ls.tolist(),se_L=ses.tolist(),Lopt=float(Ls[i]),
               ratio_opt=float(Ls[i]/KD),nullvec=nv.tolist(),
               lam_ratio=float(w[0]/w[-1])),open(DATA+'/results/r7a_crb.json','w'),indent=2)
print("\nsaved r7a_crb.json")
