"""R8a (v2): fair comparison at MATCHED number of observations (5 each), plus
the reason: is the relative sensitivity dlog Tol/dtau time-invariant? If so the
trajectory carries information only through replication, not through shape."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import solve_closed_form, summary_stats, THETA_CELL, sigma
FAC=1.2815515655446004*np.sqrt(2.0); C=0.10; MU_KON,MU_KOFF=-6.9,-3.0

def tolv(v,ts,Lc):
    return solve_closed_form(np.exp(v[0]),np.exp(v[1]),THETA_CELL['k_p']*float(sigma(v[2])),ts,THETA_CELL,Lc)[:,3]
def se(fun,tau,h=1e-4):
    base=np.array([MU_KON,MU_KOFF,tau],float); cols=[]
    for a in range(3):
        p=base.copy(); m=base.copy(); p[a]+=h; m[a]-=h
        cols.append((np.log(np.abs(fun(p)))-np.log(np.abs(fun(m))))/(2*h))
    J=np.column_stack(cols); F=(J.T@J)/C**2
    return (1.0/np.sqrt(F[2,2]) if F[2,2]>0 else np.inf)

print("MATCHED at 5 observations, c=10%, binding rates known\n")
print(f"{'design':>16}{'5 summaries':>13}{'D*':>7}{'5 traj points':>15}{'D*':>7}{'ratio':>8}")
res={}
for Tend,Lc,nm in ((72*3600.,100.,'100 nM, 72 h'),(72*3600.,10.,'10 nM, 72 h'),
                   (6*3600.,100.,'100 nM, 6 h'),(6*3600.,10.,'10 nM, 6 h')):
    ts5=np.linspace(Tend/5,Tend,5)
    a=se(lambda v: summary_stats(np.exp(v[0]),np.exp(v[1]),v[2],ts=np.linspace(0,Tend,400),Lc=Lc),0.0)
    b=se(lambda v: tolv(v,ts5,Lc),0.0)
    res[nm]=dict(summ=float(a),traj5=float(b))
    print(f"{nm:>16}{a:>13.4f}{FAC*a:>7.2f}{b:>15.4f}{FAC*b:>7.2f}{a/b:>8.2f}x")

# why: time-invariance of the relative sensitivity
print("\nrelative sensitivity  dlog Tol(t)/dtau  across the window (100 nM):")
for Tend,nm in ((72*3600.,'72 h'),(6*3600.,'6 h')):
    ts=np.linspace(Tend/12,Tend,12); h=1e-4
    p=np.array([MU_KON,MU_KOFF,h]); m=np.array([MU_KON,MU_KOFF,-h])
    d=(np.log(tolv(p,ts,100.))-np.log(tolv(m,ts,100.)))/(2*h)
    print(f"  {nm}: mean {d.mean():.4f}  SD {d.std(ddof=1):.4f}  CV {abs(d.std(ddof=1)/d.mean()):.4f}"
          f"  min/max {d.min():.4f}/{d.max():.4f}")
    res[nm+'_sens']=dict(mean=float(d.mean()),cv=float(abs(d.std(ddof=1)/d.mean())))
# effective rank of the trajectory Jacobian
ts=np.linspace(72*3600/50,72*3600,50); base=np.array([MU_KON,MU_KOFF,0.0]); h=1e-4; cols=[]
for a_ in range(3):
    p=base.copy(); m=base.copy(); p[a_]+=h; m[a_]-=h
    cols.append((np.log(tolv(p,ts,100.))-np.log(tolv(m,ts,100.)))/(2*h))
J=np.column_stack(cols); s=np.linalg.svd(J,compute_uv=False)
print(f"\nsingular values of the 50-point trajectory Jacobian: {np.round(s,4).tolist()}")
print(f"  s2/s1 = {s[1]/s[0]:.3e}   s3/s1 = {s[2]/s[0]:.3e}")
res['svd']=s.tolist()
json.dump(res,open(DATA+'/results/r8a_fulltraj.json','w'),indent=2); print("\nsaved")
