"""R9: is the rank-one collapse a property of THIS topology, or general?
Four desensitisation schemes, same ligand-specific scalar acting on the first
phosphorylation step, same 72 h readout (internalised / desensitised fraction).
For each: singular spectrum of the Jacobian of log(readout) wrt
(log kon, log koff, tau) over the window, and the sensitivity collapse.

  A  reference: R -> RL -> RLP -> RLP.beta -> Ri -> (recycle to R)
  B  two-step phosphorylation: RLP1 -> RLP2 before arrestin
  C  no recycling (k_r = 0): internalisation irreversible
  D  arrestin-independent internalisation: RLP -> Ri directly
"""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
from sigma_core import THETA_CELL as P, sigma
MU_KON,MU_KOFF=-6.9,-3.0; L=100.0

def build(topo,kon,koff,kpe):
    a=kon*L; kbc=P['k_beta']*P['c_beta']; ke=P['k_e']; kr=P['k_r']; kdp=P['k_dp']; kmb=P['k_mbeta']
    if topo=='A':
        A=np.array([[-(a+koff+kpe), kdp-a, -a, -a],
                    [ kpe, -(kdp+kbc), kmb, 0.],
                    [ 0., kbc, -(kmb+ke), 0.],
                    [ 0., 0., ke, -kr]])
        b=np.array([a,0.,0.,0.]); idx=3
    elif topo=='C':
        A=np.array([[-(a+koff+kpe), kdp-a, -a, -a],
                    [ kpe, -(kdp+kbc), kmb, 0.],
                    [ 0., kbc, -(kmb+ke), 0.],
                    [ 0., 0., ke, 0.]])
        b=np.array([a,0.,0.,0.]); idx=3
    elif topo=='D':
        A=np.array([[-(a+koff+kpe), kdp-a, -a],
                    [ kpe, -(kdp+ke), 0.],
                    [ 0., ke, -kr]])
        b=np.array([a,0.,0.]); idx=2
    elif topo=='B':
        kp2=0.02
        A=np.array([[-(a+koff+kpe), kdp-a, -a, -a, -a],
                    [ kpe, -(kdp+kp2), 0., 0., 0.],
                    [ 0., kp2, -(kdp+kbc), kmb, 0.],
                    [ 0., 0., kbc, -(kmb+ke), 0.],
                    [ 0., 0., 0., ke, -kr]])
        b=np.array([a,0.,0.,0.,0.]); idx=4
    return A,b,idx

def readout(topo,v,ts):
    kpe=P['k_p']*float(sigma(v[2]))
    A,b,idx=build(topo,np.exp(v[0]),np.exp(v[1]),kpe)
    w,V=np.linalg.eig(A); Vi=np.linalg.inv(V); c=Vi@b
    E=(np.exp(np.outer(ts,w))-1.0)/w
    return np.real((E*c)@V.T)[:,idx]

def jac(topo,ts,h=1e-4):
    base=np.array([MU_KON,MU_KOFF,0.0]); cols=[]
    for a_ in range(3):
        p=base.copy(); m=base.copy(); p[a_]+=h; m[a_]-=h
        cols.append((np.log(np.abs(readout(topo,p,ts)))-np.log(np.abs(readout(topo,m,ts))))/(2*h))
    return np.column_stack(cols)

names={'A':'reference 5-state','B':'two-step phosphorylation',
       'C':'no recycling (k_r=0)','D':'arrestin-independent internalisation'}
print(f"{'topology':>38}{'window':>9}{'s2/s1':>12}{'s3/s1':>12}{'rank':>6}")
out={}
for topo in ('A','B','C','D'):
    rec={}
    A,b,idx=build(topo,np.exp(MU_KON),np.exp(MU_KOFF),P['k_p']*0.5)
    ev=sorted(np.linalg.eigvals(A).real)
    for mins,lab in ((60,'1 h'),(360,'6 h'),(1440,'24 h'),(4320,'72 h')):
        ts=np.linspace(mins*60/40,mins*60,40)
        s=np.linalg.svd(jac(topo,ts),compute_uv=False)
        r=int((s/s[0]>1e-6).sum())
        rec[lab]=dict(r2=float(s[1]/s[0]),r3=float(s[2]/s[0]),rank=r)
        print(f"{names[topo]:>38}{lab:>9}{s[1]/s[0]:>12.2e}{s[2]/s[0]:>12.2e}{r:>6d}")
    rec['eig']=[float(x) for x in ev]
    rec['slowest_min']=float(-1/max(x for x in ev if x<-1e-12)/60)
    out[topo]=rec
    print(f"{'':>38}{'':>9}slowest ligand-dependent mode: {rec['slowest_min']:.2f} min\n")
json.dump(dict(names=names,out=out),open(DATA+'/results/r9_topology.json','w'),indent=2)
print("saved r9_topology.json")
