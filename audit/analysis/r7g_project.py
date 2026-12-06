"""R7g: project the characterised affinity artefact onto the 137 real ChEMBL
ligands. The artefact function tau_hat_artefact(K_D) at [L]=100 nM is taken from
R3 (10 synthetic ligands, true tau=0, 25 runs each) and interpolated in log K_D.
Real K_D proxied by G-protein EC50 (overestimates occupancy; see Discussion)."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys, os
d=json.load(open(DATA+'/chembl/paired.json'))['all']
r3=json.load(open(DATA+'/results/r3_summary.json'))
KD=np.array(r3['KD']); med=np.array(r3['fixed']['med'])
ec=np.array([r['ecG'] for r in d if r['ecG'] and r['ecG']>0],float)
print(f"real ligands with G-protein EC50: n={len(ec)}")
print(f"  EC50 (nM) percentiles 0/5/25/50/75/95/100: {np.round(np.percentile(ec,[0,5,25,50,75,95,100]),3).tolist()}")
lo,hi=KD.min(),KD.max()
inr=(ec>=lo)&(ec<=hi); print(f"  within characterised K_D range {lo:.2f}-{hi:.1f} nM: {inr.sum()} ({100*inr.mean():.0f}%)")
# monotone interpolation in log10 K_D, clipped at the ends (conservative)
f=np.interp(np.log10(np.clip(ec,lo,hi)),np.log10(KD),med)
q=np.percentile(f,[0,5,25,50,75,95,100])
print(f"\nprojected spurious tau_hat across the real ligand set (true tau=0 for all):")
print(f"  percentiles 0/5/25/50/75/95/100: {np.round(q,3).tolist()}")
print(f"  full span {q[-1]-q[0]:.3f} | 5-95 span {q[5]-q[1]:.3f} | IQR {q[4]-q[3]:.3f}")
fi=f[inr]; qi=np.percentile(fi,[0,5,50,95,100])
print(f"  restricted to the {inr.sum()} uninterpolated ligands: span {qi[-1]-qi[0]:.3f}, 5-95 {qi[3]-qi[1]:.3f}")
json.dump(dict(n=int(len(ec)),n_in=int(inr.sum()),span=float(q[-1]-q[0]),
               span595=float(q[5]-q[1]),iqr=float(q[4]-q[3]),
               span_in=float(qi[-1]-qi[0]),span595_in=float(qi[3]-qi[1]),pct=q.tolist(),proj=f.tolist(),
               inrange=inr.tolist(),proj_in=f[inr].tolist(),ec=ec.tolist()),
          open(DATA+'/results/r7g_project.json','w'),indent=2)
print("\nsaved r7g_project.json")
