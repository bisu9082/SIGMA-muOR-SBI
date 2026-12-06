import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json, numpy as np
d=json.load(open(DATA+'/chembl/paired.json'))['all']
# BF relative to morphine, measured-Emax and assumed-equal-Emax versions
def logtk(ec,em): return np.log10((em/100.0)/ec)
rows=[r for r in d if r['ecG'] and r['ecA']]
print("n paired EC50:",len(rows))
# assumed-equal Emax version: BF = log10(ecA/ecG) differences
bf_eq=np.array([np.log10(r['ecA']/r['ecG']) for r in rows])
rows_e=[r for r in rows if r.get('emaxG') and r.get('emaxA')]
bf_me=np.array([logtk(r['ecG'],r['emaxG'])-logtk(r['ecA'],r['emaxA']) for r in rows_e])
for nm,v in (('assumed-equal Emax (n=%d)'%len(bf_eq),bf_eq),('measured Emax (n=%d)'%len(bf_me),bf_me)):
    q=np.percentile(v,[0,5,25,50,75,95,100])
    print(f"{nm}: full span {q[-1]-q[0]:.3f} | 5-95 {q[5]-q[1]:.3f} | IQR {q[4]-q[3]:.3f} | median {q[3]:+.3f}")
    print("   percentiles 0/5/25/50/75/95/100:", np.round(q,3).tolist())
np.savez(DATA+'/chembl/bfspan.npz',bf_eq=bf_eq,bf_me=bf_me)
