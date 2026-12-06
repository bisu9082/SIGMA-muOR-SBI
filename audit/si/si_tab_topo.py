import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json
T=json.load(open(DATA+'/results/r9_topology.json')); O=_ROOT+'/figures/'
t=[r"\begin{table}[htbp]\centering\small",
   r"\caption{Rank of the trajectory observable across desensitisation topologies. Entries are",
   r"$s_{2}/s_{1}$ for the Jacobian of the log readout with respect to",
   r"$(\log k_{\mathrm{on}},\log k_{\mathrm{off}},\taub)$ over 40 points spanning the window at",
   r"$[L]=100$ nM; effective rank counts singular values above $10^{-6}s_{1}$.}",
   r"\label{tab:topo}",
   r"\begin{tabular}{lccccc}\toprule",
   r"topology & 1 h & 6 h & 24 h & 72 h & slowest ligand mode\\\midrule"]
nm={'A':'five-state (reference)','B':'two-step phosphorylation',
    'D':'arrestin-independent internalisation','C':'no recycling ($k_{r}=0$)'}
for k in ('A','B','D','C'):
    r=T['out'][k]
    cells=" & ".join(f"{r[w]['r2']:.1e}" for w in ('1 h','6 h','24 h','72 h'))
    t.append(f"{nm[k]} & {cells} & {r['slowest_min']:.1f} min\\\\")
t+=[r"\midrule\multicolumn{6}{l}{\footnotesize Effective rank at 72 h: 1, 1, 1 and 2 respectively.}\\",
    r"\bottomrule\end{tabular}\end{table}"]
open(O+'si_tab_topo.tex','w').write("\n".join(t)); print("written")
