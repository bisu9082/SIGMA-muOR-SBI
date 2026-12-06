import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json,sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
R=json.load(open(DATA+'/results/r8b_rank.json')); S=json.load(open(DATA+'/results/r8c_signal.json'))
D=json.load(open(DATA+'/results/r8d_noisyabc.json')); O=_ROOT+'/figures/'
t=[r"\begin{table}[htbp]\centering\small",
   r"\caption{Singular values of the Jacobian of $\log\mathrm{Tol}(t)$ with respect to",
   r"$(\log k_{\mathrm{on}},\log k_{\mathrm{off}},\taub)$, over 40 time points spanning each window",
   r"at $[L]=100$ nM. Effective rank counts singular values above $10^{-6}s_{1}$.}",
   r"\label{tab:rank}",
   r"\begin{tabular}{lcccc}\toprule",
   r"window & $s_{1}$ & $s_{2}/s_{1}$ & $s_{3}/s_{1}$ & effective rank\\\midrule"]
for k,v in R['rows'].items():
    t.append(f"{k} & {v['s'][0]:.4f} & {v['ratio2']:.3e} & {v['ratio3']:.3e} & {v['rank']}\\\\")
t+=[r"\midrule\multicolumn{5}{l}{\footnotesize Eigenvalues of $A$ (s$^{-1}$) at the reference parameters:}\\",
    "\\multicolumn{5}{l}{\\footnotesize\\quad "+", ".join(f"${e:.3e}$" for e in R['eig'])+
    "; slowest relaxation 3.9 min}\\\\",
    r"\bottomrule\end{tabular}\end{table}"]
open(O+'si_tab_rank.tex','w').write("\n".join(t))

t=[r"\begin{table}[htbp]\centering\small",
   r"\caption{Signal magnitude and resolution limit against observation window at $[L]=100$ nM, under",
   r"both error models. $\mathrm{Tol}$ is the internalised fraction at the end of the window.}",
   r"\label{tab:window2}",
   r"\begin{tabular}{lccccc}\toprule",
   r"window & $\mathrm{Tol}$ at end & \% of 72 h value & $\Delta^{*}$ mult. & $\Delta^{*}$ add.\\\midrule"]
for k in sorted(S,key=float):
    v=S[k]; lab=f"{float(k):g} h" if float(k)>=1 else f"{float(k)*60:g} min"
    t.append(f"{lab} & {v['tol']:.4f} & {100*v['frac']:.1f}\\% & {v['d_mult']:.2f} & {v['d_add']:.2f}\\\\")
t+=[r"\bottomrule\end{tabular}\end{table}"]
open(O+'si_tab_window2.tex','w').write("\n".join(t))

t=[r"\begin{table}[htbp]\centering\small",
   r"\caption{Empirical probability of correct pairwise ordering under 10\% multiplicative error,",
   r"from the ABC pipeline itself ($n=40$ independent runs per true value, 8 values).}",
   r"\label{tab:noisyabc}",
   r"\begin{tabular}{ccc}\toprule",
   r"true gap & $P$(correct order), 72 h & $P$(correct order), 6 h\\\midrule"]
g72=D['out']['72h']; g6=D['out']['6h']
for i,g in enumerate(g72['gaps']):
    t.append(f"{g:.1f} & {g72['p'][i]:.3f} & {g6['p'][i]:.3f}\\\\")
t+=[r"\midrule",
    f"empirical $\\Delta^{{*}}$ & $>3.5$ & {g6['delta_star']:.1f}\\\\",
    r"Cram\'er--Rao bound & 2.66 & 0.49\\",
    r"\bottomrule\end{tabular}\end{table}"]
open(O+'si_tab_noisyabc.tex','w').write("\n".join(t))
print("3 tables written")
