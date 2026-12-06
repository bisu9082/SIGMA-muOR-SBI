import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json,sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
A=json.load(open(DATA+'/results/r7a_crb.json')); W=json.load(open(DATA+'/results/r7e_window.json'))
B=json.load(open(DATA+'/results/r7b_noise.json')); H=json.load(open(DATA+'/results/r7h_fix.json'))
F=json.load(open(DATA+'/results/r7f_alloc.json')); D=json.load(open(DATA+'/results/r7c_decomp.json'))
R=json.load(open(DATA+'/results/r7d_ratelimit.json')); FAC=A['factor']; O=_ROOT+'/figures/'

t=[r"\begin{table}[htbp]\centering\small",
   r"\caption{Cram\'er--Rao bound on $\mathrm{SE}(\taub)$ and the implied resolution limit",
   r"$\Delta^{*}=1.812\,\mathrm{SE}$, with the binding rates treated as known (the most favourable case).",
   r"Multiplicative error of 10\% on each summary statistic; 72 h window.}",
   r"\label{tab:crb}",
   r"\begin{tabular}{rcccccc}\toprule",
   r"& \multicolumn{2}{c}{$[L]=100$ nM} & \multicolumn{2}{c}{$[L]=10$ nM} & \multicolumn{2}{c}{$[L]=1$ nM}\\",
   r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
   r"$\taub$ & SE & $\Delta^{*}$ & SE & $\Delta^{*}$ & SE & $\Delta^{*}$\\\midrule"]
for k in A['taus']:
    key=f"{k:g}"; c=[A['rec'][f'L{L:g}'][key]['se_fix'] for L in (100,10,1)]
    t.append(f"${k:+.2f}$ & {c[0]:.3f} & {FAC*c[0]:.2f} & {c[1]:.3f} & {FAC*c[1]:.2f} & {c[2]:.3f} & {FAC*c[2]:.2f}\\\\")
t+=[r"\bottomrule\end{tabular}\end{table}"]
open(O+'si_tab_crb.tex','w').write("\n".join(t))

t=[r"\begin{table}[htbp]\centering\small",
   r"\caption{Resolution limit against observation-window length, at $\taub=0$.}",
   r"\label{tab:window}",
   r"\begin{tabular}{rcccc}\toprule",
   r"window (h) & SE $[L]{=}100$ nM & $\Delta^{*}$ & SE $[L]{=}10$ nM & $\Delta^{*}$\\\midrule"]
for h in W['hours']:
    a,b=W['rows'][str(h)]
    t.append(f"{h} & {a:.4f} & {FAC*a:.2f} & {b:.4f} & {FAC*b:.2f}\\\\")
t+=[r"\bottomrule\end{tabular}\end{table}"]
open(O+'si_tab_window.tex','w').write("\n".join(t))

lab={'D1_published':r'fixed 100 nM, 72 h (published)','D2_short':r'fixed 100 nM, 6 h',
     'D3_ladder':r'$0.03/0.3/3\times\Kd$, 72 h','D4_combined':r'$0.03/0.3/3\times\Kd$, 6 h'}
t=[r"\begin{table}[htbp]\centering\small",
   r"\caption{Spurious span in $\hat{\tau}_{\mathrm{bias}}$ across ten synthetic ligands of identical",
   r"true $\taub=0$, crossing concentration design with observation window. 25 independent inference",
   r"runs per ligand per design; bootstrap 95\% confidence intervals over runs.}",
   r"\label{tab:factorial}",
   r"\begin{tabular}{lccc}\toprule",
   r"design & spurious span & 95\% CI & reduction vs published\\\midrule"]
base=H['out']['D1_published']['span']
for k in ('D1_published','D2_short','D3_ladder','D4_combined'):
    o=H['out'][k]
    red='---' if k=='D1_published' else f"{100*(1-o['span']/base):.0f}\\%"
    t.append(f"{lab[k]} & {o['span']:.3f} & [{o['ci'][0]:.2f}, {o['ci'][1]:.2f}] & {red}\\\\")
t+=[r"\midrule\multicolumn{4}{l}{\footnotesize Allocation of the $\Kd$ range between binding rates, published design:}\\"]
for k in ('kon-only','balanced','koff-only'):
    t.append(f"\\multicolumn{{2}}{{l}}{{\\quad {k}}} & \\multicolumn{{2}}{{l}}{{span {F['out'][k]['span']:.3f}}}\\\\")
t+=[r"\bottomrule\end{tabular}\end{table}"]
open(O+'si_tab_factorial.tex','w').write("\n".join(t))

t=[r"\begin{table}[htbp]\centering\small",
   r"\caption{Exact chain-rule decomposition of $\partial\mathrm{Tol}(72\,\mathrm{h})/\partial\taub$",
   r"at $[L]=100$ nM, and the dependence of the collapse on the slowest downstream rate.}",
   r"\label{tab:decomp}",
   r"\begin{tabular}{rccccc}\toprule",
   r"$\taub$ & $\sigma(\taub)$ & $k_{p}\sigma'(\taub)$ & $\partial\mathrm{Tol}/\partial k_{p,\mathrm{eff}}$ & $\partial\mathrm{Tol}/\partial\taub$ & total, rel.\\\midrule"]
r0=D['L100'][0]
for r in D['L100']:
    t.append(f"${r['tau']:+.1f}$ & {r['sigma']:.4f} & {r['repar']:.3e} & {r['mech']:.4f} & {r['total']:.3e} & {r['total']/r0['total']:.5f}\\\\")
t+=[r"\midrule\multicolumn{6}{l}{\footnotesize Collapse factor $|\partial\mathrm{Tol}/\partial\taub|(-3)\,/\,(+3)$ against the recycling rate:}\\"]
for m in (0.1,1.0,10.0):
    rr=R['rows'][f'kr_x{m:g}']
    t.append(f"\\multicolumn{{3}}{{l}}{{\\quad $k_r={rr['k_r']:.4f}$ s$^{{-1}}$}} & \\multicolumn{{3}}{{l}}{{collapse {rr['collapse']:.0f}$\\times$, informative to $\\taub={rr['tau10']:+.2f}$}}\\\\")
t+=[r"\bottomrule\end{tabular}\end{table}"]
open(O+'si_tab_decomp.tex','w').write("\n".join(t))
print("4 SI tables written")
print("noise-model optima:", {k:(round(v['ratio'],4)) for k,v in B['res'].items()})
