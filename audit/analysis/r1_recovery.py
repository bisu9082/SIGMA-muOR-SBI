"""R1: reproducibility / recovery gate for the SIGMA ABC pipeline.
Protocol per descriptor-audit Step 0: recompute the descriptor under independent
legitimate settings (independent ABC seeds) and compare run-to-run noise with
between-sample spread. Criteria PRESPECIFIED below before looking at results."""
import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import numpy as np, json, sys
from sigma_core import *

# ---------- PRESPECIFIED CRITERIA (fixed before running) ----------
CRIT = dict(
    noise_signal_pass = 0.25,   # <0.25 : descriptor level is reliable
    noise_signal_fail = 0.50,   # >0.50 : stop, no reproducible content (skill Step 0)
    rank_prob_target  = 0.90,   # Delta* = gap needed for 90% correct pairwise ordering
    recovery_bias_tol = 0.25,   # |median(tau_hat) - tau_true| tolerated
)

TAU_TRUE = np.arange(-2.5, 2.51, 0.5)
N_SEED   = 30
KON_T, KOFF_T = np.exp(-6.9), np.exp(-3.0)   # prior medians as the "true" ligand

res = {}
for tt in TAU_TRUE:
    s_obs = summary_stats(KON_T, KOFF_T, tt)
    hats, emax, khalf = [], [], []
    for s in range(N_SEED):
        rng = np.random.default_rng(10_000 + (int(round(tt*10)) + 30)*1000 + s)
        acc = abc_run(s_obs, rng)
        hats.append(np.median(acc['tau']))
        emax.append(acc['Emax']); khalf.append(acc['Khalf'])
    res[float(tt)] = dict(hat=np.array(hats),
                          emax=np.concatenate(emax), khalf=np.concatenate(khalf))
    print(f"tau_true={tt:+.1f}  tau_hat med={np.median(hats):+.3f}  "
          f"run-to-run SD={np.std(hats, ddof=1):.3f}  bias={np.median(hats)-tt:+.3f}", flush=True)

hat_med   = np.array([np.median(res[float(t)]['hat']) for t in TAU_TRUE])
within_sd = np.array([np.std(res[float(t)]['hat'], ddof=1) for t in TAU_TRUE])
between   = np.std(hat_med, ddof=1)
ns        = within_sd.mean() / between

print("\n" + "="*70)
print(f"run-to-run SD (mean over tau_true)     : {within_sd.mean():.4f}")
print(f"between-sample spread (SD of tau_hat)  : {between:.4f}")
print(f"NOISE-TO-SIGNAL RATIO                  : {ns:.3f}")
verdict = "FAIL (>0.50)" if ns > CRIT['noise_signal_fail'] else ("PASS (<0.25)" if ns < CRIT['noise_signal_pass'] else "WEAK (0.25-0.50)")
print(f"VERDICT (prespecified)                 : {verdict}")
print(f"recovery bias |med-true| max           : {np.max(np.abs(hat_med-TAU_TRUE)):.3f}  (tol {CRIT['recovery_bias_tol']})")

# ---- structural check: are Emax / Khalf posteriors just the prior? ----
from scipy import stats as st
allE = np.concatenate([res[float(t)]['emax'] for t in TAU_TRUE])
allK = np.concatenate([res[float(t)]['khalf'] for t in TAU_TRUE])
rng = np.random.default_rng(999); pri = sample_prior(len(allE), rng)
ksE = st.ks_2samp(allE, pri['Emax']); ksK = st.ks_2samp(allK, pri['Khalf'])
print("\n--- Emax / Khalf : posterior vs prior (KS) ---")
print(f"Emax : KS D={ksE.statistic:.4f} p={ksE.pvalue:.3f}   post mean={allE.mean():.4f} / prior mean={pri['Emax'].mean():.4f}")
print(f"Khalf: KS D={ksK.statistic:.4f} p={ksK.pvalue:.3f}   post median={np.median(allK):.4f} / prior median={np.median(pri['Khalf']):.4f}")

# ---- resolution limit: pairwise rank probability vs gap ----
print("\n--- pairwise rank probability vs true gap ---")
rows=[]
for gap in [0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,2.5,3.0]:
    ok=tot=0
    for i,ta in enumerate(TAU_TRUE):
        tb = ta + gap
        j = np.argmin(np.abs(TAU_TRUE - tb))
        if abs(TAU_TRUE[j]-tb) > 1e-9: continue
        A,B = res[float(ta)]['hat'], res[float(TAU_TRUE[j])]['hat']
        ok += int((A[:,None] < B[None,:]).sum()); tot += A.size*B.size
    if tot:
        p = ok/tot; rows.append((gap,p))
        print(f"  gap={gap:.2f}  P(correct order)={p:.3f}  (n={tot})")
star = next((g for g,p in rows if p >= CRIT['rank_prob_target']), None)
print(f"\n  Delta* (gap for P>={CRIT['rank_prob_target']:.2f}) = {star}")
np.savez(DATA+'/results/r1_results.npz', tau_true=TAU_TRUE,
         hat=np.array([res[float(t)]['hat'] for t in TAU_TRUE]),
         within_sd=within_sd, rows=np.array(rows))
json.dump(dict(noise_signal=float(ns), verdict=verdict, delta_star=star,
               within_sd=float(within_sd.mean()), between=float(between),
               ks_emax_p=float(ksE.pvalue), ks_khalf_p=float(ksK.pvalue),
               recovery_bias_max=float(np.max(np.abs(hat_med-TAU_TRUE))),
               hat_med=hat_med.tolist(), tau_true=TAU_TRUE.tolist(),
               rank_rows=rows, criteria=CRIT), open(DATA+'/results/r1_summary.json','w'), indent=2)
print("\nsaved r1_results.npz / r1_summary.json")
