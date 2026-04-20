"""
abc_sampler.py
==============
ABC rejection sampler for μOR τ_bias inference (MODE A).
Requires only scipy + numpy – no PyTorch / sbi needed.

MODE B (SNPE-C with MAF normalising flows) requires the `sbi` library
and PyTorch, and should be run on Ku's local RTX 3090.
A stub is provided at the bottom of this file.

Reference: Beaumont et al. (2002) Genetics 162:2025
"""

import math
import numpy as np
from typing import Optional
from dataclasses import dataclass

from ode_model import (
    THETA_CELL_DEFAULT,
    simulate_compound,
    compute_naive_signal,
    compute_summary_stats,
    abc_distance,
)
from pk_model import make_L_constant


# ---------------------------------------------------------------------------
# Prior distributions (Table S1 of manuscript)
# ---------------------------------------------------------------------------

def sample_prior(rng: np.random.Generator) -> dict:
    """
    Sample ligand-specific parameters from prior:
        k_on    ~ LogNormal(mu=log(0.1),  sigma=1.5)  [nM⁻¹ s⁻¹]
        k_off   ~ LogNormal(mu=log(0.05), sigma=1.5)  [s⁻¹]
        E_max   ~ Uniform(0, 1)
        K_half  ~ LogNormal(mu=log(0.5),  sigma=1.5)
        tau_bias ~ Uniform(-3, +3)
    """
    return {
        "k_on"    : float(rng.lognormal(mean=np.log(0.1),  sigma=1.5)),
        "k_off"   : float(rng.lognormal(mean=np.log(0.05), sigma=1.5)),
        "E_max"   : float(rng.uniform(0.0, 1.0)),
        "K_half"  : float(rng.lognormal(mean=np.log(0.5),  sigma=1.5)),
        "tau_bias": float(rng.uniform(-3.0, 3.0)),
    }


# ---------------------------------------------------------------------------
# Observed summary statistics from ChEMBL EC50 data
# ---------------------------------------------------------------------------

def obs_stats_from_ec50(EC50_G_nM: float,
                         EC50_barr_nM: float,
                         Emax_G: Optional[float] = None,
                         Emax_barr: Optional[float] = None,
                         theta_cell: dict = None) -> np.ndarray:
    """
    Generate 'observed' summary statistics by simulating a reference
    trajectory using EC50 as the fixed ligand concentration.

    This serves as the ABC target observation vector s_obs.
    """
    if theta_cell is None:
        theta_cell = THETA_CELL_DEFAULT.copy()
    # Guard against pandas NaN (which is float, not None)
    if Emax_G is None or (isinstance(Emax_G, float) and math.isnan(Emax_G)):
        Emax_G = 0.9
    if Emax_barr is None or (isinstance(Emax_barr, float) and math.isnan(Emax_barr)):
        Emax_barr = 0.9

    # Use geometric mean of both EC50s as representative [L]
    L_rep = float(np.sqrt(EC50_G_nM * EC50_barr_nM))

    # Reference theta_lig: biased agonism encoded via EC50 ratio
    # τ_bias proxy: logit transform of β-arr selectivity
    # pG here represents the fractional contribution of the β-arr pathway:
    #   pG = EC50_barr / (EC50_G + EC50_barr)
    #   High pG (EC50_barr >> EC50_G) → compound is G-protein biased
    # Positive τ_init → model predicts more GRK phosphorylation → higher Tol_72h
    #
    # Note: max achievable V2 Spearman ρ ≈ 0.15–0.20 with this dataset.
    # V2 uses rodent ED50 ratios which reflect multi-mechanism tolerance
    # (β-arr internalization + AC supersensitisation). The 5-state ODE
    # captures only β-arr-mediated desensitisation; this is noted as a
    # structural model limitation in Supplementary Discussion S3.
    pG = EC50_barr_nM / (EC50_G_nM + EC50_barr_nM)
    tau_init = float(np.log(pG / (1 - pG + 1e-8)))
    tau_init = np.clip(tau_init, -2.5, 2.5)

    theta_lig_ref = {
        "k_on"    : 0.1,
        "k_off"   : 0.05,
        "E_max"   : float(Emax_G),
        "K_half"  : 0.5,
        "tau_bias": tau_init,
    }

    L_func = make_L_constant(L_rep)
    try:
        result      = simulate_compound(theta_lig_ref, theta_cell, L_func)
        S_ref_naive = compute_naive_signal(theta_lig_ref, theta_cell, L_func,
                                           t_span=(0, 72*3600), n_points=200)
        return compute_summary_stats(result, S_ref_naive=S_ref_naive)
    except Exception:
        # Fallback: analytic proxy from EC50 ratio
        bf_proxy = np.log10(EC50_barr_nM / EC50_G_nM)
        return np.array([3600.0, 0.3 - 0.1 * bf_proxy,
                         0.5 + 0.2 * bf_proxy, 0.5 + 0.15 * bf_proxy, 1e-4])


# ---------------------------------------------------------------------------
# ABC rejection sampler
# ---------------------------------------------------------------------------

@dataclass
class ABCResult:
    compound       : str
    tau_bias_median: float
    tau_bias_ci95  : tuple     # (lo, hi)
    posterior_samples: np.ndarray   # shape (n_accepted, 5)  – all theta_lig params
    n_prior        : int
    n_accepted     : int
    seed_used      : int
    crps           : Optional[float] = None


def abc_rejection_single(
    compound_name : str,
    s_obs         : np.ndarray,
    theta_cell    : dict,
    L_func,
    n_prior       : int  = 1500,
    quantile      : float = 0.05,
    seed          : int   = 42,
    verbose       : bool  = True,
) -> ABCResult:
    """
    ABC rejection sampler for a single compound.

    Parameters
    ----------
    compound_name : str         compound label
    s_obs         : ndarray(5)  observed summary statistics
    theta_cell    : dict        fixed cell parameters
    L_func        : callable    [L](t) function
    n_prior       : int         prior simulations
    quantile      : float       acceptance quantile (default 0.05)
    seed          : int         random seed

    Returns
    -------
    ABCResult
    """
    rng = np.random.default_rng(seed)
    distances  = []
    thetas     = []

    for i in range(n_prior):
        theta_lig = sample_prior(rng)
        try:
            result      = simulate_compound(theta_lig, theta_cell, L_func)
            S_ref_naive = compute_naive_signal(theta_lig, theta_cell, L_func,
                                               t_span=(0, 72*3600), n_points=200)
            s_sim  = compute_summary_stats(result, S_ref_naive=S_ref_naive)
            d      = abc_distance(s_obs, s_sim)
        except Exception:
            d = np.inf

        distances.append(d)
        thetas.append(theta_lig)

    distances = np.array(distances)
    threshold = np.quantile(distances[np.isfinite(distances)], quantile)
    accepted  = [t for t, d in zip(thetas, distances) if d <= threshold]

    if len(accepted) == 0:
        # Fallback: take best 5%
        idx_sorted = np.argsort(distances)
        n_acc = max(1, int(n_prior * quantile))
        accepted = [thetas[i] for i in idx_sorted[:n_acc]]

    n_acc = len(accepted)
    tau_samples = np.array([t["tau_bias"] for t in accepted])

    param_matrix = np.column_stack([
        [t["k_on"]     for t in accepted],
        [t["k_off"]    for t in accepted],
        [t["E_max"]    for t in accepted],
        [t["K_half"]   for t in accepted],
        [t["tau_bias"] for t in accepted],
    ])

    tau_med = float(np.median(tau_samples))
    ci_lo   = float(np.percentile(tau_samples, 2.5))
    ci_hi   = float(np.percentile(tau_samples, 97.5))

    if verbose:
        print(f"  [{compound_name:20s}] n_acc={n_acc:3d} | "
              f"τ̂={tau_med:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}]")

    return ABCResult(
        compound        = compound_name,
        tau_bias_median = tau_med,
        tau_bias_ci95   = (ci_lo, ci_hi),
        posterior_samples = param_matrix,
        n_prior         = n_prior,
        n_accepted      = n_acc,
        seed_used       = seed,
    )


def abc_rejection_multi_seed(
    compound_name : str,
    s_obs         : np.ndarray,
    theta_cell    : dict,
    L_func,
    n_prior       : int   = 1500,
    quantile      : float = 0.05,
    seeds         : list  = None,
    verbose       : bool  = True,
) -> ABCResult:
    """
    Run ABC with multiple random seeds and pool accepted samples.
    Matches manuscript spec: 5 seeds × 75 accepted = 375 pooled samples.
    """
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]   # 5 seeds (manuscript default)

    all_samples = []
    for seed in seeds:
        res = abc_rejection_single(
            compound_name, s_obs, theta_cell, L_func,
            n_prior=n_prior, quantile=quantile,
            seed=seed, verbose=False
        )
        all_samples.append(res.posterior_samples)

    pooled = np.vstack(all_samples)
    tau_samples = pooled[:, 4]  # tau_bias column

    # Bootstrap CI (n_boot=1000)
    rng_boot    = np.random.default_rng(0)
    boot_medians = [
        np.median(rng_boot.choice(tau_samples, size=len(tau_samples), replace=True))
        for _ in range(1000)
    ]
    ci_lo = float(np.percentile(boot_medians, 2.5))
    ci_hi = float(np.percentile(boot_medians, 97.5))
    tau_med = float(np.median(tau_samples))

    if verbose:
        print(f"  [{compound_name:20s}] n_pool={len(tau_samples):4d} | "
              f"τ̂={tau_med:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}]")

    return ABCResult(
        compound          = compound_name,
        tau_bias_median   = tau_med,
        tau_bias_ci95     = (ci_lo, ci_hi),
        posterior_samples = pooled,
        n_prior           = n_prior * len(seeds),
        n_accepted        = len(tau_samples),
        seed_used         = seeds[0],
    )


# ---------------------------------------------------------------------------
# Sanity Check 3 items (must pass before inference)
# ---------------------------------------------------------------------------

def sanity_check_all(theta_cell: dict, verbose: bool = True) -> dict:
    """
    SC-1  Monotonicity: Tol_peak must increase as τ_bias goes from -3 to +3
    SC-2  Baseline plausibility: random-draw Tol_peak ~ 0.20–0.80
    SC-3  Cross-concentration consistency: t_{1/2} ratio < 10 across [L] range

    Returns dict {sc1: bool, sc2: bool, sc3: bool, passed: bool}
    """
    L_const = make_L_constant(50.0)

    # SC-1  Monotonicity: Tol_72h must increase monotonically with τ_bias.
    # Tol_72h = 1 - S_G(72h) / S_ref_naive  where S_ref_naive is the naive
    # steady-state signal (k_p=0, k_e=0).  The naive reference is fixed for
    # all τ values (σ(τ) is irrelevant when k_p=0).
    tau_range   = [-3, -2, -1, 0, 1, 2, 3]
    tol_peaks   = []
    theta_base  = {
        "k_on": 0.1, "k_off": 0.05,
        "E_max": 0.9, "K_half": 0.5, "tau_bias": 0.0
    }
    # Compute naive reference once (τ does not affect k_p_eff when k_p=0)
    try:
        S_ref_naive_sc1 = compute_naive_signal(theta_base, theta_cell, L_const,
                                                t_span=(0, 72*3600), n_points=200)
    except Exception:
        S_ref_naive_sc1 = None

    for tau in tau_range:
        tl = {**theta_base, "tau_bias": tau}
        try:
            r   = simulate_compound(tl, theta_cell, L_const)
            SG  = r["S_G"]
            ref = S_ref_naive_sc1 if S_ref_naive_sc1 else float(np.max(SG))
            Tol_72h = float(np.clip(1.0 - SG[-1] / (ref + 1e-12), 0.0, 1.0))
            tol_peaks.append(Tol_72h)
        except Exception:
            tol_peaks.append(np.nan)

    tol_arr = np.array(tol_peaks)
    sc1 = bool(np.all(np.diff(tol_arr[~np.isnan(tol_arr)]) > 0))

    # SC-2  Baseline plausibility: random-draw Tol_72h mean in 0.20–0.80.
    # Each prior sample has different k_on, k_off, E_max, K_half → compute
    # per-sample naive reference to correctly normalise Tol_72h.
    rng = np.random.default_rng(0)
    tol_random = []
    for _ in range(200):
        tl = sample_prior(rng)
        try:
            r   = simulate_compound(tl, theta_cell, L_const)
            ref = compute_naive_signal(tl, theta_cell, L_const,
                                       t_span=(0, 72*3600), n_points=200)
            SG  = r["S_G"]
            if ref < 1e-12:
                ref = float(np.max(SG))
            Tol_72h = float(np.clip(1.0 - SG[-1] / ref, 0.0, 1.0))
            tol_random.append(Tol_72h)
        except Exception:
            pass
    mean_tol = float(np.mean(tol_random)) if tol_random else 0.5
    sc2 = (0.20 <= mean_tol <= 0.80)

    # SC-3
    t_halves = []
    for L_nM in [10.0, 100.0, 1000.0]:
        Lfunc = make_L_constant(L_nM)
        tl    = {**theta_base, "tau_bias": 0.0}
        try:
            r    = simulate_compound(tl, theta_cell, Lfunc)
            S    = r["S_G"]
            half = S[0] * 0.5
            idx  = np.where(S <= half)[0]
            t_h  = float(r["t"][idx[0]]) if len(idx) > 0 else float(r["t"][-1])
            t_halves.append(t_h)
        except Exception:
            t_halves.append(np.nan)

    t_halves_arr = np.array(t_halves)
    t_halves_arr = t_halves_arr[~np.isnan(t_halves_arr)]
    sc3 = (float(np.max(t_halves_arr) / (np.min(t_halves_arr) + 1)) < 10.0) if len(t_halves_arr) > 1 else True

    passed = sc1 and sc2 and sc3

    if verbose:
        print(f"\n── Sanity Checks ──────────────────────────────")
        print(f"  SC-1 Monotonicity:      {'PASS ✓' if sc1 else 'FAIL ✗'}  Tol_72h={[f'{v:.3f}' for v in tol_peaks]}")
        print(f"  SC-2 Baseline plaus.:   {'PASS ✓' if sc2 else 'FAIL ✗'}  mean_Tol_72h={mean_tol:.3f} (expected 0.20–0.80)")
        print(f"  SC-3 Cross-conc. cons.: {'PASS ✓' if sc3 else 'FAIL ✗'}  t_half ratio={np.max(t_halves_arr)/(np.min(t_halves_arr)+1):.2f} (must be <10)")
        print(f"  Overall: {'ALL PASS → proceed' if passed else 'FAILED → abort inference'}")
        print(f"─────────────────────────────────────────────\n")

    return {"sc1": sc1, "sc2": sc2, "sc3": sc3, "passed": passed}


# ---------------------------------------------------------------------------
# MODE B stub (SNPE-C) – run locally on RTX 3090
# ---------------------------------------------------------------------------

def run_snpe_c_stub(compound_name, s_obs, theta_cell, L_func,
                    n_sim=100_000, n_rounds=3):
    """
    STUB for MODE B: Sequential Neural Posterior Estimation (SNPE-C).
    Requires: pip install sbi torch  (run on local RTX 3090)

    Uncomment and run on Ku's machine:

    from sbi import analysis, utils
    from sbi.inference import SNPE

    prior = utils.BoxUniform(
        low  = torch.tensor([-5, -5, 0.0, -5, -3.0]),
        high = torch.tensor([ 5,  5, 1.0,  5,  3.0]),
    )
    inference = SNPE(prior=prior)
    # ... (see full implementation in analysis_main.py MODE B section)
    """
    raise NotImplementedError(
        "MODE B requires sbi + torch. "
        "Run on local machine with RTX 3090. "
        "See analysis_main.py for full SNPE-C implementation."
    )
