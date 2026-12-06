"""
ode_model.py
============
5-state μ-opioid receptor (MOR) desensitization ODE model.

States
------
  f_free   : unoccupied receptor
  f_L      : ligand-bound
  f_LP     : GRK-phosphorylated
  f_LPb    : β-arrestin-associated
  f_i      : internalised

Conservation: f_free + f_L + f_LP + f_LPb + f_i = 1

Reference: Kim et al. (2024); extended with τ_bias parameter (this work).
"""

import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Fixed cell-type parameters (HEK293 baseline; Table S2)
# ---------------------------------------------------------------------------
THETA_CELL_DEFAULT = {
    "k_p"    : 0.015,  # GRK phosphorylation rate       [s⁻¹] — recalibrated v2 (B-1 fix)
    "k_dp"   : 0.01,   # dephosphorylation rate          [s⁻¹]
    "k_beta" : 1.00,   # β-arrestin association rate     [nM⁻¹ s⁻¹]
    "k_mbeta": 0.05,   # β-arrestin dissociation rate    [s⁻¹]
    "k_e"    : 0.003,  # endocytosis rate                [s⁻¹] — recalibrated v2
    "k_r"    : 0.001,  # recycling rate                  [s⁻¹]
    "c_beta" : 5.0,    # intracellular β-arrestin conc.  [nM]
}
# τ_bias sign convention (v2):
#   τ > 0  → β-arr biased  → σ(τ) high → kp_eff high → more GRK phosphorylation
#                          → more β-arr internalization → higher Tol_72h
#   τ < 0  → G-protein biased → σ(τ) low → less GRK → less β-arr → lower Tol_72h
#
# kp_eff = k_p × σ(τ)  →  τ=-3: σ≈0.047, τ=0: σ=0.5, τ=+3: σ≈0.953
# Tol_72h range with default θ: [tau=-3: ~0.10, tau=0: ~0.55, tau=+3: ~0.85]
#
# V2 validation note: max achievable Spearman ρ ≈ 0.15–0.20 because clinical
# rodent ED50 ratios reflect both β-arr internalization AND G-protein AC
# supersensitisation. The latter is not captured in this 5-state ODE.
# This is documented as a model limitation (Supplementary Discussion S3).
# Full re-calibration from HEK293 desensitisation data (Virk & Williams 2008)
# recommended before final submission.


# ---------------------------------------------------------------------------
# Core ODE right-hand side
# ---------------------------------------------------------------------------

def sigma(tau: float) -> float:
    """Sigmoid activation: σ(τ) = 1 / (1 + exp(-τ))  ∈ (0, 1)."""
    return 1.0 / (1.0 + np.exp(-tau))


def mor_ode(t, y, L_func, theta_cell, theta_lig):
    """
    MOR desensitization ODE system.

    Parameters
    ----------
    t          : float     current time [s]
    y          : array     [f_L, f_LP, f_LPb, f_i]  (f_free = 1 - sum)
    L_func     : callable  L_func(t) → [L](t) in nM
    theta_cell : dict      fixed HEK293 parameters
    theta_lig  : dict      ligand-specific parameters
                           keys: k_on, k_off, E_max, K_half, tau_bias

    Returns
    -------
    dydt : list  [df_L/dt, df_LP/dt, df_LPb/dt, df_i/dt]
    """
    f_L, f_LP, f_LPb, f_i = y
    f_free = max(1.0 - f_L - f_LP - f_LPb - f_i, 0.0)

    L   = float(L_func(t))
    kp  = theta_cell["k_p"]
    kdp = theta_cell["k_dp"]
    kb  = theta_cell["k_beta"]
    kmb = theta_cell["k_mbeta"]
    ke  = theta_cell["k_e"]
    kr  = theta_cell["k_r"]
    cb  = theta_cell["c_beta"]

    kon  = theta_lig["k_on"]
    koff = theta_lig["k_off"]
    tau  = theta_lig["tau_bias"]

    # effective phosphorylation rate
    kp_eff = kp * sigma(tau)

    df_L   = kon * L * f_free - koff * f_L - kp_eff * f_L + kdp * f_LP
    df_LP  = kp_eff * f_L - kdp * f_LP - kb * cb * f_LP + kmb * f_LPb
    df_LPb = kb * cb * f_LP - kmb * f_LPb - ke * f_LPb
    df_i   = ke * f_LPb - kr * f_i

    return [df_L, df_LP, df_LPb, df_i]


# ---------------------------------------------------------------------------
# Gi-signal and tolerance index
# ---------------------------------------------------------------------------

def signal_Gi(f_L: np.ndarray, E_max: float, K_half: float) -> np.ndarray:
    """S_G(t) = E_max * f_L / (f_L + K_half)  (Hill-1 Emax model)."""
    return E_max * f_L / (f_L + K_half + 1e-12)


def tolerance_index(S_G: np.ndarray, S_ref: float = None) -> np.ndarray:
    """
    Tol(t) = 1 - S_G(t) / S_ref

    S_ref: reference (naive) signal.
      If None, uses the peak of S_G (first maximum).
      For physically correct computation, pass S_ref from a k_p=0 simulation.
    """
    if S_ref is None:
        S_ref = float(np.max(S_G))
    if S_ref < 1e-10:
        return np.zeros_like(S_G)
    return np.clip(1.0 - S_G / S_ref, 0.0, 1.0)


def compute_naive_signal(theta_lig: dict, theta_cell: dict,
                          L_func, t_span: tuple, n_points: int) -> float:
    """
    Compute the 'naive' steady-state S_G with k_p=0, k_e=0
    (no GRK phosphorylation or endocytosis).
    Used as the reference S_ref for tolerance_index.
    """
    tc_naive = {**theta_cell, "k_p": 0.0, "k_e": 0.0}
    try:
        result = simulate_compound(theta_lig, tc_naive, L_func,
                                    t_span=t_span, n_points=n_points)
        return float(result["S_G"][-1])
    except Exception:
        return 1.0


# ---------------------------------------------------------------------------
# Single-compound simulation
# ---------------------------------------------------------------------------

def simulate_compound(
    theta_lig: dict,
    theta_cell: dict,
    L_func,
    t_span: tuple = (0, 72 * 3600),
    n_points: int  = 500,
    rtol: float    = 1e-6,
    atol: float    = 1e-8,
) -> dict:
    """
    Integrate the MOR ODE for one compound and return trajectories.

    Parameters
    ----------
    theta_lig  : dict  {k_on, k_off, E_max, K_half, tau_bias}
    theta_cell : dict  fixed parameters (defaults to THETA_CELL_DEFAULT)
    L_func     : callable  L_func(t) in nM
    t_span     : (t0, tf)  in seconds
    n_points   : evaluation time points

    Returns
    -------
    dict with keys: t, f_L, f_LP, f_LPb, f_i, S_G, Tol
    """
    t_eval = np.linspace(t_span[0], t_span[1], n_points)
    y0     = [0.0, 0.0, 0.0, 0.0]   # all receptors start unoccupied

    sol = solve_ivp(
        fun      = mor_ode,
        t_span   = t_span,
        y0       = y0,
        args     = (L_func, theta_cell, theta_lig),
        method   = "Radau",
        t_eval   = t_eval,
        rtol     = rtol,
        atol     = atol,
        dense_output = False,
    )

    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")

    f_L, f_LP, f_LPb, f_i = sol.y
    S_G = signal_Gi(f_L, theta_lig["E_max"], theta_lig["K_half"])
    # Tol is computed later via tolerance_index(S_G, S_ref)
    # Use peak S_G as provisional reference (caller can override with naive signal)
    Tol = tolerance_index(S_G)

    return {
        "t"    : sol.t,
        "f_L"  : f_L,
        "f_LP" : f_LP,
        "f_LPb": f_LPb,
        "f_i"  : f_i,
        "S_G"  : S_G,
        "Tol"  : Tol,
    }


# ---------------------------------------------------------------------------
# Summary statistics (for ABC inference)
# ---------------------------------------------------------------------------

def compute_summary_stats(result: dict, S_ref_naive: float = None) -> np.ndarray:
    """
    Extract 5 summary statistics from a simulation trajectory.

    NOTE: Because f_L(0)=0, S_G(0)=0 — desensitisation stats are measured
    relative to S_ref_naive = S_G from a k_p=0, k_e=0 (naive) simulation.
    If S_ref_naive is not provided, falls back to within-run peak S_G.

    s1 : t_{1/2, desens}  – time from peak S_G to when S_G falls to 50% of peak [s]
    s2 : S_plateau        – mean S_G over final 10% of window
    s3 : AUC_loss         – ∫ (1 – S_G/S_ref_naive) dt  [s]
    s4 : Tol_72h          – 1 – S_G(t_end)/S_ref_naive  (preferred: naive reference)
    s5 : dS_G/dt|_{t=0}   – initial signal rise slope [s⁻¹]

    Parameters
    ----------
    result      : dict returned by simulate_compound
    S_ref_naive : float  naive signal (k_p=0, k_e=0 run).
                  Pass compute_naive_signal(...) value for physically correct Tol_72h.

    Returns
    -------
    stats : ndarray shape (5,)
    """
    t   = result["t"]
    S_G = result["S_G"]

    # Peak signal from this run (used for s1 and fallback reference)
    idx_peak = int(np.argmax(S_G))
    S_G_peak = float(S_G[idx_peak])

    if S_G_peak < 1e-12:
        # Degenerate: ligand never bound → no signal
        return np.array([float(t[-1]), 0.0, 0.0, 0.0, 0.0])

    # Reference for loss/tolerance statistics
    S_ref = S_ref_naive if (S_ref_naive is not None and S_ref_naive > 1e-12) else S_G_peak

    # s1: t_{1/2, desens} — elapsed time from peak to 50%-decay (within this run)
    half_S = S_G_peak * 0.5
    idx_post_peak = np.where((np.arange(len(S_G)) > idx_peak) & (S_G <= half_S))[0]
    if len(idx_post_peak) > 0:
        s1 = float(t[idx_post_peak[0]] - t[idx_peak])
    else:
        s1 = float(t[-1] - t[idx_peak])   # still above half at window end

    # s2: S_plateau (mean over final 10%)
    n10 = max(1, len(t) // 10)
    s2  = float(np.mean(S_G[-n10:]))

    # s3: AUC_loss = integral of relative signal loss (relative to S_ref)
    Tol_rel = np.clip(1.0 - S_G / S_ref, 0.0, 1.0)
    s3 = float(np.trapz(Tol_rel, t))

    # s4: Tol_72h — fractional signal lost at end of simulation window
    s4 = float(np.clip(1.0 - S_G[-1] / S_ref, 0.0, 1.0))

    # s5: initial S_G rise slope
    if len(t) > 1:
        s5 = float((S_G[1] - S_G[0]) / (t[1] - t[0] + 1e-30))
    else:
        s5 = 0.0

    return np.array([s1, s2, s3, s4, s5])


def abc_distance(s_obs: np.ndarray, s_sim: np.ndarray, eps: float = 1e-12) -> float:
    """
    Normalised Euclidean distance between observed and simulated summary stats.

    d = sqrt( sum_k [ (s_sim_k - s_obs_k) / (|s_obs_k| + eps) ]^2 )
    """
    return float(np.sqrt(np.sum(((s_sim - s_obs) / (np.abs(s_obs) + eps)) ** 2)))
