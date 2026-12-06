"""
analysis_main.py
================
SIGMA-μOR-SBI  v2.0  –  Cell Systems submission
================================================
Extended SBI pipeline for μ-opioid receptor desensitisation kinetics.

New in v2.0
-----------
  • PK coupling:  [L](t) follows 1-compartment PK (not constant)
  • Dataset:      N=8 → N=18+ via ChEMBL + Gillis et al. (2020) integration
  • Figures:      Fig 5 (PK-coupled tolerance under clinical dosing)

Usage
-----
  # Full pipeline (MODE A only – no GPU required)
  python analysis_main.py --mode A --n_prior 1500 --out outputs/

  # Quick test (small n)
  python analysis_main.py --mode A --n_prior 100 --out outputs/ --quick

  # MODE B cross-validation (requires sbi + torch, run on RTX 3090)
  python analysis_main.py --mode B --n_sim 100000 --out outputs/

Outputs
-------
  outputs/raw_results.csv
  outputs/experiment_summary.json
  outputs/results_table.tex
  outputs/Fig1_model.png  …  Fig5_pk_coupled.png
  outputs/sensitivity_results.json
"""

import argparse
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from typing import Optional

from ode_model   import THETA_CELL_DEFAULT, simulate_compound, compute_summary_stats, compute_naive_signal
from pk_model    import build_L_func, make_L_constant, PK_LIBRARY
from abc_sampler import (abc_rejection_multi_seed, obs_stats_from_ec50,
                          sanity_check_all, ABCResult)
from data_loader import build_dataset

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════
# Rodent validation data (V2): published ED50 shift ratios
# Reference: Bilsky et al. (1996); Picker et al. (2005); Zernig et al. (2024)
# SR-17018: Schmid et al. 2017 Cell 171:1165-1175 (Fig 4, 6-day tail-flick)
# Buprenorphine: Duttaroy & Yoburn 1995 Anesthesiology 82:1226-1236
# ═══════════════════════════════════════════════════════════════════
RODENT_ED50_RATIOS = {
    "sufentanil"   : 1.8,
    "fentanyl"     : 2.9,
    "SR-17018"     : 2.5,   # Schmid 2017: reduced tolerance vs. morphine
    "oliceridine"  : 3.2,
    "cebranopadol" : 3.5,
    "buprenorphine": 4.1,   # partial agonist; ceiling effect
    "DAMGO"        : 4.8,
    "herkinorin"   : 5.1,   # [verify] Kliewer 2019 Sci Signal
    "morphine"     : 6.0,   # reference
    "enkephalin"   : 7.8,
}

# Clinical rank order (V3): increasing tolerance liability
CLINICAL_RANK_ORDER = ["sufentanil", "fentanyl", "morphine", "enkephalin"]


# ═══════════════════════════════════════════════════════════════════
# Helper utilities
# ═══════════════════════════════════════════════════════════════════

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((np.mean(a) - np.mean(b)) / (pooled_std + 1e-12))


# ═══════════════════════════════════════════════════════════════════
# STEP 1 – Sanity checks
# ═══════════════════════════════════════════════════════════════════

def step1_sanity(theta_cell: dict) -> bool:
    sc = sanity_check_all(theta_cell, verbose=True)
    if not sc["passed"]:
        raise RuntimeError("Sanity checks FAILED. Aborting inference.")
    return True


# ═══════════════════════════════════════════════════════════════════
# STEP 2 – ABC inference across all compounds
# ═══════════════════════════════════════════════════════════════════

def step2_abc_inference(
    dataset    : pd.DataFrame,
    theta_cell : dict,
    n_prior    : int   = 1500,
    seeds      : list  = None,
    quick      : bool  = False,
    out_dir    : str   = "outputs",
) -> tuple[list, pd.DataFrame]:
    """Returns (abc_results, processed_dataset)."""
    """Run ABC rejection for every compound in dataset."""
    if seeds is None:
        seeds = [42, 43, 44, 45, 46]

    # Named reference compounds (always processed; used for validation)
    NAMED_CPDS = {"morphine", "fentanyl", "damgo", "enkephalin", "oliceridine",
                  "sufentanil", "cebranopadol", "trv130", "pzm21",
                  "oxycodone", "buprenorphine", "methadone", "herkinorin",
                  # Schmid 2017 G-biased agonists
                  "sr-17018", "sr-15099", "sr-14968", "sr-14969",
                  "sr-8595", "sr-11065", "sr-20382", "sr-20437",
                  "sr-15098", "sr-11501"}

    if quick:
        # quick=True → named compounds only (n_prior/seeds controlled by caller args)
        mask = dataset["compound"].str.lower().str.strip().isin(NAMED_CPDS)
        dataset = dataset[mask].copy()
        print(f"[NAMED-ONLY MODE] n_prior={n_prior}, seeds={seeds}, N={len(dataset)} compounds")

    results = []
    print(f"\n── MODE A: ABC Rejection Inference ─────────────────────")
    print(f"   n_prior={n_prior}, seeds={seeds}, N={len(dataset)} compounds\n")

    for _, row in dataset.iterrows():
        name = row["compound"]

        # Build observed summary statistics from EC50 data
        s_obs = obs_stats_from_ec50(
            EC50_G_nM   = row["EC50_G_nM"],
            EC50_barr_nM= row["EC50_barr_nM"],
            Emax_G      = row.get("Emax_G"),
            Emax_barr   = row.get("Emax_barr"),
            theta_cell  = theta_cell,
        )

        # [L](t): constant = geometric mean EC50 (in vitro inference)
        L_func = make_L_constant(
            float(np.sqrt(row["EC50_G_nM"] * row["EC50_barr_nM"]))
        )

        t0  = time.time()
        res = abc_rejection_multi_seed(
            compound_name = name,
            s_obs         = s_obs,
            theta_cell    = theta_cell,
            L_func        = L_func,
            n_prior       = n_prior,
            quantile      = 0.05,
            seeds         = seeds,
            verbose       = True,
        )
        res_time = time.time() - t0
        print(f"    wall-clock: {res_time/60:.1f} min")
        results.append(res)

    return results, dataset   # return possibly-filtered dataset so callers stay in sync


# ═══════════════════════════════════════════════════════════════════
# STEP 3 – Tolerance trajectory predictions (constant [L])
# ═══════════════════════════════════════════════════════════════════

def step3_tolerance_predictions(
    results    : list[ABCResult],
    dataset    : pd.DataFrame,
    theta_cell : dict,
    t_hours    : float = 72.0,
) -> pd.DataFrame:
    """Predict 72-h Tol for each compound using median τ_bias."""
    rows = []
    for res, (_, row) in zip(results, dataset.iterrows()):
        emax_g = row.get("Emax_G")
        # Guard pandas NaN (truthy in Python, not None)
        import math as _math
        if emax_g is None or (isinstance(emax_g, float) and _math.isnan(emax_g)):
            emax_g = 0.9
        theta_lig = {
            "k_on"    : 0.1,
            "k_off"   : 0.05,
            "E_max"   : float(emax_g),
            "K_half"  : 0.5,
            "tau_bias": res.tau_bias_median,
        }
        L_func = make_L_constant(float(row["EC50_G_nM"]))
        try:
            sim         = simulate_compound(theta_lig, theta_cell, L_func,
                                            t_span=(0, t_hours * 3600))
            S_ref_naive = compute_naive_signal(theta_lig, theta_cell, L_func,
                                               t_span=(0, t_hours * 3600), n_points=200)
            SG  = sim["S_G"]
            ref = S_ref_naive if S_ref_naive > 1e-12 else float(np.max(SG))
            tol72 = float(np.clip(1.0 - SG[-1] / ref, 0.0, 1.0))
        except Exception:
            tol72 = np.nan

        rows.append({
            "compound"      : res.compound,
            "tau_bias_hat"  : res.tau_bias_median,
            "tau_bias_ci_lo": res.tau_bias_ci95[0],
            "tau_bias_ci_hi": res.tau_bias_ci95[1],
            "Tol_72h"       : tol72,
            "BF"            : float(row["BF"]),
            "EC50_G_nM"     : float(row["EC50_G_nM"]),
            "EC50_barr_nM"  : float(row["EC50_barr_nM"]),
            "source"        : row.get("source", "unknown"),
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════
# STEP 4 – PK-coupled tolerance prediction (NEW: v2.0)
# ═══════════════════════════════════════════════════════════════════

# Standard clinical IV doses [mg] and molecular weights
CLINICAL_DOSES = {
    "morphine"     : (10.0,  285.34),   # 10 mg IV
    "fentanyl"     : (0.1,   336.47),   # 100 μg IV
    "sufentanil"   : (0.01,  386.55),   # 10 μg IV
    "oliceridine"  : (1.5,   398.50),   # FDA label starting dose
    "oxycodone"    : (10.0,  315.37),   # oral
    "hydromorphone": (2.0,   285.34),   # 2 mg IV
    "buprenorphine": (0.4,   467.64),   # 0.4 mg SL
    "methadone"    : (10.0,  309.45),   # oral
    "cebranopadol" : (0.2,   414.54),   # oral [μg → mg: 200 μg]
}


def step4_pk_coupled(
    pred_df    : pd.DataFrame,
    dataset    : pd.DataFrame,
    theta_cell : dict,
    out_dir    : str  = "outputs",
    regimen    : str  = "iv_multi",    # "constant" | "iv_bolus" | "iv_multi"
    interval_h : float = 4.0,
    n_doses    : int   = 18,           # 72h / 4h
) -> pd.DataFrame:
    """
    Re-simulate tolerance using PK-coupled [L](t) for compounds with
    clinical PK data. Adds column 'Tol_72h_PK' to pred_df.
    """
    tol_pk_list = []

    for _, row in pred_df.iterrows():
        name = row["compound"].lower()
        tau  = row["tau_bias_hat"]

        # Get Emax from dataset
        ds_row  = dataset[dataset["compound"].str.lower() == name]
        emax_G  = float(ds_row["Emax_G"].values[0]) if len(ds_row) and ds_row["Emax_G"].values[0] else 0.9
        ec50_G  = float(ds_row["EC50_G_nM"].values[0]) if len(ds_row) else 50.0

        theta_lig = {
            "k_on"    : 0.1,
            "k_off"   : 0.05,
            "E_max"   : emax_G,
            "K_half"  : 0.5,
            "tau_bias": tau,
        }

        # Build PK-coupled L(t) if available, else constant
        dose_info = CLINICAL_DOSES.get(name)
        pk_params = PK_LIBRARY.get(name)

        if dose_info is not None and pk_params is not None and regimen != "constant":
            dose_mg, MW = dose_info
            try:
                L_func = build_L_func(
                    compound_name = name,
                    EC50_G_nM     = ec50_G,
                    dose_mg       = dose_mg,
                    regimen       = regimen,
                    interval_h    = interval_h,
                    n_doses       = n_doses,
                )
            except Exception:
                L_func = make_L_constant(ec50_G)
        else:
            L_func = make_L_constant(ec50_G)

        try:
            sim   = simulate_compound(theta_lig, theta_cell, L_func,
                                       t_span=(0, 72 * 3600))
            tol72 = float(sim["Tol"][-1])
        except Exception:
            tol72 = np.nan

        tol_pk_list.append(tol72)

    pred_df = pred_df.copy()
    pred_df["Tol_72h_PK"] = tol_pk_list
    return pred_df


# ═══════════════════════════════════════════════════════════════════
# STEP 5 – Validation (V2 rodent + V3 clinical)
# ═══════════════════════════════════════════════════════════════════

def step5_validation(pred_df: pd.DataFrame) -> dict:
    """Compute Spearman / Pearson correlations for V2 and V3."""
    v2_rows = pred_df[pred_df["compound"].str.lower().isin(
        [k.lower() for k in RODENT_ED50_RATIOS])].copy()
    v2_rows["ED50_ratio"] = v2_rows["compound"].str.lower().map(
        {k.lower(): v for k, v in RODENT_ED50_RATIOS.items()})
    v2_rows = v2_rows.dropna(subset=["ED50_ratio", "Tol_72h"])

    nan_stat = type("obj", (object,), {"statistic": np.nan, "pvalue": np.nan})()
    if len(v2_rows) >= 2:
        v2_sp = stats.spearmanr(v2_rows["Tol_72h"], v2_rows["ED50_ratio"])
        v2_pe = stats.pearsonr (v2_rows["Tol_72h"], v2_rows["ED50_ratio"])
    else:
        print(f"  [V2] Insufficient matched compounds (n={len(v2_rows)} < 2); skipping.")
        v2_sp = nan_stat
        v2_pe = nan_stat

    # V3 clinical rank
    v3_rows = pred_df[pred_df["compound"].str.lower().isin(
        [c.lower() for c in CLINICAL_RANK_ORDER])].copy()
    v3_rows["clinical_rank"] = v3_rows["compound"].str.lower().map(
        {c.lower(): i for i, c in enumerate(CLINICAL_RANK_ORDER)})
    v3_rows = v3_rows.dropna(subset=["clinical_rank", "Tol_72h"]) \
                      .sort_values("clinical_rank")

    if len(v3_rows) >= 3:
        v3_sp = stats.spearmanr(v3_rows["Tol_72h"], v3_rows["clinical_rank"])
    else:
        v3_sp = type("obj", (object,), {"statistic": np.nan, "pvalue": np.nan})()

    def _safe(val):
        try:
            v = float(val)
            return None if np.isnan(v) else round(v, 4)
        except Exception:
            return None

    return {
        "V2_n"           : len(v2_rows),
        "V2_spearman_rho": _safe(v2_sp.statistic),
        "V2_spearman_p"  : _safe(v2_sp.pvalue),
        "V2_pearson_r"   : _safe(v2_pe.statistic),
        "V2_pearson_p"   : _safe(v2_pe.pvalue),
        "V3_n"           : len(v3_rows),
        "V3_spearman_rho": _safe(v3_sp.statistic),
        "V3_spearman_p"  : _safe(v3_sp.pvalue),
    }


# ═══════════════════════════════════════════════════════════════════
# STEP 6 – Figures
# ═══════════════════════════════════════════════════════════════════

PALETTE = {  # Warming muted earth-tone palette (Ku's approved palette)
    "sufentanil"   : "#5B8DB8",
    "fentanyl"     : "#4AACB0",
    "oliceridine"  : "#7AAF7A",
    "TRV130"       : "#7AAF7A",   # same as oliceridine (identical compound)
    "morphine"     : "#C94F4A",
    "enkephalin"   : "#E8943A",
    "DAMGO"        : "#B07AB0",
    "cebranopadol" : "#8C6B3E",
    "herkinorin"   : "#7A7A7A",
    "default"      : "#999999",
}

# ── Journal figure style (Ku-approved) ─────────────────────────────
FS_LABEL  = 26   # axis label fontsize
FS_AXIS   = 16   # axis title / annotation
FS_TICK   = 15   # tick label
FS_PANEL  = 28   # panel letter (A, B, C …)
FS_BAR    = 10   # bar / data label (max 10)
PANEL_Y   = 1.18 # panel-letter y in axes-fraction coords
HSPACE    = 0.55
WSPACE    = 0.38


def plot_fig1_model_overview(theta_cell, out_dir):
    """Fig 1: State-transition diagram proxy + τ_bias trajectory range."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 8),
                              gridspec_kw={"hspace": HSPACE, "wspace": WSPACE})

    # ── Panel A placeholder (5-state diagram) ──────────────────────
    axes[0].axis("off")
    axes[0].text(0.5, 0.5,
                 "State-transition diagram\n(see manuscript Figure 1A)",
                 ha="center", va="center", fontsize=FS_AXIS,
                 transform=axes[0].transAxes, color="#555555")
    axes[0].text(-0.05, PANEL_Y, "A", transform=axes[0].transAxes,
                 fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")

    # ── Panel B: tolerance trajectories for τ ∈ {-2, 0, +2} ───────
    ax = axes[1]
    L_func = make_L_constant(50.0)
    theta_base = {"k_on": 0.1, "k_off": 0.05, "E_max": 0.9, "K_half": 0.5}
    try:
        S_ref_naive = compute_naive_signal(
            {**theta_base, "tau_bias": 0.0}, theta_cell, L_func,
            t_span=(0, 72 * 3600), n_points=200)
    except Exception:
        S_ref_naive = None

    for tau, lbl, col in [(-2, "τ = −2  (G-biased)",      "#5B8DB8"),
                            ( 0, "τ =  0  (reference)",     "#C94F4A"),
                            (+2, "τ = +2  (β-arr biased)",  "#E8943A")]:
        theta_lig = {**theta_base, "tau_bias": tau}
        sim = simulate_compound(theta_lig, theta_cell, L_func,
                                 t_span=(0, 72 * 3600), n_points=300)
        ref = S_ref_naive if (S_ref_naive and S_ref_naive > 1e-12) else float(np.max(sim["S_G"]))
        Tol_traj = np.clip(1.0 - sim["S_G"] / ref, 0.0, 1.0)
        ax.plot(sim["t"][1:] / 3600, Tol_traj[1:], color=col, lw=2.5, label=lbl)

    ax.set_xlabel("Time (h)", fontsize=FS_LABEL)
    ax.set_ylabel("Tolerance index  Tol(t)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.legend(fontsize=FS_AXIS, loc="lower right", frameon=True, framealpha=0.9)
    ax.set_xlim(0, 72)
    ax.set_ylim(-0.02, 1.08)
    ax.text(-0.08, PANEL_Y, "B", transform=ax.transAxes,
            fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")
    ax.set_title("Simulated tolerance trajectories",
                 fontsize=FS_AXIS, loc="left", pad=4)

    plt.savefig(os.path.join(out_dir, "Fig1_model_overview.png"),
                dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.join(out_dir, 'Fig1_model_overview.png')}")


def plot_fig3_tolerance_boxplots(pred_df, out_dir):
    """Fig 3: τ_bias estimates ordered by Tol_72h."""
    df = pred_df.sort_values("Tol_72h")
    n  = len(df)
    bar_h = min(0.65, 5.0 / max(n, 1))  # adaptive bar height, no overlap

    fig, ax = plt.subplots(figsize=(20, max(6, n * 0.9)))

    colors = [PALETTE.get(c, PALETTE["default"]) for c in df["compound"]]
    bars = ax.barh(range(n), df["tau_bias_hat"], color=colors,
                   xerr=[(df["tau_bias_hat"] - df["tau_bias_ci_lo"]),
                         (df["tau_bias_ci_hi"] - df["tau_bias_hat"])],
                   error_kw={"elinewidth": 1.8, "capsize": 5, "ecolor": "#444444"},
                   height=bar_h, zorder=3)

    ax.set_yticks(range(n))
    ax.set_yticklabels(df["compound"], fontsize=FS_AXIS)
    ax.set_xlabel("τ̂_bias  (posterior median ± 95% CI)", fontsize=FS_LABEL)
    ax.axvline(0,    color="#333333", lw=1.2, ls="--", zorder=2)
    ax.axvline(-0.5, color="#C94F4A", lw=2.0, ls=":",  zorder=2,
               label="G-bias threshold  τ = −0.5")
    ax.legend(fontsize=FS_AXIS, loc="lower right", frameon=True, framealpha=0.9)
    ax.tick_params(labelsize=FS_TICK)
    ax.set_title("τ_bias estimates ordered by predicted 72-h tolerance",
                 fontsize=FS_AXIS, loc="left", pad=4)
    ax.text(-0.06, PANEL_Y, "A", transform=ax.transAxes,
            fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")
    ax.grid(axis="x", alpha=0.3, zorder=1)

    plt.savefig(os.path.join(out_dir, "Fig3_tau_bias_barplot.png"),
                dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.join(out_dir, 'Fig3_tau_bias_barplot.png')}")


def plot_fig4_validation(pred_df, out_dir):
    """Fig 4: V2 rodent scatter + V3 clinical rank."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 9),
                              gridspec_kw={"hspace": HSPACE, "wspace": WSPACE})

    # ── Panel A: V2 rodent ────────────────────────────────────────
    v2 = pred_df[pred_df["compound"].str.lower().isin(
        [k.lower() for k in RODENT_ED50_RATIOS])].copy()
    v2["ED50_ratio"] = v2["compound"].str.lower().map(
        {k.lower(): v for k, v in RODENT_ED50_RATIOS.items()})
    v2 = v2.dropna(subset=["ED50_ratio", "Tol_72h"])

    ax = axes[0]
    for _, r in v2.iterrows():
        col = PALETTE.get(r["compound"], PALETTE["default"])
        ax.scatter(r["Tol_72h"], r["ED50_ratio"],
                   color=col, s=120, zorder=3, edgecolors="white", linewidths=0.8)
        ax.annotate(r["compound"], (r["Tol_72h"], r["ED50_ratio"]),
                    fontsize=FS_BAR + 2, ha="left", va="bottom",
                    xytext=(4, 4), textcoords="offset points")

    if len(v2) >= 2:
        sp = stats.spearmanr(v2["Tol_72h"], v2["ED50_ratio"])
        m, b = np.polyfit(v2["Tol_72h"], v2["ED50_ratio"], 1)
        xs = np.linspace(v2["Tol_72h"].min(), v2["Tol_72h"].max(), 50)
        ax.plot(xs, m * xs + b, "k--", lw=1.5, alpha=0.5)
        title_a = (f"V2 Rodent validation\n"
                   f"Spearman ρ = {sp.statistic:.3f},  p = {sp.pvalue:.3f}")
    else:
        title_a = "V2 Rodent validation\n(insufficient data)"
    ax.set_title(title_a, fontsize=FS_AXIS, loc="left", pad=4)
    ax.set_xlabel("Predicted  Tol(72h)", fontsize=FS_LABEL)
    ax.set_ylabel("Observed ED₅₀ ratio  (tolerant / naïve)", fontsize=FS_LABEL)
    ax.tick_params(labelsize=FS_TICK)
    ax.text(-0.10, PANEL_Y, "A", transform=ax.transAxes,
            fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")

    # ── Panel B: V3 clinical rank ─────────────────────────────────
    v3 = pred_df[pred_df["compound"].str.lower().isin(
        [c.lower() for c in CLINICAL_RANK_ORDER])].copy()
    v3["clinical_rank"] = v3["compound"].str.lower().map(
        {c.lower(): i + 1 for i, c in enumerate(CLINICAL_RANK_ORDER)})
    v3["model_rank"] = v3["Tol_72h"].rank()
    v3 = v3.dropna(subset=["clinical_rank", "model_rank"])

    ax = axes[1]
    for _, r in v3.iterrows():
        col = PALETTE.get(r["compound"], PALETTE["default"])
        ax.scatter(r["clinical_rank"], r["model_rank"],
                   color=col, s=140, zorder=3, edgecolors="white", linewidths=0.8)
        ax.annotate(r["compound"], (r["clinical_rank"], r["model_rank"]),
                    fontsize=FS_BAR + 2, ha="left", va="bottom",
                    xytext=(4, 4), textcoords="offset points")

    ax.plot([1, 4], [1, 4], "k--", lw=1.5, alpha=0.4, label="perfect concordance")
    ax.set_xlabel("Clinical tolerance rank  (established)", fontsize=FS_LABEL)
    ax.set_ylabel("Model tolerance rank", fontsize=FS_LABEL)
    ax.set_title("V3 Clinical consistency", fontsize=FS_AXIS, loc="left", pad=4)
    ax.tick_params(labelsize=FS_TICK)
    ax.legend(fontsize=FS_AXIS, loc="lower right", frameon=True, framealpha=0.9)
    ax.text(-0.10, PANEL_Y, "B", transform=ax.transAxes,
            fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")

    plt.savefig(os.path.join(out_dir, "Fig4_validation.png"),
                dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.join(out_dir, 'Fig4_validation.png')}")


def plot_fig5_pk_coupled(pred_df, dataset, theta_cell, out_dir):
    """
    Fig 5 (NEW): PK-coupled tolerance trajectories under multiple-dose regimen.
    Shows morphine, fentanyl, sufentanil with q4h IV dosing vs constant [L].
    """
    compounds_to_plot = ["morphine", "fentanyl", "sufentanil"]
    fig, axes = plt.subplots(1, 3, figsize=(20, 8), sharey=True,
                              gridspec_kw={"wspace": WSPACE})

    for ax, name in zip(axes, compounds_to_plot):
        row = pred_df[pred_df["compound"].str.lower() == name]
        if row.empty:
            ax.set_title(name)
            continue
        row = row.iloc[0]
        tau = row["tau_bias_hat"]
        ds_row = dataset[dataset["compound"].str.lower() == name]
        ec50_G = float(ds_row["EC50_G_nM"].values[0]) if len(ds_row) else 21.0
        emax_G = float(ds_row["Emax_G"].values[0]) if len(ds_row) and ds_row["Emax_G"].values[0] else 0.9

        theta_lig = {"k_on": 0.1, "k_off": 0.05,
                     "E_max": emax_G, "K_half": 0.5, "tau_bias": tau}
        col = PALETTE.get(name, PALETTE["default"])

        # Constant [L] — use naive reference for physically correct Tol(t)
        L_const = make_L_constant(ec50_G)
        # Compute naive signal once (k_p=0, k_e=0; same binding params)
        try:
            S_ref_naive = compute_naive_signal(theta_lig, theta_cell, L_const,
                                               t_span=(0, 72 * 3600), n_points=200)
        except Exception:
            S_ref_naive = None

        sim_c = simulate_compound(theta_lig, theta_cell, L_const,
                                   t_span=(0, 72 * 3600), n_points=400)
        ref_c = S_ref_naive if (S_ref_naive and S_ref_naive > 1e-12) else float(np.max(sim_c["S_G"]))
        Tol_c = np.clip(1.0 - sim_c["S_G"] / ref_c, 0.0, 1.0)
        # Skip first point (t=0: f_L=0 → Tol artificially=1.0 before drug binds)
        ax.plot(sim_c["t"][1:] / 3600, Tol_c[1:], color=col,
                lw=2.5, ls="--", label="constant [L]")

        # PK-coupled multiple dose
        dose_info = CLINICAL_DOSES.get(name)
        if dose_info and PK_LIBRARY.get(name):
            dose_mg, MW = dose_info
            try:
                L_pk = build_L_func(name, ec50_G, dose_mg=dose_mg,
                                    regimen="iv_multi", interval_h=4.0, n_doses=18)
                sim_pk = simulate_compound(theta_lig, theta_cell, L_pk,
                                            t_span=(0, 72 * 3600), n_points=400)
                ref_pk = S_ref_naive if (S_ref_naive and S_ref_naive > 1e-12) else float(np.max(sim_pk["S_G"]))
                Tol_pk = np.clip(1.0 - sim_pk["S_G"] / ref_pk, 0.0, 1.0)
                ax.plot(sim_pk["t"][1:] / 3600, Tol_pk[1:], color=col,
                        lw=2.5, ls="-", label="PK-coupled (q4h IV)")
            except Exception as e:
                print(f"  PK sim failed for {name}: {e}")

        ax.set_xlim(0, 72)
        ax.set_ylim(-0.02, 1.08)
        ax.set_xlabel("Time (h)", fontsize=FS_LABEL)
        ax.set_title(f"{name.capitalize()}  (τ̂ = {tau:+.2f})",
                     fontsize=FS_AXIS, loc="left", pad=4)
        ax.tick_params(labelsize=FS_TICK)
        ax.legend(fontsize=FS_AXIS - 2, loc="lower right",
                  frameon=True, framealpha=0.9)
        panel_letter = "ABC"[compounds_to_plot.index(name)]
        ax.text(-0.08, PANEL_Y, panel_letter, transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")

    axes[0].set_ylabel("Tolerance index  Tol(t)", fontsize=FS_LABEL)
    # No suptitle per Ku's style guide
    plt.savefig(os.path.join(out_dir, "Fig5_pk_coupled.png"),
                dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.join(out_dir, 'Fig5_pk_coupled.png')}")


# ═══════════════════════════════════════════════════════════════════
# STEP 7 – Save outputs
# ═══════════════════════════════════════════════════════════════════

def save_outputs(pred_df, val_stats, out_dir):
    ensure_dir(out_dir)

    # raw_results.csv
    pred_df.to_csv(os.path.join(out_dir, "raw_results.csv"), index=False)

    # experiment_summary.json
    summary = {
        "N_compounds"   : len(pred_df),
        "tau_bias_range": [round(pred_df["tau_bias_hat"].min(), 3),
                           round(pred_df["tau_bias_hat"].max(), 3)],
        "Tol_72h_range" : [round(pred_df["Tol_72h"].min(), 3),
                           round(pred_df["Tol_72h"].max(), 3)],
        "validation"    : val_stats,
        "tau_threshold" : -0.5,
        "compounds_below_threshold": list(
            pred_df[pred_df["tau_bias_hat"] < -0.5]["compound"]),
    }
    with open(os.path.join(out_dir, "experiment_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # results_table.tex
    tex_rows = []
    for _, r in pred_df.sort_values("Tol_72h").iterrows():
        tex_rows.append(
            f"  {r['compound']:<20s} & ${r['tau_bias_hat']:+.3f}$ "
            f"[${r['tau_bias_ci_lo']:+.3f}$, ${r['tau_bias_ci_hi']:+.3f}$] "
            f"& ${r['BF']:+.2f}$ & ${r['Tol_72h']:.3f}$ \\\\"
        )
    tex = (
        "\\begin{table}[h!]\n\\centering\n"
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        "Compound & $\\hat{\\tau}_{\\mathrm{bias}}$ (95\\% CI) & BF & Tol$_{72h}$ \\\\\n"
        "\\midrule\n" +
        "\n".join(tex_rows) +
        "\n\\bottomrule\n\\end{tabular}\n"
        "\\caption{ABC posterior estimates of $\\tau_{\\mathrm{bias}}$.}\n"
        "\\label{tab:results}\n\\end{table}"
    )
    with open(os.path.join(out_dir, "results_table.tex"), "w") as f:
        f.write(tex)

    print(f"\n── Outputs saved to: {out_dir}/")
    print(f"   raw_results.csv | experiment_summary.json | results_table.tex")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main(args):
    ensure_dir(args.out)
    theta_cell = THETA_CELL_DEFAULT.copy()

    print("=" * 60)
    print(" SIGMA-μOR-SBI v2.0  |  Cell Systems submission")
    print("=" * 60)

    # 1. Sanity checks
    print("\n[1/7] Sanity checks...")
    step1_sanity(theta_cell)

    # 2. Load dataset
    print("[2/7] Building dataset...")
    dataset = build_dataset(save_raw=True, data_dir=os.path.join(args.out, "..", "data"))

    # 3. ABC inference
    print("\n[3/7] Running ABC inference (MODE A)...")
    results, dataset = step2_abc_inference(   # dataset may be filtered in quick mode
        dataset    = dataset,
        theta_cell = theta_cell,
        n_prior    = args.n_prior,
        seeds      = args.seeds_list,
        quick      = args.quick,
        out_dir    = args.out,
    )

    # 4. Tolerance predictions (constant [L])
    print("\n[4/7] Predicting 72-h tolerance (constant [L])...")
    pred_df = step3_tolerance_predictions(results, dataset, theta_cell)

    # 5. PK-coupled predictions (new)
    print("\n[5/7] PK-coupled predictions...")
    pred_df = step4_pk_coupled(pred_df, dataset, theta_cell,
                                out_dir=args.out, regimen="iv_multi")

    # 6. Validation
    print("\n[6/7] Validation (V2 rodent, V3 clinical)...")
    val_stats = step5_validation(pred_df)
    v2r = val_stats['V2_spearman_rho']
    v2p = val_stats['V2_spearman_p']
    print(f"  V2: Spearman ρ={v2r:.3f}, p={v2p:.4f}" if (v2r is not None) else "  V2: [insufficient data]")
    print(f"  V3: Spearman ρ={val_stats['V3_spearman_rho']}, p={val_stats['V3_spearman_p']}")

    # 7. Figures + outputs
    print("\n[7/7] Generating figures and saving outputs...")
    plot_fig1_model_overview(theta_cell, args.out)
    plot_fig3_tolerance_boxplots(pred_df, args.out)
    plot_fig4_validation(pred_df, args.out)
    plot_fig5_pk_coupled(pred_df, dataset, theta_cell, args.out)
    save_outputs(pred_df, val_stats, args.out)

    print("\n" + "=" * 60)
    print(" Pipeline complete.")
    print(f" N_compounds : {len(pred_df)}")
    print(f" τ_bias range: [{pred_df['tau_bias_hat'].min():.3f}, {pred_df['tau_bias_hat'].max():.3f}]")
    v2r = val_stats['V2_spearman_rho']
    print(f" V2 Spearman : ρ={v2r:.3f}" if v2r is not None else " V2 Spearman : [insufficient data]")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SIGMA-μOR-SBI v2.0")
    parser.add_argument("--mode",    default="A",    choices=["A", "B"])
    parser.add_argument("--n_prior", default=1500,   type=int)
    parser.add_argument("--n_sim",   default=100000, type=int, help="MODE B only")
    parser.add_argument("--out",     default="outputs")
    parser.add_argument("--quick",   action="store_true",
                        help="Named-compounds only filter (speed mode)")
    parser.add_argument("--seeds",   default="42,43,44,45,46",
                        help="Comma-separated seeds, e.g. 42,43,44,45,46")
    args = parser.parse_args()
    args.seeds_list = [int(s) for s in args.seeds.split(",")]
    main(args)
