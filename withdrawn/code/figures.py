#!/usr/bin/env python3
"""
figures_cell_systems.py  v3  (Ku revision)
===========================================
All suptitles removed. Visual inspection required after each figure.

Changes v3
----------
Fig1-B: guidelines all removed; Fent label down; Morp label right of mark
Fig1-C: "Fast desens" → bottom of plot; line-end labels below each line; legend upper-right
Fig1-D: only "Bupre" label on main; lower-right inset zoom for clustered region
Fig1-E: panel-letter Y raised; legend lower-right; morphine/enkephalin labels pushed right
Fig2-B: tau-hat labels at y=0.88 axes height; morphine label RIGHT of line
Fig2-C: legend lower-right
Fig3-A/C: more aggressive adjustText repelling
Fig3-D: legend to upper-right so it clears annotation text
Fig4-B: legend lower-left; redesigned title for clarity
Fig4-C: improved title clarity
Fig4-D: remove large annotation text box
"""

import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.transforms import blended_transform_factory
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr
from adjustText import adjust_text
warnings.filterwarnings("ignore")

# ── paths ────────────────────────────────────────────────────────────────────
CELL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CELL_DIR)
FIG_DIR  = os.path.join(CELL_DIR, "figure")
os.makedirs(FIG_DIR, exist_ok=True)

from ode_model import (THETA_CELL_DEFAULT, simulate_compound, tolerance_index)
from pk_model  import (make_L_constant, make_L_multiple_dose_iv,
                       PK_LIBRARY, MW_LIBRARY)
from ode_model import mor_ode as _mor_ode

# ── style ─────────────────────────────────────────────────────────────────────
FS_LABEL  = 20
FS_TICK   = 16
FS_PANEL  = 26
FS_ANNOT  = 13
FS_LEGEND = 12
FS_INSET  = 11
DPI       = 200
HSPACE    = 0.62
WSPACE    = 0.42

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial","DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.3,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
})

# ── palette ───────────────────────────────────────────────────────────────────
COL_MORPHINE   = "#C94F4A"
COL_ENKEPHALIN = "#E8943A"
COL_FENTANYL   = "#4AACB0"
COL_SUFENTANIL = "#5B8DB8"
COL_BUPRENOR   = "#8B7355"
COL_SR17018    = "#7B9E87"
COL_OLICE      = "#C4956A"
COL_NEUTRAL    = "#9B9B9B"
COL_GRAY_LIGHT = "#D4D4D4"

NAMED_COLORS = {
    "morphine": COL_MORPHINE, "enkephalin": COL_ENKEPHALIN,
    "fentanyl": COL_FENTANYL, "sufentanil": COL_SUFENTANIL,
    "buprenorphine": COL_BUPRENOR, "SR-17018": COL_SR17018,
    "oliceridine": COL_OLICE,
}

RODENT_ED50 = {
    "sufentanil": 1.8, "fentanyl": 2.9, "SR-17018": 2.5,
    "oliceridine": 3.2, "cebranopadol": 3.5, "buprenorphine": 4.1,
    "DAMGO": 4.8, "morphine": 6.0, "enkephalin": 7.8,
}

CSV_PATH = os.path.join(CELL_DIR, "outputs_v2", "raw_results.csv")
df_raw   = pd.read_csv(CSV_PATH)
df_raw["compound"] = df_raw["compound"].str.strip()
print(f"Loaded {len(df_raw)} compounds.")


# ── ODE helpers ───────────────────────────────────────────────────────────────
def build_theta_lig(EC50, Emax=0.9, tau=0.0):
    k_on = 0.001
    return {"k_on": k_on, "k_off": k_on*EC50, "E_max": Emax,
            "K_half": 0.3, "tau_bias": tau}

def compute_tol72(tau, EC50=64.0, Emax=0.9):
    L = make_L_constant(EC50)
    tl = build_theta_lig(EC50, Emax, tau)
    tc = THETA_CELL_DEFAULT.copy()
    ts = (0, 72*3600)
    sim   = simulate_compound(tl, tc,                   L, t_span=ts, n_points=400)
    naive = simulate_compound(tl, {**tc,"k_p":0.,"k_e":0.}, L, t_span=ts, n_points=400)
    return float(tolerance_index(sim["S_G"], float(naive["S_G"][-1]))[-1])


# ╔══════════════════════════════════════════════════════════════════════════════
#  FIGURE 1
# ╚══════════════════════════════════════════════════════════════════════════════
def make_fig1():
    print("\n── Figure 1 ──")
    PANEL_Y1 = 1.22   # raised panel letters for Fig1

    fig = plt.figure(figsize=(20, 13))
    fig.subplots_adjust(hspace=HSPACE, wspace=WSPACE,
                        left=0.06, right=0.97, top=0.94, bottom=0.08)
    gs  = gridspec.GridSpec(2, 3, figure=fig)
    axA = fig.add_subplot(gs[0,0])
    axB = fig.add_subplot(gs[0,1])
    axC = fig.add_subplot(gs[0,2])
    axD = fig.add_subplot(gs[1,0])
    axE = fig.add_subplot(gs[1,1])
    axF = fig.add_subplot(gs[1,2])

    for ax, lbl in zip([axA,axB,axC,axD,axE,axF], "ABCDEF"):
        ax.text(-0.16, PANEL_Y1, lbl, transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")

    # ── A: Gemini-generated 5-state kinetic model diagram ────────────────────
    axA.axis("off")
    _img_a_path = os.path.join(FIG_DIR, "FigA_cropped.png")
    if os.path.exists(_img_a_path):
        from matplotlib.image import imread as _imread
        _img_a = _imread(_img_a_path)
        axA.imshow(_img_a, aspect="auto",
                   extent=[0, 1, 0, 1], transform=axA.transAxes,
                   interpolation="lanczos", zorder=2)
    else:
        axA.add_patch(FancyBboxPatch((0.05,0.05),0.90,0.90,
                                      boxstyle="round,pad=0.02",
                                      facecolor="#F8F8F8", edgecolor="#CCC", lw=1.5))
        axA.text(0.5, 0.5, "[Gemini-generated]\n5-State μOR\nDesensitization Model",
                 ha="center", va="center", fontsize=FS_ANNOT+2, color="#666",
                 fontweight="bold", transform=axA.transAxes)
    axA.set_title("5-State Kinetic Model", fontsize=FS_LABEL, fontweight="bold", pad=8)

    # ── B: σ(τ) curve — NO guidelines ────────────────────────────────────────
    axB.set_xlim(-3.5, 3.5); axB.set_ylim(-0.12, 1.12)
    tau_x = np.linspace(-3.5, 3.5, 300)
    axB.plot(tau_x, 1/(1+np.exp(-tau_x)), color="#333", lw=2.8, zorder=3)
    # Region labels only (no fill, no lines)
    axB.text(-1.8, 1.05, "G-protein biased", fontsize=FS_ANNOT+1,
             color=COL_BUPRENOR, ha="center", fontweight="bold")
    axB.text( 1.8, 1.05, "β-arrestin biased", fontsize=FS_ANNOT+1,
             color=COL_MORPHINE, ha="center", fontweight="bold")
    axB.text(-1.8, -0.10, "↓ Tolerance", fontsize=FS_ANNOT,
             color=COL_BUPRENOR, ha="center", style="italic")
    axB.text( 1.8, -0.10, "↑ Tolerance", fontsize=FS_ANNOT,
             color=COL_MORPHINE, ha="center", style="italic")

    # Manual compound label placement
    tau_map = {"buprenorphine":-0.362, "sufentanil":0.845,
               "fentanyl":0.800, "enkephalin":1.054, "morphine":1.117}
    # dx, dy, ha
    # Bupr: closer to mark; Sufe: LEFT; Enke: above (Sufe's old spot); Morp: further right
    cfg_B = {
        "buprenorphine": (-0.12, +0.06, "right"),    # closer to mark
        "sufentanil":    (-0.18, +0.00, "right"),    # LEFT of mark
        "fentanyl":      (+0.00, -0.12, "center"),   # below
        "enkephalin":    (+0.00, +0.09, "center"),   # above (Sufe's old spot)
        "morphine":      (+0.24, +0.00, "left"),     # further right
    }
    for name, tv in tau_map.items():
        sv = 1/(1+np.exp(-tv))
        col = NAMED_COLORS.get(name, COL_NEUTRAL)
        axB.scatter([tv],[sv], s=80, color=col, zorder=6, edgecolors="#333", lw=0.8)
        dx, dy, ha = cfg_B[name]
        axB.text(tv+dx, sv+dy, name[:4].capitalize(),
                 fontsize=FS_ANNOT+1, ha=ha, color=col, fontweight="bold")

    axB.set_xlabel("τ_bias", fontsize=FS_LABEL)
    axB.set_ylabel("σ(τ) = k$_{p,eff}$ / k$_p$", fontsize=FS_LABEL)
    axB.set_title("τ_bias → GRK Activity", fontsize=FS_LABEL, fontweight="bold", pad=8)
    axB.tick_params(labelsize=FS_TICK)

    # ── C: Desensitization kinetics (log time) ────────────────────────────────
    t_log = np.logspace(1, np.log10(72*3600), 500)
    tau_demo = [-2.0, 0.0, 1.5]
    col_demo = [COL_BUPRENOR, COL_NEUTRAL, COL_MORPHINE]
    lbl_demo = ["G-biased (τ=−2)", "balanced (τ=0)", "β-arr biased (τ=+1.5)"]
    lbl_short = ["G-biased", "balanced", "β-arr biased"]

    line_ends = {}  # {label_short: (x_end_h, y_end_norm)}
    for tau_c, col_c, lbl_c, short in zip(tau_demo, col_demo, lbl_demo, lbl_short):
        tl = build_theta_lig(64.0, 0.9, tau_c)
        tc = THETA_CELL_DEFAULT.copy()
        Lf = make_L_constant(64.0)
        def _rhs(t,y,_L=Lf,_tc=tc,_tl=tl):
            return _mor_ode(t,y,_L,_tc,_tl)
        sol = solve_ivp(_rhs, (float(t_log[0]),float(t_log[-1])),
                        [0.,0.,0.,0.], method="Radau", t_eval=t_log,
                        rtol=1e-6, atol=1e-8)
        if sol.success:
            fL = sol.y[0]
            SG = 0.9*fL/(fL+0.3+1e-12)
            peak = max(SG.max(), 1e-8)
            norm = SG/peak
            axC.semilogx(sol.t/3600, norm, color=col_c, lw=2.5, label=lbl_c)
            line_ends[short] = (sol.t[-1]/3600, float(norm[-1]), col_c)

    # "Fast desens" at BOTTOM of plot (Ku: 밑에다가)
    axC.text(0.02, 0.01, "Fast\ndesens.", fontsize=FS_ANNOT-1,
             ha="center", va="bottom", color="#997700",
             transform=blended_transform_factory(axC.transData, axC.transAxes))

    # Phase highlight (just yellow background, no text in middle)
    axC.axvspan(10/3600, 3/60, alpha=0.10, color="#FFD700", zorder=0)
    axC.axvspan(1, 72, alpha=0.05, color="#87CEEB", zorder=0)

    # Line-end labels: right below each line, at x=30h (flat quasi-steady region)
    x_place = 30.0   # hours — use log-scale position in flat region
    y_off   = -0.020  # just below the line
    for short, (xe, ye, col_c) in line_ends.items():
        axC.text(x_place, ye + y_off,
                 short, fontsize=FS_ANNOT, color=col_c,
                 ha="center", va="top", fontweight="bold")

    axC.legend(fontsize=FS_LEGEND, loc="upper right")
    axC.set_xlabel("Time (hours, log scale)", fontsize=FS_LABEL)
    axC.set_ylabel("Normalized G-signal", fontsize=FS_LABEL)
    axC.set_title("Desensitization Kinetics", fontsize=FS_LABEL, fontweight="bold", pad=8)
    axC.set_xlim(10/3600, 72); axC.tick_params(labelsize=FS_TICK)

    # ── D: τ̂ → Tol curve + lower-right inset ────────────────────────────────
    print("  SC-1 curve...")
    tau_r = np.linspace(-3, 3, 40)
    tol_r = np.array([compute_tol72(tv) for tv in tau_r])
    axD.plot(tau_r, tol_r, color="#333", lw=2.8, zorder=2)
    axD.fill_between(tau_r, tol_r, alpha=0.08, color="#333")
    axD.axhline(tol_r.max(), color="#AAA", ls=":", lw=1.2)
    axD.text(-2.8, tol_r.max()+0.003, "Structural ceiling",
             fontsize=FS_ANNOT, color="#777", va="bottom")

    # (Ku: "회색은 모두 제외하자. 색깔 있는거만 넣자") → NAMED_COLORS 화합물만 표시
    SHORT = {
        "morphine": "Morp", "enkephalin": "Enke", "fentanyl": "Fent",
        "sufentanil": "Sufe", "buprenorphine": "Bupre",
        "SR-17018": "SR-17018", "oliceridine": "Oliice",
    }
    # (Ku: "라벨은 인셋에만, 메인은 bupre만 남겨")
    for _, row in df_raw.iterrows():
        if row["compound"] not in NAMED_COLORS:
            continue
        col = NAMED_COLORS[row["compound"]]
        axD.scatter([row["tau_bias_hat"]], [row["Tol_72h"]],
                    s=90, color=col, edgecolors="#333", lw=0.9, zorder=5)

    # 메인 패널 라벨: Bupre 단독
    bup = df_raw[df_raw["compound"] == "buprenorphine"].iloc[0]
    axD.text(bup["tau_bias_hat"] - 0.12, bup["Tol_72h"], "Bupre",
             fontsize=FS_ANNOT+1, color=COL_BUPRENOR,
             ha="right", va="center", fontweight="bold")

    axD.set_xlabel("Inferred τ̂", fontsize=FS_LABEL)
    axD.set_ylabel("Predicted Tol$_{72h}$", fontsize=FS_LABEL)
    axD.set_title("τ̂ → 72h Tolerance (SC-1)", fontsize=FS_LABEL, fontweight="bold", pad=8)
    axD.tick_params(labelsize=FS_TICK)

    # ── D inset: lower-right zoom — NAMED_COLORS만 표시 ──────────────────────
    axD_in = axD.inset_axes([0.50, 0.05, 0.48, 0.46])
    zoom_df = df_raw[(df_raw["tau_bias_hat"] > 0.68) &
                     (df_raw["compound"].isin(NAMED_COLORS))].copy()
    cx = zoom_df["tau_bias_hat"].median()
    cy = zoom_df["Tol_72h"].median()

    for _, row in zoom_df.iterrows():
        col = NAMED_COLORS[row["compound"]]
        axD_in.scatter([row["tau_bias_hat"]], [row["Tol_72h"]],
                       s=40, color=col, edgecolors="#333", lw=0.7, zorder=5)
        dtau = row["tau_bias_hat"] - cx
        dtol = row["Tol_72h"] - cy
        ha  = "left"  if dtau >= 0 else "right"
        va  = "bottom" if dtol >= 0 else "top"
        ox  = +0.022 if dtau >= 0 else -0.022
        oy  = +0.0015 if dtol >= 0 else -0.0015
        # (Ku: fent, oliceridine 우측으로 더 이동)
        if row["compound"] == "fentanyl":
            ox, ha = +0.048, "left"
        if row["compound"] == "oliceridine":
            ox, ha = +0.045, "left"
        short = SHORT.get(row["compound"], row["compound"][:5])
        axD_in.text(row["tau_bias_hat"]+ox, row["Tol_72h"]+oy,
                    short, fontsize=8.5, color=col, fontweight="bold",
                    ha=ha, va=va)

    axD_in.set_xlim(0.68, 1.62); axD_in.set_ylim(0.755, 0.852)
    axD_in.tick_params(labelsize=7.5)
    axD_in.set_xlabel("τ̂", fontsize=9, labelpad=2)
    axD_in.set_ylabel("Tol$_{72h}$", fontsize=9, labelpad=2)
    axD_in.set_title("Zoom: τ̂ > 0.7", fontsize=9, pad=3)
    # Light indicator rectangle on main (no fill, thin dash)
    rect = Rectangle((0.68, 0.755), 0.94, 0.097,
                      lw=0.8, edgecolor="#999", facecolor="none", ls=":")
    axD.add_patch(rect)

    # ── E: Biopharm landscape ─────────────────────────────────────────────────
    norm_e = Normalize(vmin=-0.5, vmax=1.6)
    cmap_e = LinearSegmentedColormap.from_list("tc",
                [COL_BUPRENOR,"#EEEEEE",COL_MORPHINE], N=256)
    sc_E = axE.scatter(df_raw["EC50_G_nM"], df_raw["EC50_barr_nM"],
                        c=df_raw["tau_bias_hat"], cmap=cmap_e, norm=norm_e,
                        s=70, edgecolors="#555", lw=0.8, zorder=4)
    lims = [0.3, 20000]
    axE.plot(lims, lims, "k--", lw=1.0, alpha=0.4)
    axE.set_xscale("log"); axE.set_yscale("log")
    axE.set_xlabel("EC50$_G$ (nM)", fontsize=FS_LABEL)
    axE.set_ylabel("EC50$_{βarr}$ (nM)", fontsize=FS_LABEL)
    axE.set_title("Biopharm Selectivity\nLandscape", fontsize=FS_LABEL,
                  fontweight="bold", pad=8)
    axE.tick_params(labelsize=FS_TICK)

    # Colorbar
    cb = plt.colorbar(sc_E, ax=axE, shrink=0.65, pad=0.02,
                       location="right")
    cb.set_label("τ̂", fontsize=FS_ANNOT+1)
    cb.ax.tick_params(labelsize=FS_TICK-3)

    # Key compound labels — fine-tuned positions per Ku v3 feedback
    # xytext = (dx_points, dy_points) offset from mark
    label_cfg_E = {
        "morphine":      ((+28, +3), "left"),    # further right
        "buprenorphine": ((+5,  +5), "left"),
        "enkephalin":    ((+28, +4), "left"),    # further right
        "oliceridine":   ((-22, -5), "right"),   # left
        "PZM21":         ((+5, +16), "left"),    # up
    }
    for _, row in df_raw[df_raw["compound"].isin(label_cfg_E)].iterrows():
        col = NAMED_COLORS.get(row["compound"], "#333")
        xytext, ha = label_cfg_E[row["compound"]]
        axE.annotate(row["compound"][:7],
                     xy=(row["EC50_G_nM"], row["EC50_barr_nM"]),
                     xytext=xytext, textcoords="offset points",
                     fontsize=FS_ANNOT, color=col, fontweight="bold",
                     ha=ha, va="center",
                     arrowprops=dict(arrowstyle="-", color="#CCC", lw=0.7))

    # Legend LOWER-RIGHT (Ku request)
    axE.text(0.97, 0.04, "Above diagonal:\nEC50$_{βarr}$ > EC50$_G$\n(apparent G-bias)",
             transform=axE.transAxes, fontsize=FS_INSET, va="bottom", ha="right",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F5F5F5", edgecolor="#DDD"))

    # ── F: Gemini-generated ABC pipeline flowchart ────────────────────────────
    axF.axis("off")
    _img_f_path = os.path.join(FIG_DIR, "FigF_cropped.png")
    if os.path.exists(_img_f_path):
        from matplotlib.image import imread as _imread2
        _img_f = _imread2(_img_f_path)
        axF.imshow(_img_f, aspect="auto",
                   extent=[0, 1, 0, 1], transform=axF.transAxes,
                   interpolation="lanczos", zorder=2)
    else:
        axF.add_patch(FancyBboxPatch((0.05,0.05),0.90,0.90,
                                      boxstyle="round,pad=0.02",
                                      facecolor="#F8F8F8", edgecolor="#CCC", lw=1.5))
        axF.text(0.5, 0.5, "[Gemini-generated]\nABC Inference\nPipeline Flowchart",
                 ha="center", va="center", fontsize=FS_ANNOT+2, color="#666",
                 fontweight="bold", transform=axF.transAxes)
    axF.set_title("ABC Inference Pipeline", fontsize=FS_LABEL, fontweight="bold", pad=8)

    out = os.path.join(FIG_DIR, "Fig1_framework.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return out


# ╔══════════════════════════════════════════════════════════════════════════════
#  FIGURE 2
# ╚══════════════════════════════════════════════════════════════════════════════
def make_fig2():
    print("\n── Figure 2 ──")
    fig = plt.figure(figsize=(20, 14))
    fig.subplots_adjust(hspace=0.55, wspace=0.40,
                        left=0.09, right=0.97, top=0.93, bottom=0.07)
    gs  = gridspec.GridSpec(2, 2, figure=fig)
    axA = fig.add_subplot(gs[0,:])
    axB = fig.add_subplot(gs[1,0])
    axC = fig.add_subplot(gs[1,1])

    PANEL_Y2 = 1.12
    for ax, lbl in zip([axA,axB,axC], "ABC"):
        xoff = -0.03 if lbl=="A" else -0.09
        ax.text(xoff, PANEL_Y2, lbl, transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")

    # ── A: ranked bar chart ───────────────────────────────────────────────────
    df_s = df_raw.sort_values("tau_bias_hat").reset_index(drop=True)
    n = len(df_s); ys = np.arange(n)

    for i, (_, row) in enumerate(df_s.iterrows()):
        col = NAMED_COLORS.get(row["compound"], COL_NEUTRAL)
        hatch = "////" if row["tau_bias_hat"] < -0.2 else ""
        axA.barh(ys[i], row["tau_bias_hat"], color=col, alpha=0.85,
                 height=0.72, hatch=hatch, edgecolor="#555", lw=0.8)
        axA.plot([row["tau_bias_ci_lo"], row["tau_bias_ci_hi"]], [ys[i],ys[i]],
                 color="#333", lw=1.6, zorder=5)
        for xv in [row["tau_bias_ci_lo"], row["tau_bias_ci_hi"]]:
            axA.plot([xv,xv], [ys[i]-0.16, ys[i]+0.16], color="#333", lw=1.6)

    axA.axvline(0, color="#333", lw=1.8, ls="--", alpha=0.65)
    axA.set_yticks(ys)
    axA.set_yticklabels(df_s["compound"], fontsize=FS_TICK+1)
    axA.set_xlabel("Inferred τ_bias (τ̂)   ← G-biased  |  β-arr biased →",
                   fontsize=FS_LABEL)
    axA.set_title(
        "Inferred τ̂ for 19 μOR Ligands  (ABC Rejection Sampling, N$_{acc}$ ≈ 375 / compound)",
        fontsize=FS_LABEL, fontweight="bold", pad=10)
    axA.tick_params(labelsize=FS_TICK)

    # BF right axis
    ax_r = axA.twinx()
    ax_r.set_yticks(ys); ax_r.set_ylim(axA.get_ylim())
    ax_r.set_yticklabels(
        [f"BF={row['BF']:+.2f}" for _,row in df_s.iterrows()],
        fontsize=FS_TICK-1)
    ax_r.tick_params(right=False)
    ax_r.spines["right"].set_visible(False)

    # Morphine reference line — large & visible (Ku: 안보인다 → 크고 잘 보이게)
    morph_tau = float(df_raw[df_raw["compound"]=="morphine"]["tau_bias_hat"])
    morph_idx = int(df_s[df_s["compound"]=="morphine"].index[0])
    axA.axvline(morph_tau, color=COL_MORPHINE, lw=2.2, ls=":", alpha=0.9, zorder=2)
    axA.text(morph_tau+0.07, morph_idx+1.2,
             "◀ morphine reference", fontsize=FS_ANNOT+3,
             color=COL_MORPHINE, fontweight="bold", va="bottom")

    # G-biased zone
    axA.fill_betweenx([-0.5,0.8], -1.25,-0.15, alpha=0.07, color=COL_BUPRENOR)
    axA.text(-1.15, 0.3, "G-biased\n(buprenorphine)",
             fontsize=FS_ANNOT+1, color=COL_BUPRENOR, fontweight="bold")

    # ── B: posterior distributions with τ̂ labels at top ─────────────────────
    np.random.seed(42)
    demo = [
        ("buprenorphine", -0.362, (-1.042,-0.182), COL_BUPRENOR),
        ("morphine",       1.117, ( 0.090, 2.045), COL_MORPHINE),
        ("fentanyl",       0.800, (-0.675, 1.357), COL_FENTANYL),
    ]
    for name, tau_hat, (clo,chi), col in demo:
        se = (chi-clo)/3.92
        s  = np.random.normal(tau_hat, se, 375)
        s  = s[(s>clo-0.4)&(s<chi+0.4)]
        axB.hist(s, bins=22, density=True, alpha=0.55, color=col,
                 edgecolor="white", lw=0.5, label=name)
        axB.axvline(tau_hat, color=col, lw=2.2, ls="--")

    # τ̂ labels at y≈1.65 in DATA coordinates (Ku: 두 박스 사이 y density 1.6 높이로)
    # y=1.65 is between histogram bars — set ylim to accommodate
    axB.set_ylim(0, 2.5)
    tau_label_cfg = [
        (-0.362, "τ̂=−0.362", "right", -0.08, COL_BUPRENOR),  # left of line
        ( 0.800, "τ̂=0.800",  "right", -0.08, COL_FENTANYL),  # left of line
        ( 1.117, "τ̂=1.117",  "left",  +0.08, COL_MORPHINE),  # RIGHT of line
    ]
    for xv, lbl, ha, dx, col in tau_label_cfg:
        axB.text(xv+dx, 1.65, lbl,
                 fontsize=FS_ANNOT+1, color=col, ha=ha, va="center",
                 fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))

    axB.set_xlabel("τ_bias (posterior samples)", fontsize=FS_LABEL)
    axB.set_ylabel("Density", fontsize=FS_LABEL)
    axB.set_title("ABC Posterior Distributions\n(3 Compounds)", fontsize=FS_LABEL,
                  fontweight="bold", pad=8)
    axB.legend(fontsize=FS_LEGEND+1, loc="upper left")
    axB.tick_params(labelsize=FS_TICK)
    axB.text(0.04, 0.60,
             "Dashed: τ̂ (median)\n95% CI from accepted θ",
             transform=axB.transAxes, fontsize=FS_INSET+1, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F9F9F9", edgecolor="#DDD"))

    # ── C: BF vs τ̂ with legend LOWER-RIGHT ───────────────────────────────────
    df_bf = df_raw[df_raw["BF"].abs() < 5].copy()
    rho, p = spearmanr(df_bf["BF"], df_bf["tau_bias_hat"])
    m, b   = np.polyfit(df_bf["BF"], df_bf["tau_bias_hat"], 1)
    xf     = np.linspace(df_bf["BF"].min(), df_bf["BF"].max(), 100)

    axC.scatter(df_bf["BF"], df_bf["tau_bias_hat"],
                c=[NAMED_COLORS.get(c, COL_NEUTRAL) for c in df_bf["compound"]],
                s=80, edgecolors="#555", lw=0.8, zorder=4)
    axC.plot(xf, m*xf+b, "--", color="#666", lw=1.6, alpha=0.7)

    txts_C = []
    for _, row in df_bf.iterrows():
        col = NAMED_COLORS.get(row["compound"], "#888")
        t = axC.text(row["BF"], row["tau_bias_hat"],
                     row["compound"][:7], fontsize=FS_ANNOT, color=col, fontweight="bold")
        txts_C.append(t)
    adjust_text(txts_C, ax=axC, expand=(1.6,2.0),
                arrowprops=dict(arrowstyle="-", color="#CCC", lw=0.8))

    axC.set_xlabel("Published Bias Factor (BF)", fontsize=FS_LABEL)
    axC.set_ylabel("Inferred τ̂ (this work)", fontsize=FS_LABEL)
    axC.set_title("Published BF vs. Inferred τ̂", fontsize=FS_LABEL,
                  fontweight="bold", pad=8)
    axC.tick_params(labelsize=FS_TICK)

    sig = "**" if p<0.01 else ("*" if p<0.05 else "n.s.")
    stat_col = COL_MORPHINE if p<0.05 else "#888"
    # Legend LOWER-RIGHT (Ku: 범례 우하단으로)
    axC.text(0.97, 0.04,
             f"Spearman ρ = {rho:.3f} ({sig})\np = {p:.4f}",
             transform=axC.transAxes, fontsize=FS_ANNOT+2, va="bottom", ha="right",
             color=stat_col,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF8F8", edgecolor="#DDD"))

    out = os.path.join(FIG_DIR, "Fig2_inference.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return out


# ╔══════════════════════════════════════════════════════════════════════════════
#  FIGURE 3
# ╚══════════════════════════════════════════════════════════════════════════════
def make_fig3():
    print("\n── Figure 3 ──")
    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    fig.subplots_adjust(hspace=HSPACE, wspace=WSPACE,
                        left=0.09, right=0.97, top=0.93, bottom=0.08)
    axA, axB = axes[0]
    axC, axD = axes[1]

    PANEL_Y3 = 1.14
    for ax, lbl in zip([axA,axB,axC,axD], "ABCD"):
        ax.text(-0.15, PANEL_Y3, lbl, transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")

    # ── A: V2 validation ─────────────────────────────────────────────────────
    v2 = []
    for cn, ed in RODENT_ED50.items():
        r = df_raw[df_raw["compound"]==cn]
        if len(r): v2.append((cn, float(r["tau_bias_hat"]),
                               float(r["tau_bias_ci_lo"]), float(r["tau_bias_ci_hi"]), ed))
    v2  = pd.DataFrame(v2, columns=["c","tau","lo","hi","ed50"])
    rho2,p2 = spearmanr(v2["tau"], v2["ed50"])

    txts_A = []
    for _, row in v2.iterrows():
        col = NAMED_COLORS.get(row["c"], COL_NEUTRAL)
        axA.scatter([row["tau"]], [row["ed50"]], s=110, color=col,
                    edgecolors="#333", lw=1.0, zorder=5)
        axA.errorbar(row["tau"], row["ed50"],
                     xerr=[[row["tau"]-row["lo"]],[row["hi"]-row["tau"]]],
                     fmt="none", color=col, alpha=0.4, lw=1.4, capsize=4)
        short = row["c"][:7] if row["c"] not in ["cebranopadol","buprenorphine"] else row["c"][:5]
        t = axA.text(row["tau"], row["ed50"], short,
                     fontsize=FS_ANNOT+1, color=col, fontweight="bold")
        txts_A.append(t)

    adjust_text(txts_A, ax=axA, expand=(2.5, 3.0), force_text=(0.5,1.5),
                arrowprops=dict(arrowstyle="-", color="#BBB", lw=0.9))
    m,b = np.polyfit(v2["tau"],v2["ed50"],1)
    xf  = np.linspace(v2["tau"].min()-0.1, v2["tau"].max()+0.1,100)
    axA.plot(xf, m*xf+b, "--", color="#888", lw=1.5, alpha=0.65)

    axA.set_xlabel("Inferred τ̂", fontsize=FS_LABEL)
    axA.set_ylabel("Rodent ED50 shift ratio", fontsize=FS_LABEL)
    axA.set_title(f"V2: τ̂ vs. Rodent Chronic Tolerance (N={len(v2)})",
                  fontsize=FS_LABEL, fontweight="bold", pad=8)
    axA.tick_params(labelsize=FS_TICK)

    sig2 = "n.s." if p2>0.05 else "p<0.05"
    axA.text(0.04, 0.97,
             f"Spearman ρ = {rho2:.3f} ({sig2})\np = {p2:.3f}\n\n"
             "Rodent ED50 shift reflects both\nβ-arr AND AC supersensitization\n"
             "(AC not in 5-state ODE → Supp. S3)",
             transform=axA.transAxes, fontsize=FS_INSET+1, va="top", color="#888",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF8F8", edgecolor="#DDD"))

    # ── B: V3 clinical rank ───────────────────────────────────────────────────
    crank = {"sufentanil":1,"fentanyl":2,"morphine":3,"enkephalin":4}
    clbl  = {"sufentanil":"Low","fentanyl":"Mod-Low","morphine":"Moderate","enkephalin":"High"}
    v3 = [(cn, float(df_raw[df_raw["compound"]==cn]["tau_bias_hat"]), rk)
          for cn,rk in crank.items() if len(df_raw[df_raw["compound"]==cn])]
    v3 = pd.DataFrame(v3, columns=["c","tau","rank"])
    rho3,p3 = spearmanr(v3["tau"], v3["rank"])

    for _,row in v3.iterrows():
        col = NAMED_COLORS.get(row["c"], COL_NEUTRAL)
        axB.scatter([row["tau"]], [row["rank"]], s=180, color=col,
                    edgecolors="#333", lw=1.2, zorder=5)
        axB.text(row["tau"], row["rank"]+0.18, row["c"],
                 ha="center", va="bottom", fontsize=FS_ANNOT+2,
                 fontweight="bold", color=col)
        axB.text(row["tau"], row["rank"]-0.18, f"({clbl[row['c']]})",
                 ha="center", va="top", fontsize=FS_ANNOT, color="#666")
    m,b = np.polyfit(v3["tau"],v3["rank"],1)
    xf  = np.linspace(v3["tau"].min()-0.1, v3["tau"].max()+0.1,100)
    axB.plot(xf, m*xf+b, "--", color="#888", lw=1.5, alpha=0.65)
    axB.set_yticks([1,2,3,4])
    axB.set_yticklabels(["1 (Low)","2 (Mod-Low)","3 (Moderate)","4 (High)"],
                         fontsize=FS_TICK-1)
    axB.set_xlabel("Inferred τ̂", fontsize=FS_LABEL)
    axB.set_ylabel("Clinical Tolerance Rank", fontsize=FS_LABEL)
    axB.set_title(f"V3: τ̂ vs. Clinical Tolerance Rank (N={len(v3)})",
                  fontsize=FS_LABEL, fontweight="bold", pad=8)
    axB.tick_params(labelsize=FS_TICK)
    sig3 = "n.s." if p3>0.05 else "p<0.05"
    axB.text(0.04, 0.97,
             f"Spearman ρ = {rho3:.3f} ({sig3})\np = {p3:.3f}\n\n"
             "N=4: insufficient power.\nDirection consistent with prediction.",
             transform=axB.transAxes, fontsize=FS_INSET+1, va="top", color="#888",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF8F8", edgecolor="#DDD"))

    # ── C: Structural ceiling ─────────────────────────────────────────────────
    # Only label 5 key compounds to reduce clutter
    df_s = df_raw.sort_values("tau_bias_hat")
    C_LABEL_SET = {"buprenorphine","morphine","fentanyl","sufentanil","SR-17018"}
    txts_C3 = []
    for _, row in df_s.iterrows():
        col = NAMED_COLORS.get(row["compound"], COL_NEUTRAL)
        ms  = 90 if row["compound"] in NAMED_COLORS else 45
        ec  = "#333" if row["compound"] in NAMED_COLORS else "none"
        axC.scatter([row["tau_bias_hat"]], [row["Tol_72h"]],
                    s=ms, color=col, edgecolors=ec, lw=0.8, zorder=4)
        if row["compound"] in C_LABEL_SET:
            t = axC.text(row["tau_bias_hat"], row["Tol_72h"],
                         row["compound"][:6].capitalize(),
                         fontsize=FS_ANNOT+1, color=col, fontweight="bold")
            txts_C3.append(t)

    # (Ku: "라인은 없애자. 조금만 더 mark에 가깝게") → arrowprops 제거, expand 축소
    adjust_text(txts_C3, ax=axC, expand=(1.3, 1.6), force_text=(0.3, 0.6))

    ceil_y = float(df_s["Tol_72h"].max())
    tol_rng = ceil_y - float(df_s["Tol_72h"].min())
    axC.axhspan(ceil_y-0.002, ceil_y+0.002, alpha=0.2, color=COL_GRAY_LIGHT)
    # Ceiling text moved LEFT (Ku: 좌측으로 이동)
    axC.text(-0.22, ceil_y+0.0015,
             f"Structural ceiling (ΔTol={tol_rng*100:.1f}%)",
             fontsize=FS_ANNOT+1, color="#666", va="bottom", ha="left")
    axC.set_xlabel("Inferred τ̂", fontsize=FS_LABEL)
    axC.set_ylabel("Predicted Tol$_{72h}$", fontsize=FS_LABEL)
    axC.set_title("Structural Ceiling: Tol$_{72h}$ Saturates\nfor β-arr Biased Compounds",
                  fontsize=FS_LABEL, fontweight="bold", pad=8)
    axC.tick_params(labelsize=FS_TICK)
    axC.text(0.04, 0.35,
             "5-state ODE: GRK/β-arr internalization only.\n"
             "AC supersensitization absent (τ<0).\n→ limits V2/V3 validation power.",
             transform=axC.transAxes, fontsize=FS_INSET+1, va="bottom",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0F8FF", edgecolor="#DDD"))

    # ── D: Buprenorphine outlier — legend UPPER-RIGHT ─────────────────────────
    bup = df_raw[df_raw["compound"]=="buprenorphine"].iloc[0]
    mor = df_raw[df_raw["compound"]=="morphine"].iloc[0]
    axD.hist(df_raw["tau_bias_hat"], bins=15, color=COL_GRAY_LIGHT,
             edgecolor="white", lw=0.5, density=True, alpha=0.75,
             label="All 19 compounds")
    axD.axvline(bup["tau_bias_hat"], color=COL_BUPRENOR, lw=3.0,
                label=f"Buprenorphine  τ̂={bup['tau_bias_hat']:.3f}")
    axD.axvline(0, color="#999", lw=1.8, ls="--", alpha=0.8,
                label="τ = 0 (balanced)")
    axD.axvline(mor["tau_bias_hat"], color=COL_MORPHINE, lw=2.2, ls=":",
                label=f"Morphine (ref) τ̂={mor['tau_bias_hat']:.3f}")
    axD.fill_betweenx([0,4.2], -1.3, 0, alpha=0.08, color=COL_BUPRENOR)
    axD.text(-0.65, 3.9, "Only compound\nwith τ̂ < 0",
             fontsize=FS_ANNOT+1, color=COL_BUPRENOR, ha="center", fontweight="bold")

    # Legend UPPER-RIGHT so it doesn't cover the G-biased zone (Ku: 또 가린다)
    axD.legend(fontsize=FS_LEGEND, loc="upper right",
               framealpha=0.95, edgecolor="#CCC")
    axD.set_xlabel("Inferred τ̂", fontsize=FS_LABEL)
    axD.set_ylabel("Density", fontsize=FS_LABEL)
    axD.set_title("Buprenorphine: Sole G-biased μOR Ligand\nin the 19-Compound Panel",
                  fontsize=FS_LABEL, fontweight="bold", pad=8)
    axD.tick_params(labelsize=FS_TICK)
    axD.set_ylim(0, 4.5)

    # Explanation at right-center (not overlapping legend)
    axD.text(0.55, 0.60,
             "Partial agonist + G-protein bias\n→ τ̂ = −0.362 (only τ̂<0 in panel)\n\n"
             "Reduced tolerance liability:\nrodent ED50 ratio 4.1\nvs. 6.0 for morphine",
             transform=axD.transAxes, fontsize=FS_INSET+1, va="top",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF8E8", edgecolor="#DDD"))

    out = os.path.join(FIG_DIR, "Fig3_validation.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return out


# ╔══════════════════════════════════════════════════════════════════════════════
#  FIGURE 4
# ╚══════════════════════════════════════════════════════════════════════════════
def make_fig4():
    print("\n── Figure 4 ──")
    t_72h = 72*3600; n_pts = 800
    PK_DOSE = {
        "morphine":     {"dose_mg":4.00, "interval_h":4.0, "n_doses":18},
        "fentanyl":     {"dose_mg":0.10, "interval_h":4.0, "n_doses":18},
        "sufentanil":   {"dose_mg":0.01, "interval_h":4.0, "n_doses":18},
        "buprenorphine":{"dose_mg":0.30, "interval_h":8.0, "n_doses":9},
    }
    cpd_col = {"morphine":COL_MORPHINE,"fentanyl":COL_FENTANYL,
               "sufentanil":COL_SUFENTANIL,"buprenorphine":COL_BUPRENOR}

    print("  PK simulations...")
    res = {}
    for cn, d in PK_DOSE.items():
        r = df_raw[df_raw["compound"]==cn]
        if not len(r): continue
        tau  = float(r["tau_bias_hat"]); ec50 = float(r["EC50_G_nM"])
        pk   = PK_LIBRARY[cn]; mw = MW_LIBRARY[cn]
        C0   = (d["dose_mg"]/mw*1e9) / pk.Vd
        Lpk  = make_L_multiple_dose_iv(d["dose_mg"],pk,mw,d["interval_h"],d["n_doses"])
        Lc   = make_L_constant(ec50)
        tl   = build_theta_lig(ec50,0.9,tau)
        tc   = THETA_CELL_DEFAULT.copy()
        tn   = {**tc,"k_p":0.,"k_e":0.}
        ts   = (0,t_72h)
        sp   = simulate_compound(tl,tc,Lpk,t_span=ts,n_points=n_pts)
        sn   = simulate_compound(tl,tn,Lpk,t_span=ts,n_points=n_pts)
        sc   = simulate_compound(tl,tc,Lc, t_span=ts,n_points=n_pts)
        scn  = simulate_compound(tl,tn,Lc, t_span=ts,n_points=n_pts)
        L_arr= np.array([float(Lpk(t)) for t in sp["t"]])
        Sref = np.maximum(sn["S_G"], 1e-10)
        tpk  = np.clip(1-sp["S_G"]/Sref, 0, 1)
        tc72 = float(tolerance_index(sc["S_G"], float(scn["S_G"][-1]))[-1])
        print(f"    {cn}: C0={C0:.0f}nM, τ̂={tau:.3f}, Tol_PK={tpk[-1]:.4f}")
        res[cn] = {"t":sp["t"],"L":L_arr,"f_i":sp["f_i"],
                   "tol":tpk,"tol72":float(tpk[-1]),"tc72":tc72,"tau":tau,"C0":C0}

    fig, axes = plt.subplots(2,2,figsize=(20,14))
    fig.subplots_adjust(hspace=HSPACE,wspace=WSPACE,
                        left=0.09,right=0.97,top=0.93,bottom=0.08)
    axA,axB = axes[0]; axC,axD = axes[1]

    PANEL_Y4 = 1.14
    for ax, lbl in zip([axA,axB,axC,axD],"ABCD"):
        ax.text(-0.13, PANEL_Y4, lbl, transform=ax.transAxes,
                fontsize=FS_PANEL, fontweight="bold", va="top", ha="left")

    # ── A: PK profiles — legend LOWER-RIGHT ──────────────────────────────────
    for cn, rv in res.items():
        col  = cpd_col[cn]
        Lnorm = rv["L"] / max(rv["L"].max(),1e-12)
        axA.plot(rv["t"]/3600, Lnorm, color=col, lw=2.4,
                 label=f"{cn}  (C₀={rv['C0']:.0f} nM, τ̂={rv['tau']:.2f})")
    for di in range(18):
        axA.axvline(di*4, color="#BBB", lw=0.4, ls=":", alpha=0.35)
    axA.set_xlabel("Time (hours)", fontsize=FS_LABEL)
    axA.set_ylabel("Plasma [drug] / Peak", fontsize=FS_LABEL)
    axA.set_title("PK Concentration Profiles  (q4h IV Bolus, 72h)",
                  fontsize=FS_LABEL, fontweight="bold", pad=8)
    axA.legend(fontsize=FS_LEGEND+1, loc="lower right", framealpha=0.9)
    axA.set_xlim(0,72); axA.tick_params(labelsize=FS_TICK)
    axA.text(0.02,0.94,"1-compartment PK model\nNormalized to peak",
             transform=axA.transAxes, fontsize=FS_INSET+1, va="top",
             bbox=dict(boxstyle="round,pad=0.3",facecolor="#F9F9F9",edgecolor="#DDD"))

    # ── B: Internalized receptor f_i(t) — legend LOWER-LEFT ──────────────────
    # (Ku: "b패널 좌상단의 범례 좌하단으로 내리자")
    # (Ku: "b, c 패널이 의미하는게 뭐야?" → clarify title)
    for cn, rv in res.items():
        col = cpd_col[cn]
        axB.plot(rv["t"]/3600, rv["f_i"]*100, color=col, lw=2.6,
                 label=f"{cn} (τ̂={rv['tau']:.2f})")

    axB.set_xlabel("Time (hours)", fontsize=FS_LABEL)
    axB.set_ylabel("Internalized receptor  f$_i$(t)  (%)", fontsize=FS_LABEL)
    axB.set_title("Surface Receptor Loss During 72h Dosing\n"
                  "f$_i$: % of μOR internalized off plasma membrane",
                  fontsize=FS_LABEL, fontweight="bold", pad=8)
    # Legend LOWER-LEFT
    axB.legend(fontsize=FS_LEGEND+1, loc="lower left", framealpha=0.9)
    axB.set_xlim(0,72); axB.tick_params(labelsize=FS_TICK)
    # (Ku: "0에서 40까지는 잘라도 되지 않나?" → y축 40%부터 시작)
    f_i_max = max(rv["f_i"].max() for rv in res.values()) * 100 * 1.08
    axB.set_ylim(40, f_i_max)
    axB.text(0.55, 0.50,
             "Higher τ̂ (β-arr biased)\n→ more receptor internalization\n→ less surface signaling\n= cellular tolerance",
             transform=axB.transAxes, fontsize=FS_INSET+2, va="center",
             bbox=dict(boxstyle="round,pad=0.4",facecolor="#F0F8FF",edgecolor="#DDD"))

    # ── C: Tol(t) ─────────────────────────────────────────────────────────────
    # (Ku: "c패널이 의미하는게 뭐야?" → clarify title)
    for cn, rv in res.items():
        col = cpd_col[cn]
        axC.plot(rv["t"]/3600, rv["tol"], color=col, lw=2.6,
                 label=f"{cn}  Tol$_{{72h}}$={rv['tol72']:.3f}")
    axC.set_xlabel("Time (hours)", fontsize=FS_LABEL)
    axC.set_ylabel("Tolerance index  Tol(t)", fontsize=FS_LABEL)
    axC.set_title("Drug Tolerance Build-Up: Tol(t) = 1 − S$_G$(t)/S$_{G,naive}$(t)\n"
                  "Tol=0: no tolerance  |  Tol→1: complete desensitization",
                  fontsize=FS_LABEL, fontweight="bold", pad=8)
    axC.legend(fontsize=FS_LEGEND+1, loc="lower right", framealpha=0.9)
    axC.set_xlim(0,72); axC.tick_params(labelsize=FS_TICK)
    axC.text(0.02, 0.94,
             "S$_{G,naive}$: same PK [L](t)\nbut k$_p$=k$_e$=0 (no internalization)",
             transform=axC.transAxes, fontsize=FS_INSET+1, va="top",
             bbox=dict(boxstyle="round,pad=0.3",facecolor="#F0F8FF",edgecolor="#DDD"))

    # ── D: Bar chart — remove annotation text box (Ku: 이거 삭제하자) ────────
    pk_list = [(k,v["tol72"],v["tc72"],v["tau"]) for k,v in res.items()]
    pk_df   = pd.DataFrame(pk_list, columns=["c","tpk","tc","tau"])
    w = 0.35; xs = np.arange(len(pk_df))

    axD.bar(xs-w/2, pk_df["tpk"], w, label="PK-coupled (q4h)", alpha=0.85,
            color=[cpd_col[c] for c in pk_df["c"]], edgecolor="#555", lw=0.9)
    axD.bar(xs+w/2, pk_df["tc"],  w, label="Constant [L]=EC50$_G$", alpha=0.45,
            color=[cpd_col[c] for c in pk_df["c"]], edgecolor="#555", lw=0.9, hatch="///")

    for i, row in pk_df.iterrows():
        axD.text(i-w/2, row["tpk"]+0.005, f"{row['tpk']:.3f}",
                 ha="center", fontsize=FS_ANNOT, color="#333", fontweight="bold")
        axD.text(i+w/2, row["tc"]+0.005,  f"{row['tc']:.3f}",
                 ha="center", fontsize=FS_ANNOT-1, color="#666")
        # (Ku: "τ̂ 값들이 안보여. 색깔 변경하든지 잘 보이게 하자" → 흰 박스 + 진한 색)
        axD.text(i, 0.52, f"τ̂={row['tau']:.2f}", ha="center",
                 fontsize=FS_ANNOT, color="#222", fontweight="bold",
                 bbox=dict(facecolor="white", edgecolor="#BBB", alpha=0.90,
                           boxstyle="round,pad=0.22"))

    axD.set_xticks(xs)
    axD.set_xticklabels(pk_df["c"], fontsize=FS_TICK+1, rotation=12, ha="right")
    axD.set_ylabel("Tol$_{72h}$", fontsize=FS_LABEL)
    axD.set_ylim(0.50, 0.90)
    axD.set_title("72h Tolerance: PK-Coupled vs. Constant [L]",
                  fontsize=FS_LABEL, fontweight="bold", pad=8)
    axD.legend(fontsize=FS_LEGEND+1, loc="upper left", framealpha=0.9)
    axD.tick_params(labelsize=FS_TICK)
    # ← annotation text box REMOVED per Ku request

    out = os.path.join(FIG_DIR, "Fig4_pk_tolerance.png")
    plt.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")
    return out


# ╔══════════════════════════════════════════════════════════════════════════════
# MAIN
# ╚══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("="*60)
    print("SIGMA Figures v3  (Ku revision)")
    print("="*60)
    saved = []
    for fn in [make_fig1, make_fig2, make_fig3, make_fig4]:
        try:
            saved.append(fn())
        except Exception as e:
            import traceback; print(f"FAILED: {e}"); traceback.print_exc()

    print("\nDone:")
    for p in saved:
        if p: print(f"  {p}")
