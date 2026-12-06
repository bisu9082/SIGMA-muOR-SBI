# SIGMA-muOR-SBI — audit of a paired-pathway → kinetic-model inference pipeline

Code and data for:

> **Standard assay conditions erase the information needed to infer ligand-specific
> μ-opioid receptor desensitisation**
> Yoo J, Shin M, Kim S, Kim J, Kang K — *manuscript under consideration*

> ⚠️ **This repository previously hosted a different analysis, which the authors have
> withdrawn.** It is preserved under [`withdrawn/`](withdrawn/); the reasons are set out in
> **[RETRACTION.md](RETRACTION.md)**. Two of its eight compound identifiers were wrong —
> one pointed at an anticoagulant with no μOR activity. Do not reuse those datasets or estimates.

---

## What this work asks

Bias factors computed from paired G protein / β-arrestin EC₅₀ data are increasingly used to set a
ligand-specific phosphorylation rate inside mechanistic ODE models of μOR desensitisation, which are
then read out as compound-specific tolerance rankings. We built such a pipeline ourselves. This is
an audit of whether the public data and the assay conditions in routine use can support that step.

They cannot, and the reason is not statistical.

## Principal findings

| | |
|---|---|
| **Paired-pathway data** | 137 μOR ligands have EC₅₀ in both pathways; only **9** have replicates in both. The equal-E<sub>max</sub> approximation holds for 19 of 124 and **reverses the assigned direction of bias for 26**. Of 1,344 ligands with any G protein record, only 29 have both cAMP and GTPγS; among those, 52% differ more than twofold. |
| **Affinity confound** | Ten synthetic ligands with an **identical** true τ_bias = 0, differing only in K<sub>D</sub>, return apparent estimates spanning **2.92 units** at a fixed 100 nM. Projected onto the affinity distribution of the 137 real ligands: **1.98 units** (5th–95th percentile). |
| **Rank-one observable** | The Jacobian of log Tol(*t*) with respect to (log k<sub>on</sub>, log k<sub>off</sub>, τ_bias) over 72 h has singular values **(0.236, 4×10⁻¹³, 3×10⁻¹⁸)**. ∂log Tol/∂τ is 0.0214 at *every* time point. The curve's **shape carries no information** about the ligand parameters — only its amplitude does. |
| **Generality** | Same collapse in a two-step phosphorylation cascade and an arrestin-independent branch. It disappears when recycling is removed (k<sub>r</sub> = 0), because the readout then never equilibrates. **The condition is equilibration within the window, not the topology.** |
| **Estimator-independent bound** | With binding rates *known* and 10% assay error, the Cramér–Rao bound at 100 nM / 72 h gives SE(τ) = 1.47, so **no** estimator can order two ligands at *P* = 0.90 unless they differ by **2.66 units** — more than the whole range the method reports. |
| **A design that works** | 6 h window + K<sub>D</sub>-scaled concentration ladder: bound falls to 0.49, spurious span 3.07 → **0.92** (70% reduction). The two defects are separate: the window fixes information loss, the ladder fixes affinity confounding. |

The posterior is correctly calibrated (SBC, *L* = 200, KS *p* = 0.36) and the model is globally
structurally identifiable. Neither helps: **the failure is in the observable, not the algorithm.**

## Layout

```
audit/
  core/sigma_core.py      five-state model; closed-form y(t)=A⁻¹(e^{At}−I)b (276× faster than Radau,
                          max rel. diff 8.6e-8), summary statistics, priors, ABC-rejection
  chembl/                 ChEMBL REST retrieval, pathway assignment, Emax audit, bias-factor shift,
                          cAMP/GTPγS split, identifier checks
  analysis/
    r1*, r2_pairwise      recovery, resolution limit Δ*, information collapse, q/k decoupling
    r3*                   affinity confound across assay designs
    si_sia.py             formal structural identifiability (sympy transfer function)
    si_profile.py         practical identifiability by bounded profiling
    si_sobol.py           Saltelli global sensitivity (4,608 evaluations)
    si_three.py           simulation-based calibration + bootstrap CIs
    r7a2_crb.py           Fisher information and the Cramér–Rao bound
    r7b_noisemodel.py     multiplicative vs additive error, information-optimal occupancy
    r7c/r7d               chain-rule decomposition; rate-limitation test
    r7e/r8c               observation window as a design variable; signal magnitude
    r7h_fix.py            factorial audit: concentration design × window
    r8b_rank.py           singular spectrum of the trajectory Jacobian
    r8d_noisyabc.py       empirical check of the bound inside the pipeline
    r9_topology.py        the same rank analysis across four desensitisation topologies
  figures/                fig1–fig7 exactly as published
  si/                     Supporting-Information table generators
data/
  chembl/                 retrieved records (gzipped snapshot), 137 paired ligands, audit summaries
  results/                every derived .json/.npz the figures and tables are built from
figures/                  Fig1–Fig7 as PDF
withdrawn/                the previous, retracted analysis — see RETRACTION.md
```

## Reproducing

```bash
pip install -r requirements.txt
python audit/analysis/r8b_rank.py        # rank-one result (seconds)
python audit/analysis/r7a2_crb.py        # Cramér–Rao bound  (seconds)
python audit/analysis/r9_topology.py     # topology generality (seconds)
python audit/analysis/r3_confound.py     # affinity confound (hours; 2 processes)
python audit/analysis/r7h_fix.py         # factorial design audit (hours)
python audit/figures/fig7_bound.py       # regenerates Figure 7 from data/results/
```

Scripts resolve paths relative to the repository root, so they can be run from anywhere.
All random seeds are fixed in the scripts. The ChEMBL snapshot in `data/chembl/` is dated;
re-running `audit/chembl/fetch.py` will query the live database and may return more records.

A convenience note for the slow scripts: `r3_confound.py`, `r3b_multiconc.py`, `r7f_alloc.py`,
`r7h_fix.py` and `r8d_noisyabc.py` each run 10³–10⁶ forward solves. Their outputs are already in
`data/results/`, so the figures can be regenerated without re-running them.

## Data provenance

All activity records come from the ChEMBL REST API for target **CHEMBL233** (human μOR). Compound
identities were verified individually against `/chembl/api/data/molecule/{id}` — this check is what
uncovered the errors described in RETRACTION.md, and we recommend it as routine practice.

No experimental data were generated. Every inference experiment uses observations simulated from the
model itself; no inference was run on real data at any point, and the ChEMBL analysis is an audit of
the inputs rather than a fit to them.

## Licence

Code: MIT. Derived data: CC BY 4.0. ChEMBL data are redistributed under CC BY-SA 3.0 (EMBL-EBI).

## Contact

Ku Kang — bisu9082@gmail.com — ORCID [0000-0001-8739-218X](https://orcid.org/0000-0001-8739-218X)
CBRN Defense Research Institute, Seoul 06796, Republic of Korea
