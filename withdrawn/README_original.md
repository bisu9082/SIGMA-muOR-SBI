# SIGMA-muOR-SBI

**Simulation-Based Inference of μ-Opioid Receptor Desensitization Kinetics Enables Quantitative Prediction of Drug-Specific Opioid Tolerance**

> Yoo J, Shin M, Kim S, Kim J, Kang K  
> *Biochemical Pharmacology* (under review)

---

## Overview

SIGMA (**S**imulation-based **I**nference of **μ**OR desensitization kinetics with a **G**lobal kin**A**gonism parameter) is a five-state ordinary differential equation (ODE) model of μ-opioid receptor (μOR) desensitization that encodes ligand-specific biased agonism through a continuous parameter **τ_bias**.

τ_bias modulates the effective GRK phosphorylation rate via a sigmoid function:

```
k_p,eff = k_p · σ(τ_bias),   σ(τ) = 1 / (1 + e^{-τ})
```

Compound-specific τ_bias values are inferred from paired G protein / β-arrestin EC₅₀ data using **simulation-based inference (SBI)** — either approximate Bayesian computation (ABC; MODE A, primary) or sequential neural posterior estimation (SNPE-C; MODE B, GPU cross-validation).

### Key Results (N = 8 ChEMBL μOR compounds)

| Metric | Value |
|--------|-------|
| τ_bias vs. Black–Leff bias factor correlation | *r* = 0.812, *p* = 0.014 |
| 72-h desensitization prediction R² (full model) | 0.944 |
| 72-h desensitization R² (bias-agnostic baseline) | −0.502 |
| ΔAIC (full vs. baseline) | 27.96 |
| V2 rodent ED₅₀ rank validation (Spearman ρ) | 0.982, *p* < 0.001 |
| SBI vs. MCMC speed-up | 7.7× (18 min vs. 143 min/compound) |

---

## Repository Structure

```
SIGMA-muOR-SBI/
├── code/
│   ├── ode_model.py          # Five-state μOR desensitization ODE + τ_bias extension
│   ├── abc_sampler.py        # ABC-rejection sampler (MODE A) with multi-seed bootstrap
│   ├── data_loader.py        # ChEMBL API extraction + bias factor computation
│   ├── analysis_main.py      # Full pipeline: inference → validation → sensitivity analysis
│   ├── pk_model.py           # PK coupling module (1-compartment; optional)
│   ├── figures.py            # All figure generation scripts (Fig 1–5, FigS1–S5)
│   └── run_production.py     # Top-level runner script
│
├── data/
│   ├── raw/
│   │   ├── chembl_muOR_N8.csv        # Primary dataset: N=8 ChEMBL μOR compounds (paper)
│   │   ├── literature_compounds.csv  # Extended dataset: N=19 compounds (Schmid/Gillis)
│   │   ├── Schmid2017_Table1.csv     # Schmid et al. 2017 (Cell) raw EC₅₀ values
│   │   ├── Gillis2020_available.csv  # Gillis et al. 2020 (Sci Signal) available values
│   │   └── sources.md                # Full data provenance and assay details
│   └── results/
│       ├── abc_posterior_N8.csv      # ABC posterior τ_bias estimates for 8 compounds
│       └── experiment_summary_N8.json # All validation and ablation statistics
│
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/bisu9082/SIGMA-muOR-SBI.git
cd SIGMA-muOR-SBI
pip install -r requirements.txt
```

**Core dependencies** (MODE A, no GPU required):
- Python ≥ 3.10
- numpy, scipy, pandas, matplotlib, seaborn

**MODE B only** (SNPE-C, requires CUDA GPU):
```bash
pip install torch sbi
```

**Sensitivity analysis:**
```bash
pip install SALib
```

**MCMC comparison (Ablation A1):**
```bash
pip install numpyro jax properscoring
```

---

## Usage

### Quick start — MODE A (ABC, no GPU)

```bash
cd code
python run_production.py --mode A --n_prior 1500 --out ../outputs/
```

### Reproduce paper results (N=8 ChEMBL dataset)

```bash
cd code
python analysis_main.py \
    --mode A \
    --data ../data/raw/chembl_muOR_N8.csv \
    --n_prior 1500 \
    --seeds 0 1 2 3 4 \
    --out ../outputs/paper_N8/
```

### MODE B cross-validation (GPU required)

```bash
python analysis_main.py --mode B --n_sim 100000 --out ../outputs/modeB/
```

### Quick test (reduced n for verification)

```bash
python analysis_main.py --mode A --n_prior 100 --out ../outputs/test/ --quick
```

All random seeds are fixed (seeds 0–4) and documented in `data/results/experiment_summary_N8.json`.

---

## Data Description

### `data/raw/chembl_muOR_N8.csv` — Primary dataset (used in paper)

Eight μOR reference compounds retained after strict ChEMBL paired-pathway filtering (EC₅₀ < 10 μM; inter-laboratory CV ≤ 100%; both G protein and β-arrestin pathway data required).

| Column | Description |
|--------|-------------|
| `compound` | Compound name |
| `chembl_id` | ChEMBL identifier |
| `EC50_G_nM` | Geometric mean G protein EC₅₀ (nM) across independent laboratory records |
| `CV_G_pct` | Inter-laboratory CV for G protein pathway (%) |
| `EC50_barr_nM` | Geometric mean β-arrestin EC₅₀ (nM) |
| `CV_barr_pct` | Inter-laboratory CV for β-arrestin pathway (%) |
| `BF` | Black–Leff ΔΔlog(τ/K_A) bias factor relative to morphine |
| `bias_class` | Qualitative bias classification |

### `data/results/abc_posterior_N8.csv` — Inference output

ABC posterior τ_bias estimates (bootstrap median of 75 accepted samples × 5 seeds), 95% CI, and predicted 72-h tolerance for all 8 compounds.

### `data/raw/literature_compounds.csv` — Extended dataset (N=19)

Broader compound set including Schmid et al. (2017) and Gillis et al. (2020) data. Used for exploratory analyses. **Note:** validation statistics in the paper (ρ = 0.982) are based on the N=8 ChEMBL dataset.

---

## Model Description

### Five-state μOR desensitization ODE

The receptor population is partitioned into five states with conservation constraint:

```
f_free = 1 − f_L − f_LP − f_LPβ − f_i
```

Governing ODEs (see `code/ode_model.py` and Supplementary Section S1):

```
df_L/dt     = k_on[L]f_free − k_off·f_L − k_p,eff·f_L + k_dp·f_LP
df_LP/dt    = k_p,eff·f_L − k_dp·f_LP − k_β·c_β·f_LP + k_{-β}·f_LPβ
df_LPβ/dt   = k_β·c_β·f_LP − k_{-β}·f_LPβ − k_e·f_LPβ
df_i/dt     = k_e·f_LPβ − k_r·f_i
```

where `k_p,eff = k_p · σ(τ_bias)`. Fixed HEK293 cell-type parameters are listed in `data/results/experiment_summary_N8.json`.

### Inference (MODE A — ABC)

For each compound:
1. Draw n_prior = 1,500 parameter sets θ = {k_on, k_off, E_max, K_half, τ_bias} from priors
2. Simulate ODE and extract 5 summary statistics per trajectory
3. Accept top q = 5% (75 samples) by normalized Euclidean discrepancy
4. Repeat over 5 random seeds; report bootstrap median τ̂_bias (n_boot = 1,000)

---

## Reproducibility

All results are fully reproducible:

```bash
# Verify N=8 paper results
cd code
python analysis_main.py --mode A --data ../data/raw/chembl_muOR_N8.csv \
    --n_prior 1500 --seeds 0 1 2 3 4 --out ../outputs/verify/

# Expected output matches data/results/abc_posterior_N8.csv
python -c "
import pandas as pd
ref = pd.read_csv('../data/results/abc_posterior_N8.csv')
out = pd.read_csv('../outputs/verify/raw_results.csv')
print('τ_bias MAE:', (ref.tau_bias_hat - out.tau_bias_hat).abs().mean())
"
```

Expected τ_bias MAE < 0.05 across seeds due to bootstrap stabilization.

---

## Citation

If you use SIGMA or this dataset in your work, please cite:

```bibtex
@article{yoo2026sigma,
  title   = {Simulation-Based Inference of $\mu$-Opioid Receptor Desensitization
             Kinetics Enables Quantitative Prediction of Drug-Specific Opioid Tolerance},
  author  = {Yoo, Jin and Shin, Myeongsik and Kim, Soohwan and Kim, Jeongyun and Kang, Ku},
  journal = {Biochemical Pharmacology},
  year    = {2026},
  note    = {under review}
}
```

---

## License

This code is released for academic use. The ChEMBL data (`chembl_muOR_N8.csv`) is derived from ChEMBL (https://www.ebi.ac.uk/chembl/) and subject to the ChEMBL data license (CC BY-SA 3.0).

---

## Contact

Ku Kang, Ph.D.  
CBRN Defense Research Institute, Ministry of National Defense  
Seoul 06796, Republic of Korea  
bisu9082@gmail.com
