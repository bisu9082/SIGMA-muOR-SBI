# Retraction notice — the τ_bias ranking analysis in this repository is withdrawn

**Date:** 2026-12-06
**Applies to:** everything under `withdrawn/`, and to commit `54a7660` and earlier.
**Status:** withdrawn by the authors, before publication. The analysis was submitted to
*ACS Pharmacology & Translational Science*, was rejected, and is **not published anywhere**.

The files are kept rather than deleted so that the record of what was claimed, and why it
fails, stays available. **Do not reuse the datasets or the reported estimates.**

---

## What was claimed

`withdrawn/README_original.md` reported, for a set of eight μOR compounds:

| Claim | Status |
|---|---|
| τ_bias vs Black–Leff bias factor, *r* = 0.812 | **not reliable** — two of the eight compounds are misidentified |
| 72-h desensitisation prediction *R²* = 0.944 | **not reliable** — same dataset |
| ΔAIC = 27.96 vs bias-agnostic baseline | **not reliable** — same dataset |
| V2 rodent ED₅₀ rank validation, Spearman ρ = 0.982 | **withdrawn** — source untraceable (below) |
| τ_bias span of 1.85 units across eight compounds | retained only as a numerical scale, not as a result |

The README also stated the manuscript was "under review at *Biochemical Pharmacology*".
That was never the case; it was submitted to *ACS Pharmacology & Translational Science*.

---

## Defect 1 — two compound identifiers are wrong

`withdrawn/data/raw/chembl_muOR_N8.csv` assigns ChEMBL identifiers that do not correspond to
the named compounds. Verified against the ChEMBL REST API on 2026-12-06:

| Row label in the file | ChEMBL ID used | What that ID actually is |
|---|---|---|
| `sufentanil` | `CHEMBL596` | **FENTANYL** (sufentanil is `CHEMBL658`) |
| `fentanyl` | `CHEMBL231779` | **APIXABAN** — a Factor Xa inhibitor anticoagulant, with **no μOR EC₅₀ records at all** |

Reproduce:

```bash
curl -s https://www.ebi.ac.uk/chembl/api/data/molecule/CHEMBL596.json    | python3 -c "import json,sys;print(json.load(sys.stdin)['pref_name'])"
curl -s https://www.ebi.ac.uk/chembl/api/data/molecule/CHEMBL231779.json | python3 -c "import json,sys;print(json.load(sys.stdin)['pref_name'])"
```

Two of eight rows are therefore invalid, one of them for a compound that does not act at the
receptor. Because every bias factor in the table is computed relative to morphine across the
same set, the table cannot be repaired by deleting two rows; it is withdrawn whole.

The remaining six identifiers (`CHEMBL38874` DAMGO, `CHEMBL2443262` oliceridine,
`CHEMBL363324` herkinorin, `CHEMBL2364605` cebranopadol, `CHEMBL70` morphine,
`CHEMBL8234` enkephalin) are correct.

## Defect 2 — the rodent ED₅₀ validation has no traceable source

The "V2" validation reported a Spearman ρ of 0.982 between predicted τ_bias rank and published
rodent ED₅₀ shifts for all eight compounds, citing a single 1996 paper. That paper cannot contain
values for oliceridine (first described 2013) or cebranopadol (~2014). The authors were unable to
reconstruct which source each ED₅₀ shift came from. The validation is withdrawn in full.

## Defect 3 — the EC₅₀ → summary-statistic mapping was never recorded

The inference pipeline consumed five summary statistics of a simulated tolerance trajectory, but
the mapping from the ChEMBL EC₅₀ records to those statistics was not written down and could not be
reconstructed. This alone makes the reported inference irreproducible, and is why the analysis is
withdrawn rather than corrected.

---

## What replaced it

An audit of the method itself, which does not depend on the eight-compound table and is the
subject of the current manuscript. See [`README.md`](README.md). Its principal findings — that
affinity differences alone manufacture more apparent ligand-specific desensitisation than the
method reports, and that a 72-h tolerance curve is a rank-one observable in the ligand
parameters — would hold even if the identifiers had been correct.
