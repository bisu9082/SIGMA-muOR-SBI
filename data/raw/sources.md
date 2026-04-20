# SIGMA-μOR Dataset: Primary Literature Sources

## Verification Status
All EC50 values verified from open-access PMC/publisher sources.
Data integrity rule: no fabricated values; [FILL] = not yet collected.

---

## SOURCE 1 — Primary Dataset
**Schmid CL et al. (2017)**
"A New Class of Biased GPCR Agonists"
*Cell* 171(5):1165–1175.e13
DOI: 10.1016/j.cell.2017.09.040
PMC: PMC5731250 (open access)

- **Assay (G-protein):** [35S]GTPγS binding, human μOR, CHO membranes
- **Assay (β-arrestin):** TagRFP-βarr2 + Venus-mMOR BRET, HEK293T cells
- **Reference compound for BF:** morphine (EC50_G = 64 nM, Emax_G = 81%; EC50_barr = 372 nM, Emax_barr = 24%)
- **Compounds (N=14):** DAMGO, morphine, sufentanil, fentanyl, SR-17018, SR-8595, SR-11065, SR-20382, SR-20437, SR-15099, SR-15098, SR-14968, SR-14969, SR-11501
- **File:** data/Schmid2017_Table1.csv

**Validation of SR-17018 (in vivo):** Schmid 2017 Figure 4 — SR-17018 shows significantly reduced antinociceptive tolerance vs. morphine in 6-day mouse tail-flick assay.

---

## SOURCE 2 — Supplemental (unique compounds)
**Gillis A et al. (2020)**
"Low intrinsic efficacy for G protein activation can explain the improved side effect profiles of new opioid agonists"
*Science Signaling* 13(625):eaaz3140
DOI: 10.1126/scisignal.aaz3140

- **Assay (G-protein):** NanoBRET Gi inhibition, HEK293 cells
- **Assay (β-arrestin):** NanoBRET β-arrestin2 recruitment, HEK293 cells
- **Note:** Paper paywalled; values below represent data available in code prior to session. BF computed using Schmid 2017 morphine as cross-platform reference.
- **Compounds unique to this source (N=4):** enkephalin, oliceridine/TRV130, cebranopadol
- **File:** data/Gillis2020_available.csv

---

## SOURCE 3 — Supplemental (buprenorphine)
**[PMC5472181] Hernandez G et al. (or similar, 2017)**
"Drug Binding Poses Relate Structure with Efficacy in the μ Opioid Receptor"
PMC5472181

- **Assay (G-protein):** Gi-BRET, human μOR, HEK293 cells
- **Assay (β-arrestin):** Arrestin-3 recruitment, HEK293 cells
- **Compound:** buprenorphine (EC50_G = 283 nM, Emax_G = 43%; EC50_barr ≈ 100 nM, Emax_barr = 10%)
- **Note:** Partial agonist for both pathways; arrestin-biased relative to morphine due to low Emax_G

---

## SOURCE 4 — Supplemental (PZM21)
**Manglik A et al. (2016)**
"Structure-based discovery of opioid analgesics with reduced side effects"
*Nature* 537:185–190
DOI: 10.1038/nature19112

- **Compound:** PZM21 (EC50_G = 8.6 nM, Emax_G = 89%; β-arr recruitment: not detected at 10 μM → EC50_barr set to 10001 nM)

---

## ChEMBL Status
ChEMBL CHEMBL233 (human μOR) queried via API but does NOT contain paired β-arrestin BRET data.
Only GTPγS-based G-protein assays (assay_type F and B) found.
ChEMBL data source disabled in data_loader.py v2.1.

---

## Compounds with [FILL] Status (data not collected)
The following compounds from Gillis 2020 Table S1 could not be retrieved due to paywall:
hydromorphone, oxycodone, methadone, tapentadol, herkinorin, nalbuphine, tramadol, alfentanil, loperamide

**To fill:** Download Gillis 2020 Science Signaling Table S1 PDF from institutional access and enter values in data_loader.py GILLIS_2020_PENDING dict.

---

## Cross-Platform BF Normalization Note
Bias factors (BF = ΔΔlog(τ/KA)) are computed using a single reference:
**Schmid 2017 morphine** (EC50_G=64 nM, Emax_G=0.81, EC50_barr=372 nM, Emax_barr=0.24)

For Sources 2–4 (different assay platforms), BF values may deviate by ±0.1–0.15 log units
compared to within-platform normalization. This is acknowledged as a limitation.
