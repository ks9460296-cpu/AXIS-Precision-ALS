# Team AXIS — Precision ALS Transcriptomic Stratification & Drug Discovery

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25750263.svg)](https://doi.org/10.5281/zenodo.25750263) [![AXIS CI](https://github.com/ks9460296-cpu/AXIS-Precision-ALS/actions/workflows/ci.yml/badge.svg)](https://github.com/ks9460296-cpu/AXIS-Precision-ALS/actions/workflows/ci.yml)

**🌐 Landing Site:** [https://ks9460296-cpu.github.io/AXIS-Precision-ALS/](https://ks9460296-cpu.github.io/AXIS-Precision-ALS/) &nbsp;|&nbsp; **🚀 Live App:** [https://als-precision-router.streamlit.app](https://als-precision-router.streamlit.app) &nbsp;|&nbsp; **📄 Sample Report:** [AXIS_Sample_Client_Report.pdf](docs/AXIS_Sample_Client_Report.pdf)

**Research Use Only (RUO).** Team AXIS (*Adaptive eXpression & Intervention System*) is a computational research framework for whole-blood transcriptomic stratification, clinical-trial arm enrichment, confounding verification, mechanistic network bridging, and LINCS L1000 therapeutic signature-reversal discovery in sporadic Amyotrophic Lateral Sclerosis (sALS). This repository is strictly intended for preclinical research, translational target discovery, and retrospective clinical-trial design—not for clinical diagnosis, prognosis, or treatment decisions.

---

## Executive Summary

Sporadic ALS (~90% of cases) exhibits substantial molecular heterogeneity that dilutes treatment effects in unstratified clinical trials. Team AXIS implements an end-to-end, cross-platform blood-to-target research pipeline:

1. **Discovery Subtyping (`GSE234297`, N = 96 sALS + 48 Healthy Controls):** Unsupervised PCA + K-Means (`k = 2`) on the top 2,000 variable genes (`log2(CPM + 1)`, scaled) separates sporadic ALS whole-blood transcriptomes along **PC1 (64.1% variance; PC2 4.7% variance)** into **ALS-SG / Interferon-Stress** (`n = 39`) and **ALS-Ox / Vascular-Immune** (`n = 57`).
2. **Count-Based Differential Expression & L1000 Reversal:** DESeq2-style median-of-ratios normalization and per-gene Negative Binomial GLMs (`statsmodels`, top 3,500 variable genes per subtype vs. 48 controls, BH FDR < 0.05) confirm a robust interferon/stress-granule signature in **ALS-SG** (1,481 DEGs; 5 top L1000 reversal hits all Adj. *p* < 0.05) alongside a modest **ALS-Ox** signature (80 DEGs; 24 up-regulated DEGs queried; exploratory Adj. *p* = 0.0989).
3. **Cross-Platform 20-Gene Consensus Classifier:** Zero-leakage 5-fold CV Logistic Regression over genes shared between RNA-seq (`GSE234297`) and microarray (`GSE112680`, 10,296 universe genes) achieves **0.9963 ± 0.0074** CV ROC-AUC (1.000 hold-out ROC-AUC).
4. **Pooled External Clinical Anchoring (`GSE112676` + `GSE112680`, N = 397 Confirmed Dutch ALS):** Non-circular stratification validates a highly significant enrichment of **bulbar onset in ALS-Ox** (44.7% vs. 26.3%; χ² = 13.36, *p* = 2.58 × 10⁻⁴), with null differences in age at onset (*p* = 0.891), mortality (OR = 1.33, *p* = 0.379), and overall Kaplan-Meier survival (Log-Rank *p* = 0.244).
5. **Confounding Robustness & STRING-db Mechanistic Bridges:** After regressing out 4 inferred whole-blood leukocyte/erythroid lineage scores, cell-type-adjusted 20-gene residuals retain strong independent predictive signal (**5-fold CV ROC-AUC = 0.7945 ± 0.1170**). STRING-db links consensus blood panel biomarkers directly to canonical ALS and inflammatory hubs (`SOD1–RNF19A` 0.954, `TARDBP–FMR1` 0.686, `IQGAP2–RELA` 0.654).

---

## Publication Figures

### Figure 1 — Discovery Subtypes & NB-GLM LINCS L1000 Hits
![Figure 1: GSE234297 Discovery PCA and Top 5 NB-GLM LINCS L1000 Drug Hits for ALS-SG](figures/fig1_discovery_l1000.png)

### Figure 2 — Pooled External Clinical Validation (N = 397 Dutch ALS)
![Figure 2: Pooled N=397 Site of Onset and Kaplan-Meier Overall Survival](figures/fig2_pooled_n397_validation.png)

### Figure 3 — Cell-Type Confounding Check & STRING-db PPI Bridges
![Figure 3: Blood Cell-Type Confounding Decomposition and STRING-db PPI Bridges](figures/fig3_confounding_and_ppi.png)

---

## Verified Quantitative Results

### 1. Pooled External Clinical Validation (`GSE112676` N = 233 + `GSE112680` N = 164; N = 397 Confirmed ALS)

All survival and mortality tests define death as `censored == 0` (`event = 1`). All 397 unique records have complete clinical annotations and 20/20 consensus panel gene matches in both Dutch Illumina cohorts.

| Metric | ALS-Ox | ALS-SG | Test | Statistic | P-value |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Pooled Cohort Size** | 226 (56.9%) | 171 (43.1%) | Descriptive | N = 397 | — |
| `GSE112676` Split (`GPL6947`) | 126 (54.1%) | 107 (45.9%) | Descriptive | n = 233 | — |
| `GSE112680` Split (`GPL10558`) | 100 (61.0%) | 64 (39.0%) | Descriptive | n = 164 | — |
| **Site of Onset (Bulbar vs. Spinal)** | 101B / 125S (44.7% B) | 45B / 126S (26.3% B) | Chi-Square | χ² = 13.3559 | **2.58 × 10⁻⁴** |
| **Age at Onset, median [IQR] (yr)** | 63.49 [54.32–70.94] | 64.06 [56.59–70.31] | Mann-Whitney U | U = 19,478.5 | 0.8911 |
| **Mortality (`censored == 0`)** | 198 / 226 (87.6%) | 144 / 171 (84.2%) | Fisher's Exact | OR (Ox vs SG) = 1.3259 | 0.3794 |
| **Overall Survival, KM median (yr)** | 2.44 (obs med 2.45) | 2.50 (obs med 2.38) | Mantel-Haenszel Log-Rank | χ² = 1.3567 | 0.2441 (null) |

### 2. Subtype-Matched LINCS L1000 Perturbation Hits (`LINCS_L1000_Chem_Pert_down`)

#### A. NB-GLM Raw-Count Pipeline (`11_nb_glm_deg_l1000.py`, DESeq2-style median-of-ratios)
- **ALS-SG:** 1,481 DEGs at BH FDR < 0.05 (1,094 up with `log2FC > 0.3`, 386 down with `log2FC < -0.3`); top 150 up-regulated HGNC symbols queried.
- **ALS-Ox:** 80 DEGs at BH FDR < 0.05 (24 up with `log2FC > 0.3`, 56 down with `log2FC < -0.3`); all 24 up-regulated HGNC symbols queried (exploratory).

| Subtype | Rank | Perturbation | Combined Score | Adj. P-value | Status |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **ALS-SG** | 1 | `LJP005 MDAMB231 24H-AS-601245-1.11` | 205.76 | **1.20 × 10⁻³** | FDR < 0.05 |
| **ALS-SG** | 2 | `LJP006 SKBR3 24H-GW-843682X-3.33` | 263.21 | **6.95 × 10⁻³** | FDR < 0.05 |
| **ALS-SG** | 3 | `LJP006 PC3 24H-BI-2536-0.37` | 179.20 | **6.95 × 10⁻³** | FDR < 0.05 |
| **ALS-SG** | 4 | `LJP006 MCF10A 3H-HG-5-88-01-0.04` | 155.85 | **9.32 × 10⁻³** | FDR < 0.05 |
| **ALS-SG** | 5 | `LJP006 A549 24H-BMS-387032-0.12` | 132.18 | **1.36 × 10⁻²** | FDR < 0.05 |
| **ALS-Ox** | 1 | `CPC014 VCAP 24H-s1169-10.0` | 371.76 | 0.0989 | Exploratory |
| **ALS-Ox** | 2 | `LJP009 HA1E 24H-BI-2536-10` | 364.99 | 0.0989 | Exploratory |
| **ALS-Ox** | 3 | `CPC018 A375 6H-BRD-A65327625-10.0` | 1508.89 | 0.0989 | Exploratory |
| **ALS-Ox** | 4 | `CPC001 HCC515 24H-jak3 inhibitor i-10.0` | 235.71 | 0.0989 | Exploratory |
| **ALS-Ox** | 5 | `CPC017 HEPG2 6H-tyrphostin 47-10.0` | 731.63 | 0.0989 | Exploratory |

#### B. Initial `log2(CPM)` Pipeline (`02_map_and_repurpose.py`)
- **ALS-SG (FDR < 0.05):** Withaferin A (Score 477.55, Adj. *p* = 5.82 × 10⁻⁸), Celastrol (Score 153.45, Adj. *p* = 6.19 × 10⁻⁴).
- **ALS-Ox (Exploratory):** PHA-767491 (Score 932.21, Adj. *p* = 0.108), Docetaxel (Score 799.14, Adj. *p* = 0.108).

### 3. Cross-Platform Consensus Panel Benchmark (`08_multicohort_consensus_ml.py`)

| Panel Size (*k*) | 5-Fold CV ROC-AUC | CV Accuracy | Hold-Out AUC | GSE112680 Ox / SG (%) | High-Confidence (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | 0.9894 ± 0.0087 | 0.9342 | 1.000 | 61.2 / 38.8 | 77.4% |
| **20 (selected)** | **0.9963 ± 0.0074** | 0.9208 | **1.000** | 61.7 / 38.3 | 80.9% |
| 30 | 0.9963 ± 0.0074 | 0.9475 | 1.000 | 61.4 / 38.6 | 82.4% |
| 50 | 0.9963 ± 0.0074 | 0.9600 | 1.000 | 60.1 / 39.9 | 85.6% |

### 4. Blood Cell-Type Confounding Check (`10_celltype_confounding_check.py`)

| Feature Set | 5-Fold CV ROC-AUC | SD |
| :--- | :---: | :---: |
| Blood Cell Counts Alone (4 lineages) | 0.8825 | ± 0.0426 |
| **Cell-Type-Adjusted 20-Gene Residuals** | **0.7945** | **± 0.1170** |
| Full 20-Gene Consensus Panel | 1.0000 | ± 0.0000 |

### 5. Verified STRING-db Protein-Protein Interaction Bridges (`06_string_ppi_network.py`)

| Protein A | Protein B | Combined Score |
| :--- | :--- | :---: |
| `SOD1` | `RNF19A` | **0.954** |
| `TARDBP` | `FMR1` | **0.686** |
| `IQGAP2` | `RELA` | **0.654** |
| `FMR1` | `TIA1` | **0.648** |
| `FMR1` | `DDX3X` | **0.568** |
| `RNF146` | `RELA` | 0.460 |
| `NFKB1` | `IQGAP2` | 0.418 |
| `TIA1` | `PNISR` | 0.407 |

---

## Repository Structure (Scripts `01`–`12` + Platform UI)

| Script / File | Description |
| :--- | :--- |
| `01_als_subtyping.py` | Downloads `GSE234297`, computes `log2(CPM + 1)`, runs PCA + K-Means (`k = 2`), exports discovery DEGs and `als_ideathon_outputs/sals_subtype_assignments.csv`. |
| `02_map_and_repurpose.py` | Maps Entrez IDs to HGNC symbols via MyGene.info and queries Enrichr (`GO_Biological_Process_2023`, `LINCS_L1000_Chem_Pert_down/up`) on initial `log2(CPM)` DEGs. |
| `03_train_and_validate_ml.py` | Zero-leakage 80/20 split training and validation of the primary 20-gene classifier (`als_subtype_classifier.pkl`). |
| `04_predict_patient_demo.py` | CLI prototype for scoring external 20-gene expression CSVs and cohort reference samples. |
| `05_test_external_gse115259.py` | Cross-tissue QC stress test on 11 Italian PBMC RNA-seq samples (`GSE115259_RAW.tar`), motivating matched whole-blood protocols. |
| `06_string_ppi_network.py` | Queries STRING-db human PPI interactions bridging blood biomarkers, canonical ALS genes, and L1000 targets. |
| `07_validate_wholeblood_gse112680.py` | Downloads `GSE112680` + `GPL10558`, aligns probe expression to `GSE234297` scale, and evaluates whole-blood subtype transfer. |
| `08_multicohort_consensus_ml.py` | Benchmarks cross-platform consensus panel sizes (`k = 10, 20, 30, 50`) across `GSE234297 ∩ GSE112680` and exports `als_consensus_classifier_k20.pkl`. |
| `09_solve_circularity_clinical_anchoring.py` | Isolates `GSE112680` confirmed ALS cases (`N = 164`, excluding controls/mimics) and extracts clinical endpoints for non-circular anchoring. |
| `10_celltype_confounding_check.py` | Decomposes subtype signal into 4 blood cell-lineage markers vs. cell-type-adjusted 20-gene residuals. |
| `11_nb_glm_deg_l1000.py` | Performs DESeq2-style median-of-ratios normalization and per-gene `statsmodels` Negative Binomial GLMs (top 3,500 variable genes per subtype vs. 48 controls, BH FDR < 0.05), MyGene.info mapping, and Enrichr `LINCS_L1000_Chem_Pert_down` querying. |
| `12_pooled_survival_gse112676_112680.py` | Downloads `GSE112676` + `GPL6947`, classifies `N = 233` confirmed ALS cases, pools with `GSE112680` (`N = 164`) into `N = 397`, and runs Chi-Square, Mann-Whitney, Fisher's exact (`censored == 0` death), and Mantel-Haenszel KM Log-Rank tests. |
| `app.py` | RUO Streamlit research dashboard supporting single-sample attribution, batch trial-arm stratification, NB-GLM + `log2(CPM)` L1000 rankings, STRING-db PPI exploration, and pooled `N = 397` validation views. |
| `figures/` | Publication-grade 300 DPI figures (`fig1_discovery_l1000.png`, `fig2_pooled_n397_validation.png`, `fig3_confounding_and_ppi.png`). |

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt scipy seaborn requests statsmodels

# Core discovery, NB-GLM L1000 repurposing, and pooled N=397 validation
python 01_als_subtyping.py
python 02_map_and_repurpose.py
python 08_multicohort_consensus_ml.py
python 10_celltype_confounding_check.py
python 11_nb_glm_deg_l1000.py
python 12_pooled_survival_gse112676_112680.py

# Launch RUO research dashboard
streamlit run app.py
```

---

## Private Offline Deployment (Docker)

For biotech startups, CROs, and hospital labs handling unpublished or proprietary cohorts, AXIS deploys **100% offline inside your firewall** with zero outbound cloud data transmission (non-root container `axisuser`, zero-retention ephemeral RAM processing, Research Use Only):

```bash
cp .env.example .env && docker compose up --build
```

| Service | Local URL | Purpose |
| :--- | :--- | :--- |
| **AXIS Web UI** (`axis-web`) | `http://localhost:8501` | Full interactive Streamlit platform (ALS `N = 397` + AXIS Universal) |
| **FastAPI REST API** (`axis-api`) | `http://localhost:8000/docs` | Swagger/OpenAPI docs & programmatic endpoints (`/health`, `/v1/predict/als`, `/v1/subtyping/universal`) |

> To enforce `AXIS-PRO` access keys on both services, mint a key via `python3 auth_gate.py --generate "LabName"` and place **only** its SHA-256 hash into `AXIS_PRO_KEY_HASHES` inside `.env`.

---

## License & Disclaimer

Released under the [MIT License](LICENSE) — Copyright © 2026 Keshav Sharma / Team AXIS.

**Research Use Only (RUO):** All models, figures, subtype assignments, and compound rankings are computational research outputs derived from public NCBI GEO datasets (`GSE234297`, `GSE112676`, `GSE112680`, `GSE115259`). They are **not** cleared or approved for clinical diagnosis, prognosis, or therapeutic prescribing.

---

## Citation

If you use **AXIS** in your research, please cite the published Zenodo preprint:

- **Author:** Keshav Sharma ([ORCID: 0009-0009-8578-5444](https://orcid.org/0009-0009-8578-5444))
- **DOI:** [https://doi.org/10.5281/zenodo.25750263](https://doi.org/10.5281/zenodo.25750263)

### APA

```text
Sharma, K. (2026). AXIS: Cross-Platform Blood Transcriptomic Stratification, External Clinical Anchoring, and Subtype-Matched Drug Repurposing in Sporadic Amyotrophic Lateral Sclerosis. Zenodo. https://doi.org/10.5281/zenodo.25750263
```

### BibTeX

```bibtex
@misc{sharma_2026_axis_als,
  author       = {Sharma, Keshav},
  title        = {{AXIS: Cross-Platform Blood Transcriptomic Stratification, External Clinical Anchoring, and Subtype-Matched Drug Repurposing in Sporadic Amyotrophic Lateral Sclerosis}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25750263},
  url          = {https://doi.org/10.5281/zenodo.25750263}
}
```