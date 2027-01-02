"""
Team AXIS — Synthetic HGNC-Indexed Multi-Disease Benchmark Showcases
Provides lightweight, deterministic (seed=42) non-ALS expression matrices
for evaluating every AXIS Universal workflow (PCA/K-Means, Live Enrichr,
LINCS L1000, STRING-db PPI, Zero-Leakage Biomarker Panel, and Tissue
Confounding Audits) in one click.

STRICT SCIENTIFIC HONESTY:
Both Oncology Solid Tumor and Alzheimer's CNS benchmarks generated here are
explicitly flagged as Synthetic Benchmark Showcases (`is_synthetic=True`).
They are NEVER disguised as real cohort data. For real-world analysis,
upload a CSV/TSV matrix or fetch a public NCBI GEO accession.

Strictly Research Use Only (RUO) — Zero patient/consumer wording.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Real human HGNC background housekeeping, metabolic, ribosomal, chromatin &
# signaling genes (shared across showcases so Enrichr/STRING-db recognize all symbols).
_BACKGROUND_HGNC_GENES: List[str] = [
    "ACTB", "GAPDH", "RPLP0", "B2M", "TBP", "HPRT1", "PGK1", "PPIA", "HMBS", "GUSB",
    "SDHA", "YWHAZ", "LDHA", "PKM", "HK2", "ENO1", "ALDOA", "TPI1", "G6PD", "IDH1",
    "IDH2", "MDH1", "MDH2", "CS", "ACO2", "FH", "OGDH", "SUCLA2", "ATP5F1A", "ATP5F1B",
    "NDUFA1", "NDUFB8", "UQCRC2", "COX4I1", "CYCS", "SOD1", "SOD2", "CAT", "GPX1", "PRDX1",
    "RPL3", "RPL4", "RPL5", "RPL7", "RPL11", "RPL13A", "RPL19", "RPL27", "RPS3", "RPS6",
    "RPS9", "RPS14", "RPS18", "RPS27A", "EEF1A1", "EEF2", "EIF4A1", "EIF4E", "EIF4G1", "HNRNPA1",
    "HNRNPC", "HNRNPK", "SRSF1", "SRSF2", "SF3B1", "U2AF1", "DDX5", "DDX17", "NPM1", "NCL",
    "HSP90AA1", "HSP90AB1", "HSPA1A", "HSPA5", "HSPA8", "DNAJB1", "CALR", "CANX", "PDI1", "UBC",
    "UBE2I", "PSMA1", "PSMB5", "PSMC2", "PSMD4", "HDAC1", "HDAC2", "EP300", "CREBBP", "SMARCA4",
    "CTNNB1", "GSK3B", "AKT1", "MTOR", "MAPK1", "MAPK3", "RAF1", "KRAS", "PTEN", "PIK3CA",
    "CDKN1A", "CDKN2A", "RB1", "BCL2", "BAX", "CASP3", "JUN", "FOS", "SP1", "YY1",
]

# Replace any non-canonical symbol (PDI1 -> P4HB is canonical HGNC protein disulfide isomerase)
_BACKGROUND_HGNC_GENES = ["P4HB" if g == "PDI1" else g for g in _BACKGROUND_HGNC_GENES]

_ONCOLOGY_CORE_GENES: List[str] = [
    "ESR1", "GATA3", "FOXA1", "PGR", "ERBB2", "MKI67", "TOP2A", "CDK1", "CCNB1", "AURKA",
    "TP53", "EGFR", "MYC", "CD3D", "CD3E", "CD8A", "CD19", "MS4A1", "CD79A", "CD68",
    "CD163", "CSF1R", "LYZ", "CXCL9", "CXCL10", "IFNG", "STAT1", "IDO1", "CD274", "PDCD1",
    "COL1A1", "COL1A2", "FAP", "ACTA2", "PECAM1", "VWF", "CDH5", "EPCAM", "KRT8", "KRT18",
]

_ALZHEIMERS_CORE_GENES: List[str] = [
    "TREM2", "TYROBP", "C1QA", "C1QB", "C1QC", "AIF1", "CX3CR1", "P2RY12", "TMEM119", "GFAP",
    "AQP4", "ALDH1L1", "SLC1A2", "APOE", "MAPT", "APP", "BACE1", "PSEN1", "CLU", "BIN1",
    "RBFOX3", "SYT1", "SNAP25", "MAP2", "SYN1", "GRIN1", "DLG4", "BDNF", "MBP", "PLP1",
    "MOG", "OLIG2", "NFKB1", "RELA", "IL1B", "TNF",
]


def _dedupe_preserve_order(genes: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for g in genes:
        gu = g.strip().upper()
        if gu and gu not in seen:
            seen.add(gu)
            out.append(gu)
    return out


def build_oncology_tumor_benchmark() -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Generate a deterministic synthetic Oncology Solid Tumor benchmark (N=48, HGNC).

    Models two subtypes:
      - Immune-Hot / Interferon-Active (n=24)
      - Proliferative / Luminal-Enriched (n=24)

    Includes BOTH mild tumor microenvironment (TME) composition shifts AND a
    strong independent intracellular interferon/proliferation-luminal axis so
    the Solid Tumor Microenvironment confounding audit demonstrates partial R²
    alongside strong independent residual signal (CV ROC-AUC > 0.75).
    """
    rng = np.random.default_rng(42)
    n_samples = 48
    half = n_samples // 2

    # Balanced latent subtype indicator s in {-0.5, +0.5} (+0.5 = Immune-Hot)
    subtype_bin = np.array([1] * half + [0] * half, dtype=int)
    perm = rng.permutation(n_samples)
    subtype_bin = subtype_bin[perm]
    s = subtype_bin.astype(float) - 0.5
    true_labels = [
        "Immune-Hot / Interferon-Active" if b == 1 else "Proliferative / Luminal-Enriched"
        for b in subtype_bin
    ]

    # Mildly correlated TME lineage latents + independent stromal variation
    z_tcell = 0.75 * s + rng.normal(0.0, 0.90, size=n_samples)
    z_bcell = 0.55 * s + rng.normal(0.0, 0.95, size=n_samples)
    z_myeloid = 0.55 * s + rng.normal(0.0, 0.95, size=n_samples)
    z_epi = -0.60 * s + rng.normal(0.0, 0.95, size=n_samples)
    z_caf = rng.normal(0.0, 1.00, size=n_samples)
    z_endo = rng.normal(0.0, 1.00, size=n_samples)

    # Independent intracellular axis orthogonal to TME latents
    # (drives proliferation, hormone signaling & interferon-checkpoint programs)
    genes = _dedupe_preserve_order(_ONCOLOGY_CORE_GENES + _BACKGROUND_HGNC_GENES)
    mat: Dict[str, np.ndarray] = {}

    for g in genes:
        base = rng.uniform(5.2, 8.0)
        noise = rng.normal(0.0, 0.55, size=n_samples)

        if g in {"CD3D", "CD3E", "CD8A"}:
            vals = base + 1.05 * z_tcell + 0.45 * s + noise
        elif g in {"CD19", "MS4A1", "CD79A"}:
            vals = base + 0.95 * z_bcell + 0.25 * s + noise
        elif g in {"CD68", "CD163", "CSF1R", "LYZ"}:
            vals = base + 0.95 * z_myeloid + 0.25 * s + noise
        elif g in {"COL1A1", "COL1A2", "FAP", "ACTA2"}:
            vals = base + 0.95 * z_caf + noise
        elif g in {"PECAM1", "VWF", "CDH5"}:
            vals = base + 0.95 * z_endo + noise
        elif g in {"EPCAM", "KRT8", "KRT18"}:
            vals = base + 0.90 * z_epi - 0.35 * s + noise
        elif g in {"CXCL9", "CXCL10", "IFNG", "STAT1", "IDO1", "CD274", "PDCD1"}:
            # Strong Immune-Hot intracellular interferon / checkpoint program
            vals = base + 2.55 * s + 0.45 * z_tcell + rng.normal(0.0, 0.48, size=n_samples)
        elif g in {"ESR1", "GATA3", "FOXA1", "PGR", "ERBB2"}:
            # Strong Luminal signaling axis
            vals = base - 2.45 * s + 0.40 * z_epi + rng.normal(0.0, 0.48, size=n_samples)
        elif g in {"MKI67", "TOP2A", "CDK1", "CCNB1", "AURKA", "MYC"}:
            # Strong Proliferative cell-cycle axis
            vals = base - 2.25 * s + 0.25 * z_epi + rng.normal(0.0, 0.50, size=n_samples)
        elif g == "TP53":
            vals = base - 0.85 * s + rng.normal(0.0, 0.60, size=n_samples)
        elif g == "EGFR":
            vals = base + 0.90 * s + 0.25 * z_epi + rng.normal(0.0, 0.55, size=n_samples)
        else:
            # Background genes with subtle biological variation (kept on log2 scale)
            vals = base + rng.normal(0.0, 0.45, size=n_samples)

        mat[g] = np.round(np.clip(vals, 0.2, 16.0), 4)

    sample_ids = [f"ONC_S{i + 1:02d}" for i in range(n_samples)]
    df = pd.DataFrame(mat, index=sample_ids).T
    df.index.name = "Gene"

    meta: Dict[str, object] = {
        "key": "oncology_tumor",
        "label": "Oncology Solid Tumor Showcase (Synthetic Benchmark, N=48)",
        "short_label": "Oncology Solid Tumor — Synthetic Benchmark Showcase (N = 48, HGNC)",
        "is_synthetic": True,
        "recommended_tissue_preset": "Solid Tumor Microenvironment",
        "recommended_ppi_anchors": "TP53, EGFR, STAT1, ESR1",
        "description": (
            "Synthetic HGNC-indexed solid tumor benchmark (N = 48) contrasting "
            "Immune-Hot / Interferon-Active vs. Proliferative / Luminal-Enriched subtypes "
            "with mild TME composition shifts and an independent intracellular signaling axis."
        ),
        "n_samples": int(df.shape[1]),
        "n_genes": int(df.shape[0]),
        "expected_subtypes": {
            "Immune-Hot / Interferon-Active": int(subtype_bin.sum()),
            "Proliferative / Luminal-Enriched": int(n_samples - subtype_bin.sum()),
        },
        "true_labels_by_sample": dict(zip(sample_ids, true_labels)),
    }
    return df, meta


def build_alzheimers_cns_benchmark() -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Generate a deterministic synthetic Alzheimer's CNS benchmark (N=48, HGNC).

    Models two subtypes:
      - Neuroinflammatory / Microglial-Active (n=24)
      - Synaptic-Preserved (n=24)

    Includes BOTH mild glial/neuronal cell-proportion shifts AND a strong
    independent intracellular neuroinflammatory/synaptic signaling axis so the
    CNS / Brain Tissue confounding audit demonstrates partial R² alongside
    independent residual signal (CV ROC-AUC > 0.75).
    """
    rng = np.random.default_rng(42)
    n_samples = 48
    half = n_samples // 2

    # Balanced latent subtype indicator s in {-0.5, +0.5} (+0.5 = Neuroinflammatory)
    subtype_bin = np.array([1] * half + [0] * half, dtype=int)
    perm = rng.permutation(n_samples)
    subtype_bin = subtype_bin[perm]
    s = subtype_bin.astype(float) - 0.5
    true_labels = [
        "Neuroinflammatory / Microglial-Active" if b == 1 else "Synaptic-Preserved"
        for b in subtype_bin
    ]

    # Mildly correlated CNS cell-lineage latents + independent tissue variation
    z_micro = 0.75 * s + rng.normal(0.0, 0.90, size=n_samples)
    z_astro = 0.55 * s + rng.normal(0.0, 0.95, size=n_samples)
    z_neuron = -0.70 * s + rng.normal(0.0, 0.90, size=n_samples)
    z_oligo = rng.normal(0.0, 1.00, size=n_samples)

    genes = _dedupe_preserve_order(_ALZHEIMERS_CORE_GENES + _BACKGROUND_HGNC_GENES)
    mat: Dict[str, np.ndarray] = {}

    for g in genes:
        base = rng.uniform(5.2, 8.0)
        noise = rng.normal(0.0, 0.55, size=n_samples)

        if g in {"CX3CR1", "P2RY12", "TMEM119", "AIF1"}:
            vals = base + 1.05 * z_micro + 0.40 * s + noise
        elif g in {"GFAP", "AQP4", "ALDH1L1", "SLC1A2"}:
            vals = base + 0.95 * z_astro + 0.30 * s + noise
        elif g in {"RBFOX3", "SYT1", "SNAP25", "MAP2"}:
            vals = base + 1.00 * z_neuron - 0.35 * s + noise
        elif g in {"MBP", "PLP1", "MOG", "OLIG2"}:
            vals = base + 0.95 * z_oligo + noise
        elif g in {"TREM2", "TYROBP", "C1QA", "C1QB", "C1QC", "NFKB1", "RELA", "IL1B", "TNF"}:
            # Strong Neuroinflammatory / Microglial-Active intracellular axis
            vals = base + 2.50 * s + 0.45 * z_micro + rng.normal(0.0, 0.48, size=n_samples)
        elif g in {"APOE", "CLU", "BACE1", "PSEN1"}:
            # Modest AD-associated amyloid/lipid axis enriched in Neuroinflammatory subtype
            vals = base + 1.75 * s + 0.35 * z_astro + rng.normal(0.0, 0.50, size=n_samples)
        elif g in {"SYN1", "GRIN1", "DLG4", "BDNF"}:
            # Strong Synaptic-Preserved intracellular axis
            vals = base - 2.40 * s + 0.40 * z_neuron + rng.normal(0.0, 0.48, size=n_samples)
        elif g in {"APP", "MAPT", "BIN1"}:
            vals = base - 1.15 * s + 0.25 * z_neuron + rng.normal(0.0, 0.55, size=n_samples)
        else:
            vals = base + rng.normal(0.0, 0.45, size=n_samples)

        mat[g] = np.round(np.clip(vals, 0.2, 16.0), 4)

    sample_ids = [f"CNS_S{i + 1:02d}" for i in range(n_samples)]
    df = pd.DataFrame(mat, index=sample_ids).T
    df.index.name = "Gene"

    meta: Dict[str, object] = {
        "key": "alzheimers_cns",
        "label": "Alzheimer's CNS Showcase (Synthetic Benchmark, N=48)",
        "short_label": "Alzheimer's CNS — Synthetic Benchmark Showcase (N = 48, HGNC)",
        "is_synthetic": True,
        "recommended_tissue_preset": "CNS / Brain Tissue",
        "recommended_ppi_anchors": "APP, MAPT, APOE, TREM2",
        "description": (
            "Synthetic HGNC-indexed CNS/brain benchmark (N = 48) contrasting "
            "Neuroinflammatory / Microglial-Active vs. Synaptic-Preserved subtypes "
            "with mild glial/neuronal shifts and an independent intracellular signaling axis."
        ),
        "n_samples": int(df.shape[1]),
        "n_genes": int(df.shape[0]),
        "expected_subtypes": {
            "Neuroinflammatory / Microglial-Active": int(subtype_bin.sum()),
            "Synaptic-Preserved": int(n_samples - subtype_bin.sum()),
        },
        "true_labels_by_sample": dict(zip(sample_ids, true_labels)),
    }
    return df, meta


DEMO_COHORT_OPTIONS: Dict[str, Dict[str, object]] = {
    "als_gse234297": {
        "picker_label": "Sporadic ALS Whole Blood — Real Public Cohort (GSE234297, N = 96)",
        "source_label": "GSE234297 sALS Whole-Blood Cohort (N=96)",
        "is_synthetic": False,
        "recommended_tissue_preset": "Whole Blood / PBMC",
        "recommended_ppi_anchors": "",
        "caption": (
            "Loads the built-in **GSE234297 sALS whole-blood RNA-seq cohort** (N = 96 cases, "
            "offline Entrez → HGNC symbol mapping) for instant end-to-end testing."
        ),
    },
    "oncology_tumor": {
        "picker_label": "Oncology Solid Tumor — Synthetic Benchmark Showcase (N = 48, HGNC)",
        "source_label": "Oncology Solid Tumor Showcase (Synthetic Benchmark, N=48)",
        "is_synthetic": True,
        "recommended_tissue_preset": "Solid Tumor Microenvironment",
        "recommended_ppi_anchors": "TP53, EGFR, STAT1, ESR1",
        "caption": (
            "**Synthetic Benchmark Showcase (N = 48, HGNC-indexed):** Immune-Hot / Interferon-Active "
            "vs. Proliferative / Luminal-Enriched tumor subtypes for evaluating Solid Tumor TME confounding "
            "audits, Enrichr, L1000, PPI (`TP53, EGFR, STAT1, ESR1`), and zero-leakage biomarker panels."
        ),
    },
    "alzheimers_cns": {
        "picker_label": "Alzheimer's CNS — Synthetic Benchmark Showcase (N = 48, HGNC)",
        "source_label": "Alzheimer's CNS Showcase (Synthetic Benchmark, N=48)",
        "is_synthetic": True,
        "recommended_tissue_preset": "CNS / Brain Tissue",
        "recommended_ppi_anchors": "APP, MAPT, APOE, TREM2",
        "caption": (
            "**Synthetic Benchmark Showcase (N = 48, HGNC-indexed):** Neuroinflammatory / Microglial-Active "
            "vs. Synaptic-Preserved CNS subtypes for evaluating Brain/CNS confounding audits, Enrichr, "
            "L1000, PPI (`APP, MAPT, APOE, TREM2`), and zero-leakage biomarker panels."
        ),
    },
}
