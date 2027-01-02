"""
Team AXIS — Deterministic Offline Unit Tests for Week 1 Modules (Days 1–7 & Day 16 PDF)
Covers qc_normalizer, qc_dashboard, xai_explainer, deg_explorer, clinical_anchoring,
report_generator, and sample_deliverable.

Strictly Research Use Only (RUO). Zero network calls.
"""

import os
import re

import numpy as np
import pandas as pd

import clinical_anchoring as ca
import deg_explorer as deg
import qc_dashboard as qcd
import qc_normalizer as qn
import report_generator as rg
import sample_deliverable as sd
import xai_explainer as xai


# ---------------------------------------------------------------------------
# Day 3: qc_normalizer.py
# ---------------------------------------------------------------------------


def test_qc_normalizer_ensembl_version_stripping_and_raw_counts():
    raw = pd.DataFrame(
        {
            "S1": [500, 300, 200, 800],
            "S2": [600, 250, 150, 900],
            "S3": [450, 320, 180, 750],
        },
        index=["ENSG00000132424.14", "ENSG00000145703.11", "ENSG00000122042.9", "ENSG00000244734.4"],
    )
    panel = ["PNISR", "IQGAP2", "UBL3"]
    norm_df, rep = qn.normalize_expression_matrix(raw, panel)
    assert rep["ensembl_mapped_count"] >= 3
    assert rep["raw_counts_normalized"] is True
    assert "PNISR" in norm_df.index and "IQGAP2" in norm_df.index and "UBL3" in norm_df.index

    qc_pass = qn.evaluate_tissue_and_panel_qc(norm_df, panel, rep)
    assert qc_pass["coverage_status"] == "PASS"
    assert qc_pass["coverage_pct"] == 100.0


def test_qc_normalizer_auto_transpose_and_coverage_tiers():
    # Samples-as-rows matrix (transposed)
    transposed = pd.DataFrame(
        {
            "PNISR": [4.5, 4.8, 5.1, 4.9],
            "IQGAP2": [5.0, 5.2, 4.9, 5.1],
            "HBA1": [12.0, 11.8, 12.1, 11.9],
            "HBB": [12.5, 12.3, 12.4, 12.6],
            "ALAS2": [7.5, 7.2, 7.4, 7.3],
        },
        index=["Sample_01", "Sample_02", "Sample_03", "Sample_04"],
    )
    norm_df, rep = qn.normalize_expression_matrix(transposed, ["PNISR", "IQGAP2", "UBL3"])
    assert rep["orientation_fixed"] is True
    assert norm_df.shape[1] == 4

    qc_warn = qn.evaluate_tissue_and_panel_qc(norm_df, ["PNISR", "IQGAP2", "UBL3"], rep)
    assert qc_warn["coverage_status"] == "WARNING"
    assert 50.0 <= qc_warn["coverage_pct"] < 80.0

    qc_block = qn.evaluate_tissue_and_panel_qc(
        norm_df, ["PNISR", "IQGAP2", "UBL3", "ABHD3", "AVL9", "RNF19A"], rep
    )
    assert qc_block["coverage_status"] == "BLOCKED"
    assert qc_block["coverage_pct"] < 50.0


def test_qc_normalizer_pbmc_erythroid_guardrail():
    # Very low erythroid transcripts relative to housekeeping markers -> PBMC warning
    pbmc_df = pd.DataFrame(
        {
            "S1": [8.5, 8.2, 0.1, 0.0, 0.2, 0.0],
            "S2": [8.7, 8.0, 0.0, 0.1, 0.1, 0.0],
        },
        index=["PNISR", "IQGAP2", "HBA1", "HBA2", "HBB", "GYPA"],
    )
    qc = qn.evaluate_tissue_and_panel_qc(pbmc_df, ["PNISR", "IQGAP2"])
    assert "PASS" not in qc["tissue_guardrail_status"].upper() or qc["warnings"]
    assert qc["tissue_guardrail_status"] in {"WARNING", "PBMC_SUSPECTED", "FLAGGED", "REVIEW"} or len(qc["warnings"]) > 0


# ---------------------------------------------------------------------------
# Day 4: qc_dashboard.py
# ---------------------------------------------------------------------------


def test_qc_dashboard_sample_table_flags_outlier():
    rng = np.random.default_rng(42)
    genes = ["PNISR", "IQGAP2", "UBL3", "ABHD3", "AVL9"]
    vals = rng.normal(6.0, 0.25, size=(5, 25))
    vals[:, 0] = 0.2  # extreme low-expression outlier
    norm_df = pd.DataFrame(vals, index=genes, columns=[f"S{i:02d}" for i in range(25)])

    tbl = qcd.compute_sample_qc_table(norm_df, genes + ["RNF19A"])
    assert len(tbl) == 25
    assert "QC_Status" in tbl.columns and "Outlier_ZScore" in tbl.columns
    assert tbl.loc[tbl["Sample_ID"] == "S00", "QC_Status"].iloc[0] == "REVIEW"


# ---------------------------------------------------------------------------
# Day 5: xai_explainer.py
# ---------------------------------------------------------------------------


def test_xai_exact_linear_attribution_identity():
    zscores = np.array([1.35, -0.82, 0.54, 1.91, -1.10])
    coefs = np.array([0.82, 0.73, 0.66, -0.45, 0.31])
    intercept = -1.0439
    genes = ["PNISR", "IQGAP2", "UBL3", "ABHD3", "RNF19A"]

    attr_df, summary = xai.compute_sample_attributions(zscores, coefs, intercept, genes)
    assert len(attr_df) == 5
    reconstructed = summary["intercept"] + float(attr_df["contribution"].sum())
    assert abs(reconstructed - summary["total_log_odds"]) < 1e-6
    assert abs((summary["prob_ox"] + summary["prob_sg"]) - 1.0) < 1e-6
    assert summary["predicted_subtype"] in {"ALS-Ox", "ALS-SG"}


# ---------------------------------------------------------------------------
# Day 6: deg_explorer.py
# ---------------------------------------------------------------------------


def test_deg_explorer_loads_real_nb_glm_summary_and_filters():
    assert os.path.exists("data/nb_glm_deg_summary.csv")
    df = pd.read_csv("data/nb_glm_deg_summary.csv")
    assert len(df) > 1000
    filt_df, counts = deg.filter_deg_table(df, fdr_thresh=0.05, lfc_thresh=1.0)
    assert np.all(np.isfinite(filt_df["neg_log10_padj"]))
    assert counts["als_sg_sig"] > 0 and counts["als_ox_sig"] > 0
    assert counts["total_sig"] == counts["als_sg_sig"] + counts["als_ox_sig"]


# ---------------------------------------------------------------------------
# Day 7: clinical_anchoring.py
# ---------------------------------------------------------------------------


def test_clinical_anchoring_stats_and_pooled_csv():
    syn = pd.DataFrame(
        {
            "Subtype": ["ALS-Ox"] * 20 + ["ALS-SG"] * 20,
            "Site": ["Bulbar"] * 12 + ["Spinal"] * 8 + ["Bulbar"] * 4 + ["Spinal"] * 16,
            "Age": np.linspace(48.0, 74.0, 40),
            "Time": np.linspace(0.6, 5.5, 40),
            "Event": [1, 1, 1, 0] * 10,
        }
    )
    cat = ca.run_categorical_anchoring(syn, "Subtype", "Site")
    assert np.isfinite(cat["statistic"]) and 0.0 <= cat["p_value"] <= 1.0

    cont = ca.run_continuous_anchoring(syn, "Subtype", "Age")
    assert np.isfinite(cont["statistic"]) and 0.0 <= cont["p_value"] <= 1.0

    km = ca.compute_km_and_logrank(syn, "Subtype", "Time", "Event")
    assert np.isfinite(km["chi2"]) and 0.0 <= km["p_value"] <= 1.0
    assert set(km["curves"].keys()) == {"ALS-Ox", "ALS-SG"}

    pooled_csv = "als_ideathon_outputs/pooled_n397_als_clinical_validation.csv"
    assert os.path.exists(pooled_csv)
    pooled_df = pd.read_csv(pooled_csv)
    assert len(pooled_df) == 397


# ---------------------------------------------------------------------------
# Day 2 & Day 16: report_generator.py & sample_deliverable.py
# ---------------------------------------------------------------------------


def test_report_generator_produces_valid_pdf():
    mock_preds = pd.DataFrame(
        {
            "Sample_ID": [f"CASE_{i:02d}" for i in range(1, 11)],
            "Predicted_Subtype": ["ALS-Ox"] * 6 + ["ALS-SG"] * 4,
            "Prob_ALS_Ox": [0.91, 0.84, 0.77, 0.88, 0.69, 0.93, 0.14, 0.22, 0.09, 0.31],
            "Prob_ALS_SG": [0.09, 0.16, 0.23, 0.12, 0.31, 0.07, 0.86, 0.78, 0.91, 0.69],
        }
    )
    pdf_bytes = rg.generate_ruo_pdf_report(
        mock_preds,
        cohort_name="Pytest Verification Cohort",
        gene_coverage_pct=95.0,
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 10_000


def test_sample_deliverable_pdf_exists_and_builds():
    path = "docs/AXIS_Sample_Client_Report.pdf"
    assert os.path.exists(path)
    disk_bytes = open(path, "rb").read()
    assert disk_bytes.startswith(b"%PDF") and len(disk_bytes) > 50_000
    assert len(re.findall(rb"/Type\s*/Page(?!s)", disk_bytes)) == 5

    mem_bytes = sd.build_sample_client_report_pdf(output_path=None)
    assert mem_bytes.startswith(b"%PDF") and len(mem_bytes) > 50_000
