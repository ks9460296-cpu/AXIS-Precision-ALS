"""
Team AXIS — Deterministic Offline Unit & Integration Tests for Weeks 2–3
Covers universal_subtyping, universal_drug_repurposing, universal_ppi,
universal_biomarker_panel, universal_confounding, geo_fetcher, auth_gate,
client_intake, FastAPI backend (api.py), and Streamlit AppTest.

All external HTTP calls are mocked so CI never flakes on network timeouts.
Strictly Research Use Only (RUO).
"""

import gzip
import io
import json
import os
from unittest.mock import MagicMock, patch
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import api
import auth_gate as ag
import client_intake as ci
import demo_case_studies as dcs
import figure_pack_exporter as fpe
import geo_fetcher as gf
import universal_biomarker_panel as ubp
import universal_confounding as uconf
import universal_drug_repurposing as udr
import universal_ppi as uppi
import universal_subtyping as usub


# ---------------------------------------------------------------------------
# Day 8: universal_subtyping.py
# ---------------------------------------------------------------------------


def test_universal_subtyping_recovers_two_clusters():
    rng = np.random.default_rng(42)
    base = rng.poisson(lam=120, size=(300, 30)).astype(float)
    base[:30, 15:] = rng.poisson(lam=520, size=(30, 15))
    base[30:60, :15] = rng.poisson(lam=520, size=(30, 15))
    df = pd.DataFrame(
        base,
        index=[f"GENE_{i:03d}" for i in range(300)],
        columns=[f"Sample_{j:02d}" for j in range(30)],
    )
    res = usub.run_universal_subtyping(df, n_hvg=250, k_mode="auto")
    assert res["prep_info"]["raw_counts_normalized"] is True
    assert res["selected_k"] == 2
    assert res["best_silhouette"] > 0.4
    for cname, mdf in res["markers_by_cluster"].items():
        assert not mdf.empty
        assert np.all(np.isfinite(mdf["Adj. P-value"]))


# ---------------------------------------------------------------------------
# Day 10: universal_drug_repurposing.py
# ---------------------------------------------------------------------------


def test_parse_l1000_term_standard_and_spaced_compounds():
    p1 = udr.parse_l1000_term("LJP005 MDAMB231 24H-AS-601245-1.11")
    assert p1["Compound"] == "AS-601245"
    assert p1["Cell_Line"] == "MDAMB231"
    assert p1["Timepoint"] == "24H"
    assert p1["Dose"] == "1.11"

    p2 = udr.parse_l1000_term("CPC001 HCC515 24H-jak3 inhibitor i-10.0")
    assert p2["Compound"] == "jak3 inhibitor i"
    assert p2["Cell_Line"] == "HCC515"
    assert p2["Timepoint"] == "24H"
    assert p2["Dose"] == "10.0"

    p3 = udr.parse_l1000_term("UNUSUAL_FALLBACK_ENTRY")
    assert p3["Compound"] == "UNUSUAL_FALLBACK_ENTRY"


# ---------------------------------------------------------------------------
# Day 11: universal_ppi.py
# ---------------------------------------------------------------------------


def test_universal_ppi_dedup_hubs_and_png_export():
    sample_json = [
        {"preferredName_A": "SOD1", "preferredName_B": "RNF19A", "score": 0.954, "escore": 0.72, "dscore": 0.0, "tscore": 0.85},
        {"preferredName_A": "RNF19A", "preferredName_B": "SOD1", "score": 0.610, "escore": 0.20, "dscore": 0.0, "tscore": 0.40},
        {"preferredName_A": "RELA", "preferredName_B": "RELA", "score": 0.999, "escore": 0.99, "dscore": 0.0, "tscore": 0.99},
        {"preferredName_A": "IQGAP2", "preferredName_B": "RELA", "score": 0.654, "escore": 0.30, "dscore": 0.0, "tscore": 0.58},
        {"preferredName_A": "NFKB1", "preferredName_B": "RELA", "score": 0.999, "escore": 0.98, "dscore": 0.90, "tscore": 0.95},
    ]
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = sample_json

    with patch("universal_ppi.requests.post", return_value=mock_resp):
        edges = uppi.query_stringdb_network(["SOD1", "RNF19A", "IQGAP2", "RELA", "NFKB1"], use_cache=False)

    assert len(edges) == 3
    G, hubs = uppi.build_ppi_graph_and_hubs(edges, anchor_genes=["RELA"])
    assert G.number_of_nodes() == 5 and G.number_of_edges() == 3
    assert hubs.iloc[0]["Protein"] == "RELA"
    assert hubs.iloc[0]["Degree"] == 2
    assert bool(hubs.iloc[0]["Is_Anchor"]) is True

    png_bytes = uppi.export_ppi_png_300dpi(G, hubs, title="Pytest PPI", anchor_genes=["RELA"])
    assert png_bytes.startswith(b"\x89PNG")
    assert len(png_bytes) > 20_000


# ---------------------------------------------------------------------------
# Day 12 & Day 13: universal_biomarker_panel.py & universal_confounding.py
# ---------------------------------------------------------------------------


def test_biomarker_panel_zero_leakage_and_json_export():
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 1.0, size=(80, 40))
    X[:8, 20:] += 2.8
    df = pd.DataFrame(X, index=[f"G_{i:02d}" for i in range(80)], columns=[f"S_{j:02d}" for j in range(40)])
    labels = ["Cluster_1"] * 20 + ["Cluster_2"] * 20

    res = ubp.benchmark_zero_leakage_panels(df, labels, k_grid=(5, 10, 20), n_splits=5)
    bdf = res["benchmark_df"]
    assert (bdf["CV_AUC_Mean"] >= 0.0).all() and (bdf["CV_AUC_Mean"] <= 1.0).all()
    assert res["recommended_k"] in (5, 10, 20)
    serialized = json.dumps(res["portable_models_by_k"][res["recommended_k"]], allow_nan=False)
    assert len(serialized) > 100


def test_confounding_ols_residual_decomposition():
    rng = np.random.default_rng(11)
    n = 40
    labels = ["Cluster_1"] * 20 + ["Cluster_2"] * 20
    y = np.array([0] * 20 + [1] * 20, dtype=float)
    neut = rng.normal(0, 1, n) + 0.8 * y
    lymph = rng.normal(0, 1, n) - 0.7 * y
    data = {
        "CSF3R": neut + rng.normal(0, 0.25, n),
        "CD3D": lymph + rng.normal(0, 0.25, n),
        "HBA1": rng.normal(0, 1, n),
    }
    panel = []
    for i in range(6):
        g = f"SIG_{i}"
        data[g] = 1.9 * y + rng.normal(0, 0.6, n)
        panel.append(g)
    expr_df = pd.DataFrame(data, index=[f"S{i:02d}" for i in range(n)]).T

    res = uconf.run_celltype_confounding_check(expr_df, labels, panel, tissue_preset="Whole Blood / PBMC", n_splits=5)
    assert res["status"] == "ok"
    assert 0.0 <= res["mean_r2_explained"] <= 1.0
    for mvals in res["cv_results"].values():
        assert 0.0 <= mvals["mean"] <= 1.0


# ---------------------------------------------------------------------------
# Day 14: geo_fetcher.py
# ---------------------------------------------------------------------------


def test_geo_fetcher_url_builder_probe_detection_and_parse():
    assert gf.build_geo_matrix_dir_url("GSE112680") == "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE112nnn/GSE112680/matrix/"
    assert gf.build_geo_matrix_dir_url("GSE4290") == "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE4nnn/GSE4290/matrix/"
    assert gf.build_geo_matrix_dir_url("GSE99") == "https://ftp.ncbi.nlm.nih.gov/geo/series/GSEnnn/GSE99/matrix/"

    is_probe, frac = gf.detect_probe_ids(["ILMN_1001", "200001_at", "200002_s_at", "TP53"])
    assert is_probe is True and frac == pytest.approx(0.75)

    txt = (
        '!Series_title\t"Mock GEO Cohort"\n'
        '!Series_geo_accession\t"GSE4290"\n'
        '!Series_summary\t"Summary text."\n'
        '!Series_platform_id\t"GPL570"\n'
        '!Sample_title\t"S1"\t"S2"\t"S3"\t"S4"\n'
        '!Sample_geo_accession\t"GSM1"\t"GSM2"\t"GSM3"\t"GSM4"\n'
        '!Sample_organism_ch1\t"Homo sapiens"\t"Homo sapiens"\t"Homo sapiens"\t"Homo sapiens"\n'
        '!Sample_characteristics_ch1\t"tissue: cortex"\t"tissue: cortex"\t"tissue: tumor"\t"tissue: tumor"\n'
        "!series_matrix_table_begin\n"
        '"ID_REF"\t"GSM1"\t"GSM2"\t"GSM3"\t"GSM4"\n'
        '"TP53"\t5.1\t5.3\t9.2\t9.5\n'
        '"EGFR"\t2.2\t2.4\t8.1\t8.4\n'
        "!series_matrix_table_end\n"
    )
    parsed = gf.parse_series_matrix_bytes(gzip.compress(txt.encode("utf-8")))
    assert parsed["gse_id"] == "GSE4290"
    assert parsed["matrix_empty"] is False
    assert parsed["expr_df"].shape == (2, 4)
    assert "tissue" in parsed["sample_meta_df"].columns


# ---------------------------------------------------------------------------
# Day 18: auth_gate.py
# ---------------------------------------------------------------------------


def test_auth_gate_sha256_and_sample_tier_limits(monkeypatch):
    minted = ag.generate_client_key("PytestLab")
    monkeypatch.delenv("AXIS_PRO_KEYS", raising=False)
    monkeypatch.setenv("AXIS_PRO_KEY_HASHES", minted["sha256_hash"])

    assert ag.verify_pro_key(minted["access_key"]) is True
    assert ag.verify_pro_key("AXIS-PRO-INVALID-0000") is False

    df60 = pd.DataFrame(np.zeros((8, 60)), columns=[f"S{i}" for i in range(60)])
    free_df, free_info = ag.apply_sample_tier_limit(df60, is_pro=False, is_demo=False)
    assert free_df.shape == (8, 25) and free_info["truncated"] is True

    pro_df, pro_info = ag.apply_sample_tier_limit(df60, is_pro=True, is_demo=False)
    assert pro_df.shape == (8, 60) and pro_info["truncated"] is False

    demo_df, demo_info = ag.apply_sample_tier_limit(df60, is_pro=False, is_demo=True)
    assert demo_df.shape == (8, 60) and demo_info["truncated"] is False


# ---------------------------------------------------------------------------
# Day 19: client_intake.py
# ---------------------------------------------------------------------------


def test_client_intake_founding_discount_quotes():
    q_inr = ci.calculate_ruo_quote(50, currency="INR", apply_founding_discount=True)
    assert q_inr["recommended_tier"] == "Custom Cohort Report"
    assert q_inr["final_total"] == 1999

    q_usd = ci.calculate_ruo_quote(50, currency="USD", apply_founding_discount=True)
    assert q_usd["recommended_tier"] == "Custom Cohort Report"
    assert q_usd["final_total"] == 39

    q_pilot_inr = ci.calculate_ruo_quote(250, currency="INR", apply_founding_discount=True)
    assert q_pilot_inr["recommended_tier"] == "AXIS Pro Private / CRO Pilot"
    assert q_pilot_inr["final_total"] == 7499

    q_pilot_usd = ci.calculate_ruo_quote(40, currency="USD", include_docker_api=True, apply_founding_discount=True)
    assert q_pilot_usd["recommended_tier"] == "AXIS Pro Private / CRO Pilot"
    assert q_pilot_usd["final_total"] == 125


# ---------------------------------------------------------------------------
# Day 17: api.py FastAPI TestClient
# ---------------------------------------------------------------------------


def test_fastapi_endpoints_and_api_key_gating(monkeypatch):
    client = TestClient(api.app)

    # Unconfigured local dev mode
    monkeypatch.delenv("AXIS_PRO_KEYS", raising=False)
    monkeypatch.delenv("AXIS_PRO_KEY_HASHES", raising=False)

    h = client.get("/health")
    assert h.status_code == 200 and h.json()["ruo_only"] is True

    m = client.get("/v1/models/als-k20")
    assert m.status_code == 200 and len(m.json()["genes"]) == 20

    pred_payload = {
        "apply_zscore": True,
        "samples": [
            {"sample_id": "S1", "expression": {g: 6.0 for g in api.FEATURE_NAMES}},
            {"sample_id": "S2", "expression": {g: 2.0 for g in api.FEATURE_NAMES}},
        ],
    }
    pr = client.post("/v1/predict/als", json=pred_payload)
    assert pr.status_code == 200 and pr.json()["n_samples"] == 2

    rng = np.random.default_rng(42)
    mat = rng.normal(5.0, 0.5, size=(40, 12))
    mat[:10, 6:] += 3.5
    uni_payload = {
        "sample_ids": [f"S{i:02d}" for i in range(12)],
        "gene_ids": [f"G{i:02d}" for i in range(40)],
        "values": np.round(mat, 3).tolist(),
        "n_hvg": 40,
        "k_mode": "auto",
        "fixed_k": 2,
    }
    ur = client.post("/v1/subtyping/universal", json=uni_payload)
    assert ur.status_code == 200 and ur.json()["selected_k"] == 2

    # Enforce X-API-Key gating when SHA-256 hash is set
    minted = ag.generate_client_key("CILab")
    monkeypatch.setenv("AXIS_PRO_KEY_HASHES", minted["sha256_hash"])
    assert client.get("/health").status_code == 200
    assert client.post("/v1/predict/als", json=pred_payload).status_code == 401
    assert client.post("/v1/predict/als", json=pred_payload, headers={"X-API-Key": "WRONG"}).status_code == 401
    assert client.post("/v1/predict/als", json=pred_payload, headers={"X-API-Key": minted["access_key"]}).status_code == 200


# ---------------------------------------------------------------------------
# Day 23: demo_case_studies.py (Multi-Disease Synthetic HGNC Benchmarks)
# ---------------------------------------------------------------------------


def test_oncology_and_alzheimers_benchmarks_subtyping_and_confounding():
    cases = [
        (
            dcs.build_oncology_tumor_benchmark,
            "Solid Tumor Microenvironment",
            "TP53, EGFR, STAT1, ESR1",
            {"ESR1", "GATA3", "MKI67", "CXCL9", "STAT1", "CD3D", "EPCAM"},
        ),
        (
            dcs.build_alzheimers_cns_benchmark,
            "CNS / Brain Tissue",
            "APP, MAPT, APOE, TREM2",
            {"TREM2", "TYROBP", "GFAP", "RBFOX3", "SYN1", "APOE", "MBP"},
        ),
    ]
    for builder, expected_preset, expected_anchors, required_genes in cases:
        df, meta = builder()
        assert df.shape[1] == 48
        assert 120 <= df.shape[0] <= 160
        assert meta["is_synthetic"] is True
        assert meta["recommended_tissue_preset"] == expected_preset
        assert meta["recommended_ppi_anchors"] == expected_anchors
        assert required_genes.issubset(set(df.index))
        assert df.index.is_unique

        sub_res = usub.run_universal_subtyping(df, n_hvg=2000, k_mode="auto")
        assert sub_res["selected_k"] == 2
        assert sub_res["best_silhouette"] > 0.35

        panel_genes = sub_res["markers_by_cluster"]["Cluster_1"]["Gene"].head(20).tolist()
        conf_res = uconf.run_celltype_confounding_check(
            expr_df=sub_res["norm_expr_df"],
            cluster_labels=sub_res["assignments_df"]["Cluster"].tolist(),
            panel_genes=panel_genes,
            tissue_preset=expected_preset,
            n_splits=5,
        )
        assert conf_res["status"] == "ok"
        assert len(conf_res["detected_lineages"]) >= 4
        assert 0.0 < conf_res["mean_r2_explained"] < 0.95
        resid_auc = conf_res["cv_results"]["Cell-Type-Adjusted Residuals Alone"]["mean"]
        assert resid_auc > 0.75


# ---------------------------------------------------------------------------
# Day 24: figure_pack_exporter.py (300-DPI Publication ZIP + Legends)
# ---------------------------------------------------------------------------


def test_figure_pack_exporter_core_and_full_zip():
    df, meta = dcs.build_oncology_tumor_benchmark()
    sub_res = usub.run_universal_subtyping(df, n_hvg=2000, k_mode="auto")
    sub_res["cohort_label"] = meta["label"]
    sub_res["is_synthetic"] = True

    # Core 2/7 export (immediately after Day 8 subtyping)
    core_bytes, core_files = fpe.build_publication_figure_pack_zip(sub_res)
    with zipfile.ZipFile(io.BytesIO(core_bytes), "r") as zf:
        names = set(zf.namelist())
        for req in (
            "figures/01_PCA_and_Silhouette_Subtyping_300dpi.png",
            "figures/02_Cluster_Marker_Volcano_300dpi.png",
            "tables/subtype_assignments.csv",
            "tables/cluster_marker_genes.csv",
            "FIGURE_LEGENDS_AND_METHODS.txt",
        ):
            assert req in names, f"Missing {req} in core ZIP"
            data = zf.read(req)
            assert len(data) > 100
            if req.endswith(".png"):
                assert data.startswith(b"\x89PNG")
        legends = zf.read("FIGURE_LEGENDS_AND_METHODS.txt").decode("utf-8")
        assert "10.5281/zenodo.25750263" in legends
        assert "Research Use Only" in legends
        assert "patient" not in legends.lower()
        assert "consumer" not in legends.lower()

    # Full 7/7 export covering every downstream module renderer
    pw_state = {
        "cluster": "Cluster_1",
        "direction": "Upregulated",
        "libraries": ["GO_Biological_Process_2023"],
        "results": {
            "GO_Biological_Process_2023": pd.DataFrame(
                [
                    {"Term": "Interferon-gamma-mediated signaling", "Overlap": "8/60", "P_value": 1e-6, "Adj_P_value": 2e-4, "Odds_Ratio": 14.2, "Combined_Score": 185.3, "Genes": "STAT1;IFNG;CXCL9"},
                    {"Term": "Mitotic sister chromatid segregation", "Overlap": "5/90", "P_value": 5e-3, "Adj_P_value": 0.08, "Odds_Ratio": 4.1, "Combined_Score": 32.0, "Genes": "MKI67;TOP2A"},
                ]
            )
        },
    }
    dr_state = {
        "cluster": "Cluster_1",
        "mode_label": "Reverse Upregulated Signature",
        "deduplicated": True,
        "df": pd.DataFrame(
            [
                {"Compound": "AS-601245", "Cell_Line": "MDAMB231", "Timepoint": "24H", "Dose": "1.11", "Direction": "Suppresses Up-DEGs", "Combined_Score": 205.7, "P_value": 1e-7, "Adj_P_value": 0.0012, "Overlap": "9/150", "Overlap_Genes": "STAT1", "Evidence_Tier": "FDR < 0.05"},
                {"Compound": "BI-2536", "Cell_Line": "PC3", "Timepoint": "24H", "Dose": "0.37", "Direction": "Suppresses Up-DEGs", "Combined_Score": 142.0, "P_value": 2e-3, "Adj_P_value": 0.0989, "Overlap": "5/150", "Overlap_Genes": "CDK1", "Evidence_Tier": "Exploratory"},
            ]
        ),
    }
    edges_df = pd.DataFrame(
        [
            {"Protein_A": "TP53", "Protein_B": "STAT1", "Combined_Score": 0.85, "Experimental_Score": 0.4, "Database_Score": 0.5, "Textmining_Score": 0.7},
            {"Protein_A": "EGFR", "Protein_B": "STAT1", "Combined_Score": 0.91, "Experimental_Score": 0.6, "Database_Score": 0.7, "Textmining_Score": 0.8},
        ]
    )
    G, hubs = uppi.build_ppi_graph_and_hubs(edges_df, anchor_genes=["TP53", "EGFR"])
    ppi_state = {"cluster": "Cluster_1", "confidence": 0.4, "anchor_genes": ["TP53", "EGFR"], "edges_df": edges_df, "hubs_df": hubs, "graph": G}

    bp_state = ubp.benchmark_zero_leakage_panels(
        sub_res["norm_expr_df"],
        sub_res["assignments_df"]["Cluster"].tolist(),
        k_grid=(5, 10, 20),
        n_splits=5,
    )
    cf_state = uconf.run_celltype_confounding_check(
        sub_res["norm_expr_df"],
        sub_res["assignments_df"]["Cluster"].tolist(),
        bp_state["panels_by_k"][bp_state["recommended_k"]]["Gene"].tolist(),
        tissue_preset="Solid Tumor Microenvironment",
        n_splits=5,
    )

    full_bytes, full_files = fpe.build_publication_figure_pack_zip(
        sub_res,
        pathways_state=pw_state,
        drugs_state=dr_state,
        ppi_state=ppi_state,
        biomarker_state=bp_state,
        confounding_state=cf_state,
    )
    with zipfile.ZipFile(io.BytesIO(full_bytes), "r") as zf:
        names = set(zf.namelist())
        expected_pngs = [
            "figures/01_PCA_and_Silhouette_Subtyping_300dpi.png",
            "figures/02_Cluster_Marker_Volcano_300dpi.png",
            "figures/03_Enrichr_Pathways_300dpi.png",
            "figures/04_LINCS_L1000_Drug_Reversal_300dpi.png",
            "figures/05_STRINGdb_PPI_Network_300dpi.png",
            "figures/06_Biomarker_Panel_Benchmark_300dpi.png",
            "figures/07_CellType_Confounding_Audit_300dpi.png",
        ]
        for ep in expected_pngs:
            assert ep in names, f"Missing {ep} in full ZIP"
            assert zf.read(ep).startswith(b"\x89PNG")
        assert "tables/enrichr_pathways.csv" in names
        assert "tables/lincs_l1000_drugs.csv" in names
        assert "tables/stringdb_ppi_edges.csv" in names
        assert "tables/biomarker_panel.csv" in names
        assert "tables/confounding_lineage_stats.csv" in names
        assert "7 / 7" in zf.read("FIGURE_LEGENDS_AND_METHODS.txt").decode("utf-8")


# ---------------------------------------------------------------------------
# Full Streamlit App Smoke Test
# ---------------------------------------------------------------------------


def test_streamlit_app_initial_load_zero_exceptions():
    app_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
    at = AppTest.from_file(app_path, default_timeout=60).run()
    assert not at.exception, f"Uncaught exceptions in app.py: {at.exception}"
    assert not at.error, f"Error banners in app.py: {at.error}"
