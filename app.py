"""
Team AXIS (Adaptive eXpression & Intervention System) — Research & Drug Discovery Platform (v2.3)
Strictly Research Use Only (RUO) | Clinical-Trial Stratification & Drug Repurposing Engine
"""

import os
import gzip
import json
import base64
import pickle
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from report_generator import generate_ruo_pdf_report
from qc_normalizer import (
    ENTREZ_TO_HGNC,
    evaluate_tissue_and_panel_qc,
    normalize_expression_matrix,
    read_uploaded_expression_table,
)
from qc_dashboard import render_cohort_qc_dashboard
from xai_explainer import render_sample_xai_explorer
from deg_explorer import render_deg_explorer
from clinical_anchoring import render_clinical_anchoring_explorer
from universal_subtyping import render_universal_subtyping_tab
from pricing_tiers import render_pricing_and_services_tab
from auth_gate import (
    apply_sample_tier_limit,
    render_sidebar_pro_gate,
    render_tier_limit_banner,
)

st.set_page_config(
    page_title="AXIS | Adaptive eXpression & Intervention System (RUO)",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "als_ideathon_outputs")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
FIG_DIR = os.path.join(BASE_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")
NEURO_BG_JPG = os.path.join(ASSETS_DIR, "neuro_bg.jpg")
NEURO_BG_PATH = NEURO_BG_JPG if os.path.exists(NEURO_BG_JPG) else os.path.join(ASSETS_DIR, "neuro_bg.png")
PORTABLE_MODEL_JSON = os.path.join(MODELS_DIR, "als_consensus_k20_params.json")


@st.cache_data
def load_image_base64(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def build_theme_css(bg_b64: str) -> str:
    bg_mime = "image/jpeg" if NEURO_BG_PATH.lower().endswith((".jpg", ".jpeg")) else "image/png"
    if bg_b64:
        app_bg_css = (
            "background-color: #060b16;\n"
            "background-image:\n"
            "    radial-gradient(circle at 82% 14%, rgba(0, 180, 216, 0.14) 0%, rgba(6, 11, 22, 0.0) 42%),\n"
            "    linear-gradient(180deg, rgba(6, 11, 22, 0.88) 0%, rgba(6, 11, 22, 0.94) 55%, rgba(5, 9, 18, 0.98) 100%),\n"
            f"    url('data:{bg_mime};base64,{bg_b64}');\n"
            "background-size: cover;\n"
            "background-position: right top;\n"
            "background-attachment: fixed;\n"
            "background-repeat: no-repeat;"
        )
        hero_bg_css = (
            "background-color: #081226;\n"
            "background-image:\n"
            "    linear-gradient(100deg, rgba(6, 11, 22, 0.95) 0%, rgba(10, 24, 48, 0.84) 54%, rgba(8, 28, 52, 0.34) 100%),\n"
            "    radial-gradient(circle at 85% 30%, rgba(56, 189, 248, 0.18) 0%, rgba(6, 11, 22, 0.0) 55%),\n"
            f"    url('data:{bg_mime};base64,{bg_b64}');\n"
            "background-size: cover;\n"
            "background-position: right center;\n"
            "background-repeat: no-repeat;"
        )
    else:
        app_bg_css = (
            "background: radial-gradient(circle at top right, #0f213d 0%, #09111f 48%, #060b16 100%);"
        )
        hero_bg_css = (
            "background: linear-gradient(135deg, rgba(16, 38, 72, 0.94) 0%, rgba(8, 17, 34, 0.98) 100%);"
        )

    return f"""
<style>
@keyframes fadeInUp {{
    from {{ opacity: 0; transform: translateY(14px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes pulseGlow {{
    0%   {{ box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.72); }}
    70%  {{ box-shadow: 0 0 0 7px rgba(56, 189, 248, 0.0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.0); }}
}}
.stApp {{
    {app_bg_css}
    color: #e6eef8;
}}
header[data-testid="stHeader"] {{
    background: rgba(6, 11, 22, 0.55);
    backdrop-filter: blur(8px);
}}
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, rgba(9, 17, 33, 0.97) 0%, rgba(6, 11, 22, 0.99) 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.18);
}}
.axis-hero {{
    {hero_bg_css}
    border: 1px solid rgba(56, 189, 248, 0.34);
    border-radius: 18px;
    padding: 32px 34px 28px 34px;
    margin-bottom: 16px;
    box-shadow: 0 18px 44px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(186, 230, 253, 0.14);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    animation: fadeInUp 0.55s ease-out both;
}}
.axis-status-pill, a.axis-status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 9px;
    background: rgba(6, 24, 46, 0.82);
    border: 1px solid rgba(56, 189, 248, 0.45);
    border-radius: 999px;
    padding: 5px 14px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #bae6fd !important;
    text-decoration: none !important;
    margin-bottom: 14px;
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.16);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
    cursor: pointer;
}}
a.axis-status-pill:hover {{
    transform: translateY(-1px);
    background: rgba(8, 34, 64, 0.92);
    border-color: rgba(56, 189, 248, 0.82);
    color: #e0f2fe !important;
    box-shadow: 0 0 24px rgba(56, 189, 248, 0.34);
}}
div[data-testid="stExpander"] {{
    background: rgba(11, 22, 42, 0.74);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 14px;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    margin-top: 20px;
    overflow: hidden;
}}
div[data-testid="stExpander"] summary {{
    font-weight: 600;
    color: #e0f2fe;
}}
.axis-pulse-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #38bdf8;
    animation: pulseGlow 2.1s ease-out infinite;
    display: inline-block;
}}
.axis-hero-title {{
    font-size: 2.28rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 0 0 10px 0;
    line-height: 1.15;
    letter-spacing: -0.02em;
    text-shadow: 0 2px 18px rgba(0, 0, 0, 0.45);
}}
.axis-hero-sub {{
    font-size: 1.02rem;
    color: #cbd5e1;
    margin: 0 0 22px 0;
    max-width: 760px;
    line-height: 1.55;
}}
.axis-kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
}}
.axis-kpi {{
    background: rgba(10, 22, 44, 0.68);
    border: 1px solid rgba(56, 189, 248, 0.24);
    border-radius: 13px;
    padding: 14px 16px;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    animation: fadeInUp 0.6s ease-out both;
}}
.axis-kpi:nth-child(2) {{ animation-delay: 0.07s; }}
.axis-kpi:nth-child(3) {{ animation-delay: 0.14s; }}
.axis-kpi:nth-child(4) {{ animation-delay: 0.21s; }}
.axis-kpi:hover {{
    transform: translateY(-3px);
    border-color: rgba(56, 189, 248, 0.68);
    box-shadow: 0 10px 24px rgba(0, 180, 216, 0.18);
}}
.axis-kpi-val {{
    font-size: 1.48rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
    letter-spacing: -0.01em;
}}
.axis-kpi-label {{
    font-size: 0.78rem;
    font-weight: 600;
    color: #7dd3fc;
    margin-top: 4px;
    letter-spacing: 0.02em;
}}
.axis-kpi-sub {{
    font-size: 0.71rem;
    color: #94a3b8;
    margin-top: 2px;
}}
.axis-quickstart-header {{
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #38bdf8;
    margin: 4px 0 8px 2px;
}}
.axis-step-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
}}
.axis-step {{
    background: rgba(11, 22, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 13px;
    padding: 14px 16px;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    animation: fadeInUp 0.65s ease-out both;
}}
.axis-step:hover {{
    transform: translateY(-3px);
    border-color: rgba(56, 189, 248, 0.55);
    box-shadow: 0 10px 22px rgba(0, 180, 216, 0.13);
}}
.axis-step-num {{
    display: inline-block;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.13);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 6px;
    padding: 2px 8px;
    margin-bottom: 7px;
}}
.axis-step h5 {{
    margin: 0 0 4px 0;
    font-size: 0.94rem;
    font-weight: 700;
    color: #f1f5f9;
}}
.axis-step p {{
    margin: 0;
    font-size: 0.82rem;
    color: #cbd5e1;
    line-height: 1.45;
}}
.axis-result-banner {{
    border-radius: 14px;
    padding: 18px 22px;
    margin: 12px 0 18px 0;
    border-left: 5px solid #38bdf8;
    background: rgba(15, 31, 56, 0.84);
    backdrop-filter: blur(10px);
    border-top: 1px solid rgba(148, 163, 184, 0.16);
    border-right: 1px solid rgba(148, 163, 184, 0.16);
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
}}
.axis-result-ox {{
    border-left-color: #f59e0b;
}}
.axis-card {{
    background: rgba(13, 24, 44, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}
.axis-card:hover {{
    transform: translateY(-3px);
    border-color: rgba(56, 189, 248, 0.5);
    box-shadow: 0 8px 22px rgba(0, 180, 216, 0.12);
}}
.axis-card h4 {{
    margin: 0 0 6px 0;
    color: #f1f5f9;
    font-size: 1.0rem;
}}
.axis-card p {{
    margin: 0;
    color: #cbd5e1;
    font-size: 0.9rem;
    line-height: 1.5;
}}
.axis-drug-tag {{
    display: inline-block;
    font-size: 0.74rem;
    padding: 2px 8px;
    border-radius: 6px;
    background: rgba(56, 189, 248, 0.16);
    color: #7dd3fc;
    margin-bottom: 6px;
    font-weight: 600;
}}
.axis-drug-tag-exp {{
    background: rgba(245, 158, 11, 0.16);
    color: #fcd34d;
}}
.axis-footer {{
    margin-top: 28px;
    padding: 18px 22px;
    border-radius: 14px;
    background: rgba(9, 18, 34, 0.82);
    border: 1px solid rgba(56, 189, 248, 0.22);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    font-size: 0.82rem;
    color: #cbd5e1;
}}
.axis-footer a {{
    color: #38bdf8;
    text-decoration: none;
    font-weight: 600;
}}
.axis-footer a:hover {{
    text-decoration: underline;
}}
.axis-footer-badge {{
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #fde68a;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.36);
    border-radius: 999px;
    padding: 4px 11px;
}}
.axis-privacy-badge {{
    background: rgba(6, 42, 40, 0.74);
    border: 1px solid rgba(20, 184, 166, 0.44);
    border-radius: 10px;
    padding: 9px 12px;
    font-size: 0.79rem;
    line-height: 1.42;
    color: #99f6e4;
    margin: 8px 0 10px 0;
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
}}
div[data-testid="stMetric"] {{
    background: rgba(13, 24, 45, 0.82);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 12px;
    padding: 14px 16px;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}}
div[data-testid="stMetric"]:hover {{
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.55);
    box-shadow: 0 8px 20px rgba(0, 180, 216, 0.12);
}}
div[data-testid="stMetricLabel"] {{
    color: #94a3b8 !important;
    font-size: 0.82rem !important;
}}
div[data-testid="stMetricValue"] {{
    color: #f8fafc !important;
}}
button[data-baseweb="tab"] {{
    background: rgba(13, 24, 45, 0.62) !important;
    border-radius: 10px 10px 0 0 !important;
    padding: 9px 16px !important;
    color: #cbd5e1 !important;
    font-weight: 500 !important;
    transition: background 0.18s ease, color 0.18s ease !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    background: rgba(56, 189, 248, 0.18) !important;
    color: #38bdf8 !important;
    border-bottom: 2px solid #38bdf8 !important;
}}
.stButton > button, .stDownloadButton > button {{
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(56, 189, 248, 0.22);
}}
@media (max-width: 900px) {{
    .axis-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .axis-step-grid {{ grid-template-columns: 1fr; }}
    .axis-hero-title {{ font-size: 1.7rem; }}
}}
</style>
"""


st.markdown(build_theme_css(load_image_base64(NEURO_BG_PATH)), unsafe_allow_html=True)

# Prefer the cross-platform consensus k=20 model if present, else fallback to v1 model
CONSENSUS_MODEL = os.path.join(OUT_DIR, "als_consensus_classifier_k20.pkl")
CONSENSUS_PANEL = os.path.join(OUT_DIR, "consensus_biomarker_panel_k20.csv")
FALLBACK_MODEL = os.path.join(OUT_DIR, "als_subtype_classifier.pkl")
FALLBACK_PANEL = os.path.join(OUT_DIR, "top20_biomarker_panel.csv")

DEFAULT_MODEL_PATH = CONSENSUS_MODEL if os.path.exists(CONSENSUS_MODEL) else FALLBACK_MODEL
DEFAULT_PANEL_CSV = CONSENSUS_PANEL if os.path.exists(CONSENSUS_PANEL) else FALLBACK_PANEL

GZ_PATH = os.path.join(BASE_DIR, "GSE234297_gene_raw_counts.txt.gz")
DRUGS_CSV = os.path.join(OUT_DIR, "TOP_REPURPOSED_DRUGS_SUMMARY.csv")
NB_DRUGS_CSV = os.path.join(OUT_DIR, "nb_glm_TOP_L1000_DRUGS_SUMMARY.csv")
PPI_CSV = os.path.join(OUT_DIR, "string_ppi_edges.csv")
PPI_IMG = os.path.join(OUT_DIR, "string_ppi_network.png")
BENCH_CSV = os.path.join(OUT_DIR, "consensus_panel_benchmark.csv")
POOLED_KM_IMG = os.path.join(OUT_DIR, "pooled_n397_survival_km.png")
POOLED_SUMMARY_CSV = os.path.join(OUT_DIR, "pooled_n397_summary_stats.csv")
POOLED_CSV = os.path.join(OUT_DIR, "pooled_n397_als_clinical_validation.csv")
KM_IMG = POOLED_KM_IMG if os.path.exists(POOLED_KM_IMG) else os.path.join(OUT_DIR, "clinical_anchoring_survival_km.png")
CELL_IMG = os.path.join(OUT_DIR, "celltype_confounding_check.png")
FIG1_IMG = os.path.join(FIG_DIR, "fig1_discovery_l1000.png")
FIG2_IMG = os.path.join(FIG_DIR, "fig2_pooled_n397_validation.png")
FIG3_IMG = os.path.join(FIG_DIR, "fig3_confounding_and_ppi.png")

SUBTYPE_META = {
    1: {
        "short": "ALS-SG / Interferon-Stress",
        "code": "Subtype 1 (ALS-SG)",
        "pathway": "Stress Granule Assembly (C9ORF72, TIA1, DDX3X; Adj. p = 2.32e-4) & Defense Response to Virus (Adj. p = 2.58e-6)",
        "drugs": [
            {
                "name": "Withaferin A",
                "stat": "log2(CPM) · Adj. p = 5.82e-8 · FDR < 0.05",
                "exploratory": False,
                "score": 477.55,
                "mechanism": "NF-kB inhibitor; induces autophagy and mitigates TDP-43 pathology in ALS/FTLD models.",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/33078279/",
            },
            {
                "name": "Celastrol",
                "stat": "log2(CPM) · Adj. p = 6.19e-4 · FDR < 0.05",
                "exploratory": False,
                "score": 153.45,
                "mechanism": "HSP70 activator; reduces glial neuroinflammation and extends survival in SOD1-G93A mice.",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/16909005/",
            },
        ],
        "nb_glm_drugs": [
            {
                "name": "AS-601245",
                "stat": "NB-GLM · Adj. p = 1.20e-3 · FDR < 0.05",
                "exploratory": False,
                "score": 205.76,
                "mechanism": "JNK pathway inhibitor (LJP005 MDAMB231 24H, 1.11 uM; 9-gene overlap incl. IFI44, IFIT1, EIF2AK2, OAS3).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=AS-601245+JNK+neuroinflammation",
            },
            {
                "name": "GW-843682X",
                "stat": "NB-GLM · Adj. p = 6.95e-3 · FDR < 0.05",
                "exploratory": False,
                "score": 263.21,
                "mechanism": "PLK1 inhibitor (LJP006 SKBR3 24H, 3.33 uM; 6-gene overlap incl. HERC5, IFIT1, IFI44L, FAS).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=GW-843682X+PLK1",
            },
            {
                "name": "BI-2536",
                "stat": "NB-GLM · Adj. p = 6.95e-3 · FDR < 0.05",
                "exploratory": False,
                "score": 179.20,
                "mechanism": "PLK1/BET-family inhibitor (LJP006 PC3 24H, 0.37 uM; 7-gene overlap incl. RSAD2, IFI44, IFIT1, PTGS2).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=BI-2536+PLK1+inflammation",
            },
            {
                "name": "HG-5-88-01",
                "stat": "NB-GLM · Adj. p = 9.32e-3 · FDR < 0.05",
                "exploratory": False,
                "score": 155.85,
                "mechanism": "Multi-kinase inhibitor (LJP006 MCF10A 3H, 0.04 uM; 7-gene overlap incl. RSAD2, IFI44, IFIT1, F2RL1).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=HG-5-88-01+LINCS",
            },
            {
                "name": "BMS-387032",
                "stat": "NB-GLM · Adj. p = 1.36e-2 · FDR < 0.05",
                "exploratory": False,
                "score": 132.18,
                "mechanism": "CDK2/7/9 inhibitor (LJP006 A549 24H, 0.12 uM; 7-gene overlap incl. IFI44, IFIT1, IFI44L, ARG1).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=BMS-387032+CDK9+neuroinflammation",
            },
        ],
    },
    0: {
        "short": "ALS-Ox / Vascular-Immune",
        "code": "Subtype 2 (ALS-Ox)",
        "pathway": "Hydrogen Peroxide Catabolic Process (HBM, HBA1, HBQ1; Adj. p = 2.26e-5) & Complement Activation (Adj. p = 0.051)",
        "drugs": [
            {
                "name": "PHA-767491",
                "stat": "log2(CPM) · Adj. p = 0.108 · Exploratory",
                "exploratory": True,
                "score": 932.21,
                "mechanism": "CDC7 kinase inhibitor; blocks pathological TDP-43 phosphorylation in ALS/FTD models.",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/33525757/",
            },
            {
                "name": "Docetaxel",
                "stat": "log2(CPM) · Adj. p = 0.108 · Exploratory",
                "exploratory": True,
                "score": 799.14,
                "mechanism": "Microtubule-stabilizing compound ranked via LINCS L1000 signature reversal.",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=docetaxel+ALS+microtubule",
            },
        ],
        "nb_glm_drugs": [
            {
                "name": "s1169",
                "stat": "NB-GLM · Adj. p = 0.0989 · Exploratory",
                "exploratory": True,
                "score": 371.76,
                "mechanism": "Exploratory L1000 hit (CPC014 VCAP 24H, 10.0 uM; 3-gene overlap: GP9, MYL9, PTPRF; 24 up-DEGs queried).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=LINCS+L1000+ALS",
            },
            {
                "name": "BI-2536",
                "stat": "NB-GLM · Adj. p = 0.0989 · Exploratory",
                "exploratory": True,
                "score": 364.99,
                "mechanism": "PLK1/BET-family inhibitor (LJP009 HA1E 24H, 10 uM; 3-gene overlap: TGFB1I1, MYL9, PTPRF).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=BI-2536+PLK1",
            },
            {
                "name": "BRD-A65327625",
                "stat": "NB-GLM · Adj. p = 0.0989 · Exploratory",
                "exploratory": True,
                "score": 1508.89,
                "mechanism": "Exploratory Broad L1000 compound (CPC018 A375 6H, 10.0 uM; 2-gene overlap: GP9, IGFBP2).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=BRD-A65327625",
            },
            {
                "name": "JAK3 inhibitor I",
                "stat": "NB-GLM · Adj. p = 0.0989 · Exploratory",
                "exploratory": True,
                "score": 235.71,
                "mechanism": "JAK3 kinase inhibitor (CPC001 HCC515 24H, 10.0 uM; 3-gene overlap: GP9, PTPRF, AP1M2).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=JAK3+inhibitor+neuroinflammation",
            },
            {
                "name": "Tyrphostin 47",
                "stat": "NB-GLM · Adj. p = 0.0989 · Exploratory",
                "exploratory": True,
                "score": 731.63,
                "mechanism": "Tyrosine kinase inhibitor (CPC017 HEPG2 6H, 10.0 uM; 2-gene overlap: GP9, PTPRF).",
                "pubmed": "https://pubmed.ncbi.nlm.nih.gov/?term=tyrphostin+47",
            },
        ],
    },
}


class _PortableSelectStep:
    def __init__(self, n_features: int):
        self._n = n_features

    def get_support(self) -> np.ndarray:
        return np.ones(self._n, dtype=bool)

    def transform(self, X):
        return X.values if hasattr(X, "values") else np.asarray(X, dtype=np.float64)


class _PortableScaleStep:
    def __init__(self, mean: np.ndarray, scale: np.ndarray):
        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.scale_ = np.where(np.asarray(scale, dtype=np.float64) == 0.0, 1.0, np.asarray(scale, dtype=np.float64))

    def transform(self, X):
        arr = X.values if hasattr(X, "values") else np.asarray(X, dtype=np.float64)
        return (arr - self.mean_) / self.scale_


class _PortableLogRegStep:
    def __init__(self, coef: np.ndarray, intercept: float, classes: np.ndarray):
        self.coef_ = np.asarray(coef, dtype=np.float64).reshape(1, -1)
        self.intercept_ = np.array([float(intercept)], dtype=np.float64)
        self.classes_ = np.asarray(classes, dtype=int)


class PortableLogisticPipeline:
    """Zero-pickle pure-NumPy inference wrapper matching sklearn Pipeline API."""

    def __init__(self, params: dict):
        sel_ids = [str(e) for e in params["selected_entrez_ids"]]
        self.named_steps = {
            "select": _PortableSelectStep(len(sel_ids)),
            "scale": _PortableScaleStep(params["scaler_mean"], params["scaler_scale"]),
            "clf": _PortableLogRegStep(params["coef"], params["intercept"], params["classes"]),
        }

    def predict_proba(self, X) -> np.ndarray:
        X_sel = self.named_steps["select"].transform(X)
        X_z = self.named_steps["scale"].transform(X_sel)
        clf = self.named_steps["clf"]
        logits = np.clip(X_z @ clf.coef_[0] + clf.intercept_[0], -500.0, 500.0)
        p1 = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@st.cache_resource
def load_default_model(model_path: str):
    # Prefer portable JSON parameters for default consensus model (zero pickle version drift)
    if os.path.exists(PORTABLE_MODEL_JSON) and "consensus" in os.path.basename(model_path):
        try:
            with open(PORTABLE_MODEL_JSON, "r") as f:
                params = json.load(f)
            return PortableLogisticPipeline(params), [str(c) for c in params["selected_entrez_ids"]]
        except Exception:
            pass
    with open(model_path, "rb") as f:
        saved = pickle.load(f)
    return saved["pipeline"], [str(c) for c in saved["gene_columns"]]


@st.cache_data
def load_default_panel(panel_path: str):
    df = pd.read_csv(panel_path)
    df["Entrez_ID"] = df["Entrez_ID"].astype(str).str.strip()
    df["Gene_Symbol"] = df["Gene_Symbol"].astype(str).str.strip()
    return df


@st.cache_data
def load_cohort_reference(gene_cols: tuple):
    if not os.path.exists(GZ_PATH):
        return pd.DataFrame()
    with gzip.open(GZ_PATH, "rt") as f:
        df = pd.read_csv(f, sep=None, engine="python", index_col=0)
    case_cols = [c for c in df.columns if "case" in c.lower() or "als" in c.lower()]
    df = df[case_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    df.index = df.index.astype(str)
    cpm = df.div(df.sum(axis=0), axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)
    return log_cpm.reindex(list(gene_cols), fill_value=0).T


@st.cache_data
def load_demo_qc_matrix(panel_pairs: tuple) -> pd.DataFrame:
    """Return GSE234297 sALS log2(CPM+1) matrix (HGNC symbols x samples) incl. 6 erythroid QC markers."""
    if not os.path.exists(GZ_PATH):
        return pd.DataFrame()
    with gzip.open(GZ_PATH, "rt") as f:
        df = pd.read_csv(f, sep=None, engine="python", index_col=0)
    case_cols = [c for c in df.columns if "case" in c.lower() or "als" in c.lower()]
    df = df[case_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df.index = df.index.astype(str).str.strip()
    cpm = df.div(df.sum(axis=0).replace(0.0, 1.0), axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0)

    eid_to_sym = {str(eid).strip(): str(sym).strip().upper() for eid, sym in panel_pairs}
    for eid in ("3039", "3040", "3043", "3042", "212", "2993"):
        eid_to_sym.setdefault(eid, ENTREZ_TO_HGNC[eid])

    present_eids = [eid for eid in eid_to_sym if eid in log_cpm.index]
    sub = log_cpm.loc[present_eids].copy()
    sub.index = pd.Index([eid_to_sym[eid] for eid in present_eids], name="Gene_Symbol")
    return sub.groupby(level=0).mean()


def extract_active_panel_from_model(pipe, gene_cols: list, panel_df: pd.DataFrame) -> pd.DataFrame:
    if hasattr(pipe, "named_steps") and "select" in pipe.named_steps:
        mask = pipe.named_steps["select"].get_support()
        selected_ids = [str(g) for g, keep in zip(gene_cols, mask) if keep]
    else:
        selected_ids = panel_df["Entrez_ID"].tolist()

    sym_lookup = dict(zip(panel_df["Entrez_ID"], panel_df["Gene_Symbol"])) if not panel_df.empty else {}
    coefs = None
    if hasattr(pipe, "named_steps") and "clf" in pipe.named_steps and hasattr(pipe.named_steps["clf"], "coef_"):
        coefs = pipe.named_steps["clf"].coef_[0]

    rows = []
    for idx, eid in enumerate(selected_ids):
        w = float(coefs[idx]) if (coefs is not None and idx < len(coefs)) else 0.0
        rows.append(
            {
                "Entrez_ID": eid,
                "Gene_Symbol": sym_lookup.get(eid, eid),
                "Model_Weight": round(w, 6),
                "Direction": "Higher in ALS-SG" if w >= 0 else "Higher in ALS-Ox",
            }
        )
    return pd.DataFrame(rows)


def compute_gene_attributions(pipe, row_df: pd.DataFrame, active_panel: pd.DataFrame) -> pd.DataFrame:
    if not (hasattr(pipe, "named_steps") and {"select", "scale", "clf"}.issubset(pipe.named_steps.keys())):
        return pd.DataFrame()
    X_sel = pipe.named_steps["select"].transform(row_df)
    X_scl = pipe.named_steps["scale"].transform(X_sel)[0]
    coefs = pipe.named_steps["clf"].coef_[0]
    contribs = X_scl * coefs

    df_attr = pd.DataFrame(
        {
            "Gene_Symbol": active_panel["Gene_Symbol"].values[: len(contribs)],
            "Entrez_ID": active_panel["Entrez_ID"].values[: len(contribs)],
            "Contribution": contribs,
        }
    )
    return df_attr.sort_values("Contribution", key=abs, ascending=False)


def build_template_csv(active_panel: pd.DataFrame, ref_df: pd.DataFrame) -> bytes:
    vals = []
    for eid in active_panel["Entrez_ID"]:
        if not ref_df.empty and eid in ref_df.columns:
            vals.append(round(float(ref_df[eid].median()), 3))
        else:
            vals.append(5.0)
    tpl = pd.DataFrame(
        {
            "Gene_Symbol": active_panel["Gene_Symbol"],
            "Entrez_ID": active_panel["Entrez_ID"],
            "Log2_CPM_Expression": vals,
        }
    )
    return tpl.to_csv(index=False).encode("utf-8")


def build_research_report_md(sample_label: str, pred: int, conf: float, matched: int, total_n: int, attr_df: pd.DataFrame) -> bytes:
    info = SUBTYPE_META[pred]
    lines = [
        "# Team AXIS — Research Stratification & Drug-Matching Report",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- **Sample ID:** {sample_label}",
        f"- **Predicted Subtype:** {info['short']} ({info['code']})",
        f"- **Model Confidence:** {conf:.1%}",
        f"- **Biomarker Panel Coverage:** {matched} / {total_n} genes",
        f"- **Core Pathway:** {info['pathway']}",
        "",
        "## Matched Repurposed Drug Candidates (LINCS L1000)",
    ]
    for d in info["drugs"]:
        lines.append(f"- **{d['name']}** ({d['stat']}, Combined Score: {d['score']}) — {d['mechanism']} ([PubMed]({d['pubmed']}))")
    if not attr_df.empty:
        lines.append("\n## Top Biomarker Drivers for This Sample")
        for _, r in attr_df.head(8).iterrows():
            direction = "toward ALS-SG" if r["Contribution"] >= 0 else "toward ALS-Ox"
            lines.append(f"- `{r['Gene_Symbol']}` (Entrez {r['Entrez_ID']}): `{r['Contribution']:+.3f}` ({direction})")
    lines.append("\n---\n*Disclaimer: Research Use Only (RUO). Not validated for clinical diagnosis or prescribing.*")
    return "\n".join(lines).encode("utf-8")


def render_drug_cards(drugs: list):
    for d in drugs:
        tag_cls = "axis-drug-tag axis-drug-tag-exp" if d["exploratory"] else "axis-drug-tag"
        st.markdown(
            f"""
            <div class="axis-card">
                <span class="{tag_cls}">{d['stat']} · Score {d['score']}</span>
                <h4>{d['name']}</h4>
                <p>{d['mechanism']} <a href="{d['pubmed']}" target="_blank" style="color:#38bdf8; text-decoration:none; font-weight:600;">PubMed ↗</a></p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_single_report(sample_label: str, pred: int, conf: float, matched: int, total_n: int, attr_df: pd.DataFrame):
    info = SUBTYPE_META[pred]
    banner_cls = "axis-result-banner" if pred == 1 else "axis-result-banner axis-result-ox"
    accent_hex = "#38bdf8" if pred == 1 else "#f59e0b"

    st.markdown(
        f"""
        <div class="{banner_cls}">
            <div style="font-size:0.76rem; letter-spacing:0.12em; text-transform:uppercase; color:{accent_hex}; font-weight:600;">
                Stratification Output · {sample_label}
            </div>
            <div style="font-size:1.45rem; font-weight:700; color:#f8fafc; margin-top:4px;">
                {info['short']} <span style="font-size:0.95rem; font-weight:500; color:#94a3b8;">({info['code']})</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    coverage_ratio = matched / max(total_n, 1)
    if coverage_ratio < 0.80:
        st.warning(
            f"QC Alert: Only {matched}/{total_n} panel biomarkers ({coverage_ratio:.0%}) matched. "
            "Verify Whole-Blood tissue type (non-PBMC) and Log2(CPM+1) normalization."
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Subtype", info["short"].split(" / ")[0], info["code"])
    c2.metric("Model Confidence", f"{conf:.1%}")
    c3.metric("Active Panel Coverage", f"{matched} / {total_n} genes")
    st.progress(min(max(conf, 0.0), 1.0))

    st.write("")
    left, right = st.columns([1.05, 1.0])
    with left:
        st.markdown("#### Enriched Biological Pathway")
        st.markdown(f'<div class="axis-card"><p>{info["pathway"]}</p></div>', unsafe_allow_html=True)
        st.markdown("#### Matched LINCS L1000 Compounds")
        render_drug_cards(info["drugs"])

    with right:
        st.markdown("#### Explainable ML: Top Biomarker Drivers")
        if not attr_df.empty:
            top_k = attr_df.head(10).iloc[::-1]
            fig, ax = plt.subplots(figsize=(6.2, 4.1), dpi=140)
            fig.patch.set_facecolor("#0f192d")
            ax.set_facecolor("#0f192d")
            colors = ["#38bdf8" if v >= 0 else "#f59e0b" for v in top_k["Contribution"]]
            ax.barh(top_k["Gene_Symbol"], top_k["Contribution"], color=colors, height=0.68)
            ax.axvline(0, color="#64748b", lw=1.0, linestyle="--")
            ax.set_xlabel("Weighted Attribution  (← ALS-Ox  |  ALS-SG →)", color="#cbd5e1", fontsize=9.5)
            ax.set_title("Per-Sample Gene Contributions", color="#f8fafc", fontsize=11, pad=10)
            ax.tick_params(colors="#cbd5e1", labelsize=9)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            for spine in ["left", "bottom"]:
                ax.spines[spine].set_color("#334155")
            ax.grid(axis="x", color="#1e293b", linestyle=":", linewidth=0.8)
            ax.set_axisbelow(True)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    prob_sg_val = conf if pred == 1 else (1.0 - conf)
    single_res_df = pd.DataFrame(
        {
            "Sample_ID": [sample_label],
            "Predicted_Subtype": ["ALS-SG" if pred == 1 else "ALS-Ox"],
            "Prob_ALS_SG": [round(prob_sg_val, 4)],
        }
    )
    pdf_bytes = generate_ruo_pdf_report(
        single_res_df,
        cohort_name=f"Single-Sample Analysis: {sample_label}",
        gene_coverage_pct=coverage_ratio * 100.0,
        top_drivers=attr_df if not attr_df.empty else None,
    )
    report_bytes = build_research_report_md(sample_label, pred, conf, matched, total_n, attr_df)
    dl_pdf, dl_md = st.columns([1.25, 1.0])
    with dl_pdf:
        st.download_button(
            "📄 Download Executive RUO Report (PDF)",
            data=pdf_bytes,
            file_name=f"AXIS_RUO_Report_{sample_label.replace(' ', '_')}.pdf",
            mime="application/pdf",
            type="primary",
        )
    with dl_md:
        st.download_button(
            "⬇ Download Research Report (.md)",
            data=report_bytes,
            file_name=f"AXIS_Report_{sample_label.replace(' ', '_')}.md",
            mime="text/markdown",
        )


def render_privacy_badge():
    st.markdown(
        """
<div class="axis-privacy-badge">
🔒 <b>Zero-Retention Mode:</b> Uploaded cohorts are processed strictly in ephemeral RAM and never written to disk or logged.
</div>
""",
        unsafe_allow_html=True,
    )


def render_qc_status_bar(qc: dict, key_prefix: str = "qc"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Gene Coverage",
        f"{qc['coverage_pct']:.1f}%",
        f"{qc['matched_count']}/{qc['total_panel_genes']} · {qc['coverage_status']}",
    )
    c2.metric(
        "Ensembl IDs Mapped",
        str(qc["ensembl_mapped_count"]),
        f"Entrez: {qc['entrez_mapped_count']} · Transposed: {'Yes' if qc['orientation_fixed'] else 'No'}",
    )
    c3.metric(
        "Normalization Applied",
        "log2(CPM+1)" if qc["raw_counts_normalized"] else "Pre-normalized",
        qc["normalization_method"],
    )
    tg_status = qc["tissue_guardrail_status"]
    tg_detail = (
        f"Erythroid med: {qc['erythroid_median_expr']:.2f}"
        if qc["erythroid_median_expr"] is not None
        else ("No QC markers" if tg_status == "NOT_ASSESSED" else "0/6 markers found")
    )
    c4.metric("Tissue Guardrail", tg_status, tg_detail)

    if qc["coverage_status"] == "BLOCKED":
        st.error(
            f"QC BLOCKED: Only {qc['matched_count']}/{qc['total_panel_genes']} consensus genes "
            f"({qc['coverage_pct']:.1f}%) matched (<50% threshold). Verify gene IDs before scoring."
        )
    elif qc["warnings"]:
        st.warning("QC Warnings detected — expand details below before interpreting results.")

    with st.expander("🔍 View Detailed Normalization & Tissue QC Report", expanded=False):
        st.markdown(
            f"- **Samples × Genes (after cleaning):** `{qc['n_samples']} × {qc['n_genes']}`\n"
            f"- **Matrix Orientation Auto-Transposed:** `{qc['orientation_fixed']}`\n"
            f"- **Ensembl / Entrez IDs Mapped Offline:** `{qc['ensembl_mapped_count']}` / `{qc['entrez_mapped_count']}`\n"
            f"- **Duplicate Symbols Collapsed (mean):** `{qc['duplicate_genes_collapsed']}`\n"
            f"- **Non-Numeric Columns Dropped / NaNs Imputed:** `{qc['non_numeric_cols_dropped']}` / `{qc['missing_values_imputed']}`\n"
            f"- **Normalization:** {qc['normalization_method']}\n"
            f"- **Erythroid Markers Detected:** `{', '.join(qc['erythroid_markers_found']) if qc['erythroid_markers_found'] else 'None'}`"
        )
        if qc["missing_genes"]:
            st.markdown(f"- **Missing Panel Genes ({len(qc['missing_genes'])}):** `{', '.join(qc['missing_genes'])}`")
        if qc["warnings"]:
            for w in qc["warnings"]:
                st.markdown(f"- **Warning:** {w}")
        else:
            st.markdown("- **Status:** All panel and tissue guardrails passed with zero warnings.")


def main():
    if not os.path.exists(DEFAULT_MODEL_PATH):
        st.error(f"Model file missing at {DEFAULT_MODEL_PATH}. Run 03 or 08 script first.")
        return

    pipe, gene_cols = load_default_model(DEFAULT_MODEL_PATH)
    panel_df = load_default_panel(DEFAULT_PANEL_CSV)
    model_tag = "Cross-Platform Consensus" if "consensus" in os.path.basename(DEFAULT_MODEL_PATH) else "Primary RNA-seq"

    with st.sidebar:
        st.markdown("### 🧬 Team AXIS Controls")
        render_privacy_badge()
        if st.button("🗑️ Purge Session Data", width="stretch", help="Immediately clear all uploaded matrices, predictions, and ephemeral session state."):
            st.session_state.clear()
            st.rerun()

        is_pro = render_sidebar_pro_gate()

        st.divider()
        st.caption(
            "Dynamic N-gene architecture: hot-swap a retrained `.pkl` and panel `.csv` "
            "(20 → 50 → 100+ genes) without changing any code."
        )
        custom_pkl = st.file_uploader("Hot-swap Classifier (.pkl)", type=["pkl"])
        custom_panel = st.file_uploader("Hot-swap Biomarker Panel (.csv)", type=["csv"])

        if custom_pkl is not None:
            try:
                loaded = pickle.load(custom_pkl)
                pipe = loaded["pipeline"]
                gene_cols = [str(c) for c in loaded["gene_columns"]]
                model_tag = "Custom Hot-Swap Model"
                st.success("Loaded custom classifier (.pkl)")
            except Exception as exc:
                st.error(f"Invalid .pkl model: {exc}")

        if custom_panel is not None:
            try:
                panel_df = pd.read_csv(custom_panel)
                panel_df["Entrez_ID"] = panel_df["Entrez_ID"].astype(str).str.strip()
                panel_df["Gene_Symbol"] = panel_df["Gene_Symbol"].astype(str).str.strip()
                st.success(f"Loaded custom panel ({len(panel_df)} genes)")
            except Exception as exc:
                st.error(f"Invalid panel CSV: {exc}")

        active_panel = extract_active_panel_from_model(pipe, gene_cols, panel_df)
        n_panel = len(active_panel)

        st.metric("Active Biomarker Panel", f"{n_panel} Genes", model_tag)
        st.markdown(
            """
            <div class="axis-card" style="margin-top:12px;">
                <h4>Validation Guardrails</h4>
                <p>
                <b>Scope:</b> Research & Drug Discovery (RUO)<br>
                <b>Train:</b> GSE234297 (N = 96 sALS)<br>
                <b>Pooled External:</b> N = 397 Dutch ALS<br>
                &nbsp;&nbsp;(GSE112676 N=233 + GSE112680 N=164)<br>
                <b>Tissue QC:</b> GSE115259 (N = 11 PBMCs)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
<div class="axis-hero">
<a class="axis-status-pill" href="https://zenodo.org/records/25750263" target="_blank" rel="noopener noreferrer">
<span class="axis-pulse-dot"></span>
<span>RUO PLATFORM &bull; POOLED N = 397 VALIDATED &bull; DOI: 10.5281/zenodo.25750263</span>
</a>
<div class="axis-hero-title">AXIS &mdash; Adaptive eXpression &amp; Intervention System</div>
<div class="axis-hero-sub">
Whole-blood {n_panel}-gene transcriptomic stratification separating bulbar-enriched <b>ALS-Ox</b> from spinal-enriched <b>ALS-SG</b> to inform targeted Phase II clinical-trial design and signature-reversal drug discovery (strictly Research Use Only).
</div>
<div class="axis-kpi-grid">
<div class="axis-kpi">
<div class="axis-kpi-val">N = 397</div>
<div class="axis-kpi-label">External Dutch Validation</div>
<div class="axis-kpi-sub">GSE112676 (233) + GSE112680 (164)</div>
</div>
<div class="axis-kpi">
<div class="axis-kpi-val">p = 2.58e-4</div>
<div class="axis-kpi-label">Site-of-Onset Anchoring</div>
<div class="axis-kpi-sub">&chi;&sup2; = 13.36 &middot; 44.7% vs. 26.3% Bulbar</div>
</div>
<div class="axis-kpi">
<div class="axis-kpi-val">0.9963</div>
<div class="axis-kpi-label">Cross-Platform CV AUC</div>
<div class="axis-kpi-sub">Consensus {n_panel}-Gene Panel (&plusmn;0.0074)</div>
</div>
<div class="axis-kpi">
<div class="axis-kpi-val">5</div>
<div class="axis-kpi-label">FDR-Sig. NB-GLM Hits</div>
<div class="axis-kpi-sub">ALS-SG L1000 Reversal (Adj. p &lt; 0.05)</div>
</div>
</div>
</div>
<div class="axis-quickstart-header">Quick Start &mdash; How to Use AXIS</div>
<div class="axis-step-grid">
<div class="axis-step">
<span class="axis-step-num">STEP 01</span>
<h5>Stratify a Sample or Cohort</h5>
<p>Score a reference <code>GSE234297</code> whole-blood profile or upload a {n_panel}-gene CSV in <b>Single-Sample Analysis</b>, or assign trial arms via <b>Batch Trial Stratification</b>.</p>
</div>
<div class="axis-step">
<span class="axis-step-num">STEP 02</span>
<h5>Inspect Drug Reversal &amp; PPI</h5>
<p>Compare FDR-significant NB-GLM and initial <code>log2(CPM)</code> <code>LINCS_L1000_Chem_Pert_down</code> hits alongside interactive <b>STRING-db</b> mechanistic bridges.</p>
</div>
<div class="axis-step">
<span class="axis-step-num">STEP 03</span>
<h5>Audit Preprint Validation</h5>
<p>Open <b>Validation &amp; {n_panel}-Gene Panel</b> to inspect all 3 publication figures, pooled <code>N = 397</code> survival/onset statistics, and cell-type residual AUC.</p>
</div>
</div>
""",
        unsafe_allow_html=True,
    )

    ref_df = load_cohort_reference(tuple(gene_cols))
    sym_to_entrez = {str(s).strip().upper(): str(e).strip() for s, e in zip(active_panel["Gene_Symbol"], active_panel["Entrez_ID"])}
    panel_symbols = active_panel["Gene_Symbol"].astype(str).tolist()

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        [
            "🔬 Single-Sample Analysis",
            "📊 Batch Trial Stratification",
            "💊 Drug Repurposing (L1000)",
            "🕸️ Mechanistic PPI (STRING-db)",
            f"🧬 Validation & {n_panel}-Gene Panel",
            "🧬 AXIS Universal (Any Disease)",
            "💼 AXIS Pro & Services",
        ]
    )

    with tab1:
        mode = st.radio(
            "Select Input Mode:",
            ["Upload External Sample CSV/TSV", "Inspect GSE234297 Reference Sample"],
            horizontal=True,
        )

        if mode == "Upload External Sample CSV/TSV":
            col_dl, col_up = st.columns([1, 2])
            with col_dl:
                st.markdown("#### 1. Template Format")
                st.caption(f"Auto-generated for the currently loaded {n_panel}-gene panel.")
                st.download_button(
                    f"⬇ Download {n_panel}-Gene Template (.csv)",
                    data=build_template_csv(active_panel, ref_df),
                    file_name=f"AXIS_{n_panel}gene_template.csv",
                    mime="text/csv",
                )
            with col_up:
                st.markdown("#### 2. Upload Sample Expression CSV / TSV")
                render_privacy_badge()
                uploaded = st.file_uploader(
                    "Accepts HGNC symbols, Ensembl IDs (with or without .version), or Entrez IDs; raw counts auto-normalized to log2(CPM+1).",
                    type=["csv", "tsv", "txt"],
                    key="single_csv",
                )

            if uploaded is not None:
                try:
                    raw_in = read_uploaded_expression_table(uploaded)
                    if "Log2_CPM_Expression" in raw_in.columns:
                        id_col = "Gene_Symbol" if "Gene_Symbol" in raw_in.columns else (
                            "Entrez_ID" if "Entrez_ID" in raw_in.columns else raw_in.columns[0]
                        )
                        tmp_df = pd.DataFrame(
                            {uploaded.name: pd.to_numeric(raw_in["Log2_CPM_Expression"], errors="coerce").values},
                            index=raw_in[id_col].astype(str).values,
                        )
                        norm_df, prep_rep = normalize_expression_matrix(tmp_df, panel_symbols)
                    else:
                        norm_df, prep_rep = normalize_expression_matrix(raw_in, panel_symbols)

                    qc = evaluate_tissue_and_panel_qc(norm_df, panel_symbols, prep_rep)
                    render_qc_status_bar(qc, key_prefix="single_qc")

                    if qc["coverage_status"] != "BLOCKED":
                        sample_col = norm_df.columns[0]
                        row_vec = pd.Series(0.0, index=gene_cols)
                        if not ref_df.empty:
                            for eid in active_panel["Entrez_ID"]:
                                if eid in ref_df.columns:
                                    row_vec[eid] = float(ref_df[eid].median())

                        matched = 0
                        for sym, val in norm_df[sample_col].items():
                            eid = sym_to_entrez.get(str(sym).upper())
                            if eid and eid in row_vec.index and np.isfinite(val):
                                row_vec[eid] = float(val)
                                matched += 1

                        row_df = pd.DataFrame([row_vec], columns=gene_cols)
                        pred = int(pipe.predict(row_df)[0])
                        prob_sg = float(pipe.predict_proba(row_df)[0, 1])
                        conf = prob_sg if pred == 1 else (1.0 - prob_sg)
                        attr_df = compute_gene_attributions(pipe, row_df, active_panel)
                        render_single_report(uploaded.name, pred, conf, matched, n_panel, attr_df)
                except Exception as exc:
                    st.error(f"Could not parse expression file in memory: {exc}")

        else:
            if ref_df.empty:
                st.warning("GSE234297_gene_raw_counts.txt.gz not found in project directory.")
            else:
                sample_list = ref_df.index.tolist()
                default_idx = next((i for i, s in enumerate(sample_list) if "case27" in s.lower()), 0)
                c_sel, c_btn = st.columns([2, 1])
                with c_sel:
                    chosen = st.selectbox("Select sALS Cohort Sample:", sample_list, index=default_idx)
                with c_btn:
                    st.write("")
                    st.write("")
                    run_clicked = st.button("Run Stratification & Attribution", type="primary")
                if run_clicked:
                    row_df = ref_df.loc[[chosen]]
                    pred = int(pipe.predict(row_df)[0])
                    prob_sg = float(pipe.predict_proba(row_df)[0, 1])
                    conf = prob_sg if pred == 1 else (1.0 - prob_sg)
                    attr_df = compute_gene_attributions(pipe, row_df, active_panel)
                    render_single_report(chosen, pred, conf, n_panel, n_panel, attr_df)

    with tab2:
        st.markdown(
            f"""
            <div class="axis-card">
                <h4>Clinical Trial Arm Stratification (Multi-Sample Matrix)</h4>
                <p>Upload a CSV/TSV matrix (genes-as-rows <i>or</i> samples-as-rows; supports HGNC symbols, Ensembl <code>ENSG...version</code>, or Entrez IDs). Raw RNA-seq counts are auto-normalized to <code>log2(CPM + 1)</code> in ephemeral RAM.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_privacy_badge()
        apply_z = st.checkbox(
            "Apply Cross-Platform Z-Score Alignment (recommended for external microarray / NextSeq cohorts)",
            value=True,
        )
        batch_file = st.file_uploader(
            "Upload Multi-Sample Cohort Matrix (.csv / .tsv / .txt)",
            type=["csv", "tsv", "txt"],
            key="batch_csv",
        )

        # Normalize uploaded matrix once (or fall back to GSE234297 demo cohort for instant QC exploration)
        active_qc_mat = None
        active_qc_summary = None
        active_qc_label = None
        upload_error = None

        if batch_file is not None:
            try:
                raw_mat = read_uploaded_expression_table(batch_file)
                active_qc_mat, prep_rep = normalize_expression_matrix(raw_mat, panel_symbols)
                active_qc_mat, batch_tier_info = apply_sample_tier_limit(
                    active_qc_mat,
                    is_pro=is_pro,
                    is_demo=False,
                )
                prep_rep["n_samples"] = int(active_qc_mat.shape[1])
                active_qc_summary = evaluate_tissue_and_panel_qc(active_qc_mat, panel_symbols, prep_rep)
                active_qc_label = f"Uploaded: {batch_file.name}"
                if batch_tier_info.get("truncated"):
                    render_tier_limit_banner(batch_tier_info)
            except Exception as exc:
                upload_error = str(exc)
        else:
            panel_pairs = tuple(zip(active_panel["Entrez_ID"].astype(str), active_panel["Gene_Symbol"].astype(str)))
            demo_mat = load_demo_qc_matrix(panel_pairs)
            if not demo_mat.empty:
                active_qc_mat = demo_mat
                active_qc_summary = evaluate_tissue_and_panel_qc(
                    demo_mat,
                    panel_symbols,
                    {
                        "orientation_fixed": False,
                        "ensembl_mapped_count": 0,
                        "entrez_mapped_count": int(demo_mat.shape[0]),
                        "duplicate_genes_collapsed": 0,
                        "non_numeric_cols_dropped": 0,
                        "missing_values_imputed": 0,
                        "raw_counts_normalized": True,
                        "normalization_method": "log2(CPM + 1) (GSE234297 demo)",
                        "n_samples": int(demo_mat.shape[1]),
                        "n_genes": int(demo_mat.shape[0]),
                    },
                )
                active_qc_label = "GSE234297 Discovery Cohort (N=96 sALS Demo)"

        strat_tab, qc_tab, xai_tab = st.tabs(
            ["🎯 Trial Stratification & Reports", "📈 Cohort QC & Diagnostics", "🧠 Explainable AI (XAI)"]
        )

        xai_input_df = None
        xai_preds_df = None

        with strat_tab:
            if upload_error is not None:
                st.error(f"Could not parse cohort matrix in memory: {upload_error}")
            elif batch_file is not None and active_qc_mat is not None and active_qc_summary is not None:
                render_qc_status_bar(active_qc_summary, key_prefix="batch_qc")

                if active_qc_summary["coverage_status"] != "BLOCKED":
                    # Map normalized HGNC symbols -> model Entrez IDs
                    mat = active_qc_mat.copy()
                    mat.index = [sym_to_entrez.get(str(idx).upper(), str(idx)) for idx in mat.index]
                    mat = mat.groupby(mat.index).mean()

                    panel_eids = active_panel["Entrez_ID"].tolist()
                    matched_eids = [e for e in panel_eids if e in mat.index]

                    sub = mat.loc[matched_eids].apply(pd.to_numeric, errors="coerce").fillna(0)
                    if apply_z and not ref_df.empty and sub.shape[1] >= 3:
                        ext_mean = sub.mean(axis=1)
                        ext_std = sub.std(axis=1) + 1e-8
                        sub = sub.sub(ext_mean, axis=0).div(ext_std, axis=0)
                        for eid in sub.index:
                            if eid in ref_df.columns:
                                sub.loc[eid] = sub.loc[eid] * (ref_df[eid].std() + 1e-8) + ref_df[eid].mean()

                    X_batch = pd.DataFrame(0.0, index=sub.columns, columns=gene_cols)
                    if not ref_df.empty:
                        for eid in panel_eids:
                            if eid in ref_df.columns:
                                X_batch[eid] = float(ref_df[eid].median())
                    for eid in sub.index:
                        if eid in X_batch.columns:
                            X_batch[eid] = sub.loc[eid].values

                    preds = pipe.predict(X_batch)
                    probs = pipe.predict_proba(X_batch)[:, 1]
                    n_sg = int((preds == 1).sum())
                    n_ox = int((preds == 0).sum())

                    b1, b2, b3 = st.columns(3)
                    b1.metric("Total Samples Stratified", len(preds))
                    b2.metric("ALS-SG (Arm A: Withaferin A)", f"{n_sg} ({n_sg/len(preds):.1%})")
                    b3.metric("ALS-Ox (Arm B: Exploratory)", f"{n_ox} ({n_ox/len(preds):.1%})")

                    res_df = pd.DataFrame(
                        {
                            "Sample_ID": X_batch.index,
                            "Predicted_Subtype": ["ALS-SG / Interferon-Stress" if p == 1 else "ALS-Ox / Vascular-Immune" for p in preds],
                            "Prob_ALS_SG": np.round(probs, 4),
                            "Recommended_Trial_Arm": ["Arm A (Withaferin A / Celastrol)" if p == 1 else "Arm B (PHA-767491 Exploratory)" for p in preds],
                        }
                    )
                    xai_input_df = X_batch
                    xai_preds_df = res_df

                    st.dataframe(res_df, width="stretch")
                    batch_pdf_bytes = generate_ruo_pdf_report(
                        res_df,
                        cohort_name=f"Batch Matrix: {batch_file.name}",
                        gene_coverage_pct=active_qc_summary["coverage_pct"],
                        top_drivers=active_panel,
                    )
                    b_pdf_col, b_csv_col = st.columns([1.25, 1.0])
                    with b_pdf_col:
                        st.download_button(
                            "📄 Download Executive RUO Report (PDF)",
                            data=batch_pdf_bytes,
                            file_name="AXIS_Batch_Executive_RUO_Report.pdf",
                            mime="application/pdf",
                            type="primary",
                            key="batch_pdf_dl",
                        )
                    with b_csv_col:
                        st.download_button(
                            "⬇ Download Stratified Trial Assignments (.csv)",
                            data=res_df.to_csv(index=False).encode("utf-8"),
                            file_name="AXIS_Batch_Trial_Stratification.csv",
                            mime="text/csv",
                            key="batch_csv_dl",
                        )
            elif os.path.exists(POOLED_CSV):
                st.caption(
                    "No CSV uploaded yet — preview the branded 3-page Executive RUO PDF using the "
                    "validated pooled Dutch whole-blood ALS cohort (GSE112676 + GSE112680, N = 397)."
                )
                pooled_demo_df = pd.read_csv(POOLED_CSV)
                demo_pdf_bytes = generate_ruo_pdf_report(
                    pooled_demo_df,
                    cohort_name="Pooled Dutch ALS Validation (GSE112676 + GSE112680)",
                    gene_coverage_pct=100.0,
                    top_drivers=active_panel,
                )
                st.download_button(
                    "📄 Download Executive RUO Report (PDF) — Pooled N = 397 Demo",
                    data=demo_pdf_bytes,
                    file_name="AXIS_Pooled_N397_Executive_RUO_Report.pdf",
                    mime="application/pdf",
                    type="primary",
                    key="pooled_demo_pdf_dl",
                )

        with qc_tab:
            if upload_error is not None:
                st.error(f"Could not render QC diagnostics: {upload_error}")
            elif active_qc_mat is not None and active_qc_summary is not None:
                render_cohort_qc_dashboard(
                    active_qc_mat,
                    panel_symbols,
                    active_qc_summary,
                    cohort_label=active_qc_label or "Cohort",
                )
            else:
                st.info("Upload a cohort CSV/TSV matrix above to populate interactive QC diagnostics.")

        with xai_tab:
            if not (hasattr(pipe, "named_steps") and {"select", "scale", "clf"}.issubset(pipe.named_steps.keys())):
                st.warning("Active model does not expose select/scale/clf steps for exact linear XAI decomposition.")
            else:
                if xai_input_df is None and not ref_df.empty:
                    xai_input_df = ref_df
                    demo_probs = pipe.predict_proba(ref_df)[:, 1]
                    xai_preds_df = pd.DataFrame(
                        {
                            "Sample_ID": ref_df.index,
                            "Predicted_Subtype": ["ALS-SG" if p >= 0.5 else "ALS-Ox" for p in demo_probs],
                            "Prob_ALS_SG": np.round(demo_probs, 4),
                        }
                    )
                    st.caption("Showing XAI attributions for the **GSE234297 Discovery Cohort (N=96 sALS Demo)**. Upload a CSV/TSV matrix above to inspect your cohort.")

                if xai_input_df is not None and not xai_input_df.empty:
                    X_sel = pipe.named_steps["select"].transform(xai_input_df)
                    X_z = pipe.named_steps["scale"].transform(X_sel)
                    clf_step = pipe.named_steps["clf"]
                    feature_names = active_panel["Gene_Symbol"].astype(str).tolist()[: X_z.shape[1]]
                    zscore_df = pd.DataFrame(X_z, index=xai_input_df.index, columns=feature_names)
                    render_sample_xai_explorer(
                        zscore_df=zscore_df,
                        predictions_df=xai_preds_df,
                        model_coefs=clf_step.coef_[0],
                        intercept=float(clf_step.intercept_[0]),
                        feature_names=feature_names,
                        key_prefix="batch_xai",
                    )
                else:
                    st.info("Upload a cohort CSV/TSV matrix above to populate per-sample XAI attributions.")

    with tab3:
        drug_subtab, deg_subtab = st.tabs(
            ["💊 LINCS L1000 Drug Candidates", "🌋 NB-GLM Volcano & MA Explorer"]
        )

        with drug_subtab:
            st.markdown("#### Subtype-Matched LINCS L1000 Compound Rankings")
            st.markdown("##### NB-GLM Raw-Count Hits (DESeq2-Style Median-of-Ratios, `11_nb_glm_deg_l1000.py`)")
            nb_left, nb_right = st.columns(2)
            with nb_left:
                st.markdown("###### ALS-SG / Interferon-Stress (All Adj. p < 0.05)")
                render_drug_cards(SUBTYPE_META[1]["nb_glm_drugs"])
            with nb_right:
                st.markdown("###### ALS-Ox / Vascular-Immune (Exploratory · Adj. p = 0.0989)")
                render_drug_cards(SUBTYPE_META[0]["nb_glm_drugs"])

            st.markdown("##### Initial log2(CPM) Hits (`02_map_and_repurpose.py`)")
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("###### ALS-SG / Interferon-Stress (Validated FDR < 0.05)")
                render_drug_cards(SUBTYPE_META[1]["drugs"])
            with c_right:
                st.markdown("###### ALS-Ox / Vascular-Immune (Exploratory · Adj. p = 0.108)")
                render_drug_cards(SUBTYPE_META[0]["drugs"])

            if os.path.exists(NB_DRUGS_CSV):
                st.markdown("#### NB-GLM LINCS L1000 Perturbation Table")
                nb_df = pd.read_csv(NB_DRUGS_CSV)
                nb_filter = st.multiselect(
                    "Filter NB-GLM Hits by Subtype:",
                    options=nb_df["Subtype"].unique().tolist(),
                    default=nb_df["Subtype"].unique().tolist(),
                    key="nb_sub_filter",
                )
                st.dataframe(nb_df[nb_df["Subtype"].isin(nb_filter)], width="stretch")

            if os.path.exists(DRUGS_CSV):
                st.markdown("#### Initial log2(CPM) LINCS L1000 Perturbation Table")
                drugs_df = pd.read_csv(DRUGS_CSV)
                sub_filter = st.multiselect(
                    "Filter log2(CPM) Hits by Subtype:",
                    options=drugs_df["Subtype"].unique().tolist(),
                    default=drugs_df["Subtype"].unique().tolist(),
                    key="cpm_sub_filter",
                )
                st.dataframe(drugs_df[drugs_df["Subtype"].isin(sub_filter)], width="stretch")

        with deg_subtab:
            render_deg_explorer(key_prefix="tab3_deg")

    with tab4:
        st.markdown("#### STRING-db Mechanistic Bridges (Blood Panel ↔ ALS & Drug Targets)")
        col_img, col_tbl = st.columns([1.15, 1])
        with col_img:
            if os.path.exists(PPI_IMG):
                st.image(PPI_IMG, caption="Human Protein-Protein Interaction Network (STRING-db, score >= 0.400)")
            else:
                st.info("Run 06_string_ppi_network.py to render string_ppi_network.png here.")

        with col_tbl:
            if os.path.exists(PPI_CSV):
                ppi_df = pd.read_csv(PPI_CSV)
                min_score = st.slider("Minimum STRING Confidence Score", 0.40, 0.95, 0.40, 0.05)
                filt_ppi = ppi_df[ppi_df["Combined_Score"] >= min_score]
                st.dataframe(filt_ppi, width="stretch")

    with tab5:
        st.markdown("#### Publication-Grade Validation & Pooled Non-Circular Clinical Anchoring")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pooled Dutch ALS", "N = 397", "226 Ox (56.9%) / 171 SG (43.1%)")
        m2.metric("Site of Onset (Chi-Sq)", "p = 2.58e-4", "χ² = 13.36 · 44.7% vs 26.3% Bulbar")
        m3.metric("KM Survival (Log-Rank)", "p = 0.244", "Null · Mort OR=1.33 (p=0.379) · Age p=0.891")
        m4.metric("Cell-Adjusted Residuals", "AUC = 0.795", "Independent of Cell Counts")

        st.write("")
        val_clin_tab, val_figs_tab = st.tabs(
            ["📊 Interactive Clinical Anchoring (N=397 + Custom CSV)", "🖼️ Preprint Figures & Panel"]
        )

        with val_clin_tab:
            render_clinical_anchoring_explorer(
                predictions_df=xai_preds_df,
                key_prefix="tab5_clin",
            )

        with val_figs_tab:
            st.markdown("#### Preprint Figures (300 DPI)")
            if os.path.exists(FIG1_IMG):
                st.image(
                    FIG1_IMG,
                    caption=(
                        "Figure 1. GSE234297 discovery PCA (PC1 64.1% variance, PC2 4.7% variance; ALS-Ox n=57 vs. ALS-SG n=39) "
                        "and top 5 NB-GLM LINCS_L1000_Chem_Pert_down drug reversal hits for ALS-SG (all Adj. p < 0.05)."
                    ),
                    width="stretch",
                )
            if os.path.exists(FIG2_IMG):
                st.image(
                    FIG2_IMG,
                    caption=(
                        "Figure 2. Pooled external clinical anchoring in Dutch whole-blood ALS (GSE112676 N=233 + GSE112680 N=164; N=397): "
                        "Site of Onset χ² = 13.36, p = 2.58e-4; Age at Onset p = 0.891; honest null KM Log-Rank p = 0.244 (med 2.44 vs. 2.50 yr) "
                        "and Mortality (censored=0) Fisher OR = 1.33, p = 0.379."
                    ),
                    width="stretch",
                )
            if os.path.exists(FIG3_IMG):
                st.image(
                    FIG3_IMG,
                    caption=(
                        "Figure 3. Blood cell-type confounding check (Cell Counts 0.8825 ± 0.0426 vs. Cell-Type-Adjusted 20-Gene Residuals "
                        "0.7945 ± 0.1170 vs. Full 20-Gene Panel 1.000) and top 8 verified STRING-db PPI bridges (score >= 0.400)."
                    ),
                    width="stretch",
                )

            if not (os.path.exists(FIG2_IMG) and os.path.exists(FIG3_IMG)):
                v_left, v_right = st.columns(2)
                with v_left:
                    if os.path.exists(KM_IMG):
                        st.image(
                            KM_IMG,
                            caption=(
                                "Pooled External Clinical Anchoring (GSE112676 N=233 + GSE112680 N=164; N=397 confirmed ALS): "
                                "ALS-Ox med 2.44 yr vs. ALS-SG med 2.50 yr (Mantel-Haenszel Log-Rank p = 0.244, honest null)."
                            ),
                        )
                with v_right:
                    if os.path.exists(CELL_IMG):
                        st.image(
                            CELL_IMG,
                            caption="Blood Cell-Type Confounding Check: Cell Counts (0.8825 ± 0.0426) vs. Residual 20-Gene Signal (0.7945 ± 0.1170) vs. Full Panel (1.000)",
                        )

            if os.path.exists(POOLED_SUMMARY_CSV):
                st.markdown("#### Pooled N = 397 External Clinical Validation Summary")
                st.dataframe(pd.read_csv(POOLED_SUMMARY_CSV), width="stretch")

            if os.path.exists(BENCH_CSV):
                st.markdown("#### Cross-Platform Consensus Panel Benchmark (k = 10, 20, 30, 50)")
                st.dataframe(pd.read_csv(BENCH_CSV), width="stretch")

            st.markdown(f"#### Active {n_panel}-Gene Biomarker Panel")
            st.dataframe(
                active_panel.sort_values("Model_Weight", key=abs, ascending=False),
                width="stretch",
            )

    with tab6:
        render_universal_subtyping_tab()

    with tab7:
        render_pricing_and_services_tab()

    with st.expander("📄 Cite AXIS Preprint (DOI: 10.5281/zenodo.25750263)", expanded=False):
        st.caption("Use the built-in copy button in the top-right corner of each citation block.")
        apa_tab, bib_tab = st.tabs(["APA", "BibTeX"])
        with apa_tab:
            st.code(
                "Sharma, K. (2026). AXIS: Cross-Platform Blood Transcriptomic Stratification, "
                "External Clinical Anchoring, and Subtype-Matched Drug Repurposing in Sporadic "
                "Amyotrophic Lateral Sclerosis. Zenodo. https://doi.org/10.5281/zenodo.25750263",
                language="text",
            )
        with bib_tab:
            st.code(
                """@misc{sharma_2026_axis_als,
  author       = {Sharma, Keshav},
  title        = {{AXIS: Cross-Platform Blood Transcriptomic Stratification, External Clinical Anchoring, and Subtype-Matched Drug Repurposing in Sporadic Amyotrophic Lateral Sclerosis}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25750263},
  url          = {https://doi.org/10.5281/zenodo.25750263}
}""",
                language="bibtex",
            )
        st.link_button("Read Published Preprint on Zenodo", "https://zenodo.org/records/25750263")

    st.markdown(
        """
<div class="axis-footer">
<div>
<b>Keshav Sharma</b> &middot; Team AXIS (Adaptive eXpression &amp; Intervention System)<br>
Zenodo DOI: <a href="https://doi.org/10.5281/zenodo.25750263" target="_blank" rel="noopener noreferrer">10.5281/zenodo.25750263</a> &nbsp;|&nbsp;
ORCID: <a href="https://orcid.org/0009-0009-8578-5444" target="_blank" rel="noopener noreferrer">0009-0009-8578-5444</a> &nbsp;|&nbsp;
GitHub: <a href="https://github.com/ks9460296-cpu/AXIS-Precision-ALS" target="_blank" rel="noopener noreferrer">ks9460296-cpu/AXIS-Precision-ALS</a> &nbsp;|&nbsp;
<a href="mailto:ks9460296@gmail.com">ks9460296@gmail.com</a>
</div>
<div class="axis-footer-badge">Strict Research Use Only (RUO)</div>
</div>
""",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()