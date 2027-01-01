"""
Team AXIS — Executive RUO PDF Report Generator (Pure Python: reportlab + matplotlib)
Generates a branded 3-page Letter PDF strictly in memory (io.BytesIO) for reliable
deployment on Streamlit Community Cloud with zero system binary dependencies.

Strictly Research Use Only (RUO).
"""

import io
import os
from datetime import datetime, timezone
from typing import Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Brand Palette
NAVY_HEX = "#1B365D"
CYAN_HEX = "#0077B6"
CYAN_LIGHT_HEX = "#38BDF8"
SLATE_BG_HEX = "#F4F7FA"
BORDER_HEX = "#CBD5E1"
TEXT_DARK_HEX = "#0F172A"
TEXT_MUTED_HEX = "#475569"

NAVY = colors.HexColor(NAVY_HEX)
CYAN = colors.HexColor(CYAN_HEX)
SLATE_BG = colors.HexColor(SLATE_BG_HEX)
BORDER_CLR = colors.HexColor(BORDER_HEX)
TEXT_DARK = colors.HexColor(TEXT_DARK_HEX)
TEXT_MUTED = colors.HexColor(TEXT_MUTED_HEX)
AMBER_BG = colors.HexColor("#FEF3C7")
AMBER_BORDER = colors.HexColor("#D97706")
AMBER_TEXT = colors.HexColor("#92400E")
PASS_BG = colors.HexColor("#E6F7F4")
PASS_BORDER = colors.HexColor("#0D9488")
PASS_TEXT = colors.HexColor("#0F766E")

DOI_STR = "10.5281/zenodo.25750263"
DOI_URL = f"https://doi.org/{DOI_STR}"
ORCID_STR = "0009-0009-8578-5444"
CONTACT_EMAIL = "ks9460296@gmail.com"
GITHUB_REPO = "ks9460296-cpu/AXIS-Precision-ALS"

# Verified top-10 cross-platform consensus k=20 panel biomarkers (from consensus_biomarker_panel_k20.csv)
DEFAULT_TOP10_DRIVERS: Tuple[Tuple[str, float], ...] = (
    ("PNISR", 0.8225),
    ("IQGAP2", 0.7254),
    ("UBL3", 0.6599),
    ("ABHD3", 0.6342),
    ("AVL9", 0.6151),
    ("RNF19A", 0.5503),
    ("FAM120A", 0.5292),
    ("SAMD9", 0.4888),
    ("IPO8", 0.4760),
    ("SCAF11", 0.4545),
)

# Verified NB-GLM LINCS_L1000_Chem_Pert_down candidates (from 11_nb_glm_deg_l1000.py)
VERIFIED_L1000_ROWS = [
    ("ALS-SG", "AS-601245", "MDAMB231 24H, 1.11 uM", "205.76", "1.20e-03", "FDR < 0.05"),
    ("ALS-SG", "GW-843682X", "SKBR3 24H, 3.33 uM", "263.21", "6.95e-03", "FDR < 0.05"),
    ("ALS-SG", "BI-2536", "PC3 24H, 0.37 uM", "179.20", "6.95e-03", "FDR < 0.05"),
    ("ALS-SG", "HG-5-88-01", "MCF10A 3H, 0.04 uM", "155.85", "9.32e-03", "FDR < 0.05"),
    ("ALS-SG", "BMS-387032", "A549 24H, 0.12 uM", "132.18", "1.36e-02", "FDR < 0.05"),
    ("ALS-Ox", "s1169", "VCAP 24H, 10.0 uM", "371.76", "0.0989", "Exploratory"),
    ("ALS-Ox", "BI-2536", "HA1E 24H, 10.0 uM", "364.99", "0.0989", "Exploratory"),
    ("ALS-Ox", "BRD-A65327625", "A375 6H, 10.0 uM", "1508.89", "0.0989", "Exploratory"),
    ("ALS-Ox", "JAK3 inhibitor I", "HCC515 24H, 10.0 uM", "235.71", "0.0989", "Exploratory"),
    ("ALS-Ox", "Tyrphostin 47", "HEPG2 6H, 10.0 uM", "731.63", "0.0989", "Exploratory"),
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL_CSV_DEFAULT = os.path.join(BASE_DIR, "als_ideathon_outputs", "consensus_biomarker_panel_k20.csv")


class _NumberedCanvas(canvas.Canvas):
    """Two-pass ReportLab canvas rendering running headers and exact 'Page X of Y' footers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(num_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int):
        page_w, page_h = self._pagesize
        margin_x = 0.52 * inch

        self.saveState()
        # Subtle running header on pages 2+
        if self._pageNumber > 1:
            self.setStrokeColor(BORDER_CLR)
            self.setLineWidth(0.6)
            self.line(margin_x, page_h - 0.43 * inch, page_w - margin_x, page_h - 0.43 * inch)
            self.setFont("Helvetica-Bold", 7.5)
            self.setFillColor(NAVY)
            self.drawString(margin_x, page_h - 0.38 * inch, "AXIS — Precision Transcriptomic Stratification Report")
            self.setFont("Helvetica", 7.5)
            self.setFillColor(TEXT_MUTED)
            self.drawRightString(page_w - margin_x, page_h - 0.38 * inch, "Research Use Only (RUO)")

        # Running footer on every page
        self.setStrokeColor(BORDER_CLR)
        self.setLineWidth(0.6)
        self.line(margin_x, 0.48 * inch, page_w - margin_x, 0.48 * inch)
        self.setFont("Helvetica", 7.5)
        self.setFillColor(TEXT_MUTED)
        self.drawString(
            margin_x,
            0.32 * inch,
            f"Team AXIS  \u2022  Research Use Only  \u2022  DOI: {DOI_STR}",
        )
        self.drawRightString(
            page_w - margin_x,
            0.32 * inch,
            f"Page {self._pageNumber} of {total_pages}",
        )
        self.restoreState()


def _normalize_results_df(results_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize prediction columns regardless of upstream caller format."""
    if results_df is None or len(results_df) == 0:
        raise ValueError("results_df must contain at least one stratified sample row.")

    df = results_df.copy()
    # Sample ID column
    sample_col = next(
        (c for c in df.columns if c.lower() in {"sample_id", "sample", "id", "gsm"}),
        None,
    )
    sample_ids = df[sample_col].astype(str).tolist() if sample_col else [f"Sample_{i+1}" for i in range(len(df))]

    # Predicted Subtype normalization -> 'ALS-SG' or 'ALS-Ox'
    sub_col = next(
        (c for c in df.columns if "subtype" in c.lower() or "pred" in c.lower()),
        None,
    )
    if sub_col is not None:
        raw_subs = df[sub_col].astype(str).str.strip().tolist()
        std_subs = [
            "ALS-SG" if ("sg" in s.lower() or "subtype-1" in s.lower() or s == "1") else "ALS-Ox"
            for s in raw_subs
        ]
    else:
        std_subs = None

    # Probability normalization
    sg_prob_col = next(
        (c for c in df.columns if "sg" in c.lower() and "prob" in c.lower()),
        None,
    )
    ox_prob_col = next(
        (c for c in df.columns if "ox" in c.lower() and "prob" in c.lower()),
        None,
    )
    if sg_prob_col is not None:
        prob_sg = np.clip(pd.to_numeric(df[sg_prob_col], errors="coerce").fillna(0.5).values, 0.0, 1.0)
        prob_ox = 1.0 - prob_sg
    elif ox_prob_col is not None:
        prob_ox = np.clip(pd.to_numeric(df[ox_prob_col], errors="coerce").fillna(0.5).values, 0.0, 1.0)
        prob_sg = 1.0 - prob_ox
    else:
        if std_subs is None:
            raise ValueError("results_df must contain a subtype or probability column.")
        prob_sg = np.array([0.90 if s == "ALS-SG" else 0.10 for s in std_subs], dtype=float)
        prob_ox = 1.0 - prob_sg

    if std_subs is None:
        std_subs = ["ALS-SG" if p >= 0.5 else "ALS-Ox" for p in prob_sg]

    conf = np.where(np.array(std_subs) == "ALS-SG", prob_sg, prob_ox)
    tiers = [
        "High (\u226580%)" if c >= 0.80 else ("Moderate (65\u201379%)" if c >= 0.65 else "Borderline (<65%)")
        for c in conf
    ]

    return pd.DataFrame(
        {
            "Sample_ID": sample_ids,
            "Subtype": std_subs,
            "ALS_Ox_Prob": prob_ox,
            "ALS_SG_Prob": prob_sg,
            "Confidence": conf,
            "Confidence_Tier": tiers,
        }
    )


def _resolve_top_drivers(top_drivers: Optional[Union[pd.DataFrame, dict, Sequence]]) -> Tuple[list, list, str]:
    """Return (gene_symbols, weights, chart_subtitle) for the Panel B biomarker bar chart."""
    if isinstance(top_drivers, pd.DataFrame) and not top_drivers.empty:
        sym_col = next((c for c in top_drivers.columns if "symbol" in c.lower() or "gene" in c.lower()), None)
        val_col = next((c for c in top_drivers.columns if "contrib" in c.lower() or "weight" in c.lower()), None)
        if sym_col and val_col:
            d = top_drivers[[sym_col, val_col]].dropna().copy()
            d[val_col] = pd.to_numeric(d[val_col], errors="coerce").fillna(0.0)
            d = d.reindex(d[val_col].abs().sort_values(ascending=False).index).head(10)
            title = "Top Sample Biomarker Attributions" if "contrib" in val_col.lower() else "Top Consensus Panel Biomarkers"
            return d[sym_col].astype(str).tolist(), d[val_col].astype(float).tolist(), title
    elif isinstance(top_drivers, dict) and len(top_drivers) > 0:
        items = sorted(top_drivers.items(), key=lambda kv: abs(float(kv[1])), reverse=True)[:10]
        return [str(k) for k, _ in items], [float(v) for _, v in items], "Top Contributing Biomarkers"
    elif isinstance(top_drivers, (list, tuple)) and len(top_drivers) > 0:
        items = sorted(top_drivers, key=lambda kv: abs(float(kv[1])), reverse=True)[:10]
        return [str(k) for k, _ in items], [float(v) for _, v in items], "Top Contributing Biomarkers"

    # Load verified consensus k=20 panel CSV if present; else use verified constant fallback
    if os.path.exists(PANEL_CSV_DEFAULT):
        pdf_panel = pd.read_csv(PANEL_CSV_DEFAULT)
        if {"Gene_Symbol", "Model_Weight"}.issubset(pdf_panel.columns):
            pdf_panel = pdf_panel.sort_values("Model_Weight", key=abs, ascending=False).head(10)
            return (
                pdf_panel["Gene_Symbol"].astype(str).tolist(),
                pdf_panel["Model_Weight"].astype(float).tolist(),
                "Top 10 Consensus Panel Biomarkers (k=20)",
            )
    return (
        [g for g, _ in DEFAULT_TOP10_DRIVERS],
        [w for _, w in DEFAULT_TOP10_DRIVERS],
        "Top 10 Consensus Panel Biomarkers (k=20)",
    )


def _render_page2_figure_png(norm_df: pd.DataFrame, top_drivers) -> io.BytesIO:
    """Create crisp 2-panel 200-DPI stratification & biomarker chart entirely in memory."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.45, 2.48), dpi=200,
        gridspec_kw={"width_ratios": [1.05, 1.05]},
    )
    fig.patch.set_facecolor("white")

    # Panel A: Subtype distribution & confidence histogram
    ox_conf = norm_df.loc[norm_df["Subtype"] == "ALS-Ox", "Confidence"].values * 100.0
    sg_conf = norm_df.loc[norm_df["Subtype"] == "ALS-SG", "Confidence"].values * 100.0
    bins = np.linspace(50, 100, 11)

    if len(ox_conf) > 0:
        ax1.hist(
            ox_conf, bins=bins, color=NAVY_HEX, alpha=0.84,
            edgecolor="white", linewidth=0.6,
            label=f"ALS-Ox (n={len(ox_conf)})",
        )
    if len(sg_conf) > 0:
        ax1.hist(
            sg_conf, bins=bins, color=CYAN_HEX, alpha=0.78,
            edgecolor="white", linewidth=0.6,
            label=f"ALS-SG (n={len(sg_conf)})",
        )
    ax1.axvline(80.0, color="#D97706", linestyle="--", linewidth=1.0, label="High Conf. (80%)")
    ax1.set_xlim(48, 102)
    ax1.set_xlabel("Assigned Subtype Confidence (%)", fontsize=8.0, fontweight="bold", color=TEXT_DARK_HEX)
    ax1.set_ylabel("Sample Count", fontsize=8.0, fontweight="bold", color=TEXT_DARK_HEX)
    ax1.set_title("A. Subtype Distribution & Confidence", fontsize=9.0, fontweight="bold", color=NAVY_HEX, pad=7)
    ax1.tick_params(labelsize=7.2, colors=TEXT_DARK_HEX)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6, loc="upper left")

    # Panel B: Top contributing consensus panel biomarkers (or per-sample drivers)
    genes, weights, b_title = _resolve_top_drivers(top_drivers)
    genes_rev = genes[::-1]
    weights_rev = weights[::-1]
    y_pos = np.arange(len(genes_rev))
    bar_colors = [CYAN_HEX if w >= 0 else NAVY_HEX for w in weights_rev]
    ax2.barh(y_pos, weights_rev, color=bar_colors, height=0.66, edgecolor="white", linewidth=0.5)
    if min(weights_rev) < 0:
        ax2.axvline(0.0, color="#475569", linewidth=0.8, linestyle="--")
        ax2.set_xlabel("Weighted Attribution (\u2190 ALS-Ox | ALS-SG \u2192)", fontsize=7.5, fontweight="bold", color=TEXT_DARK_HEX)
        span = max(abs(min(weights_rev)), abs(max(weights_rev)), 0.1)
        ax2.set_xlim(min(weights_rev) - span * 0.25 if min(weights_rev) < 0 else 0, max(weights_rev) + span * 0.25)
    else:
        max_w = max(weights_rev) if weights_rev else 1.0
        ax2.set_xlim(0, max_w * 1.24)
        ax2.set_xlabel("Logistic Model Weight (Higher in ALS-SG)", fontsize=7.5, fontweight="bold", color=TEXT_DARK_HEX)
        for y, w in zip(y_pos, weights_rev):
            ax2.text(w + max_w * 0.025, y, f"{w:.3f}", va="center", ha="left", fontsize=6.3, color=TEXT_DARK_HEX)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(genes_rev, fontsize=7.2, fontweight="bold", color=TEXT_DARK_HEX)
    ax2.set_title(f"B. {b_title}", fontsize=9.0, fontweight="bold", color=NAVY_HEX, pad=7)
    ax2.tick_params(axis="x", labelsize=7.0, colors=TEXT_DARK_HEX)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.6)
    ax2.set_axisbelow(True)

    plt.tight_layout(w_pad=2.1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_styles():
    base = getSampleStyleSheet()
    return {
        "banner_kicker": ParagraphStyle(
            "banner_kicker",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            textColor=colors.HexColor("#7DD3FC"),
            leading=10,
            spaceAfter=3,
        ),
        "banner_title": ParagraphStyle(
            "banner_title",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=17.5,
            textColor=colors.white,
            leading=21,
            spaceAfter=3,
        ),
        "banner_sub": ParagraphStyle(
            "banner_sub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.0,
            textColor=colors.HexColor("#E2E8F0"),
            leading=12,
        ),
        "section": ParagraphStyle(
            "section",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            textColor=NAVY,
            leading=15,
            spaceBefore=11,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.6,
            textColor=TEXT_DARK,
            leading=12.4,
            spaceAfter=4,
        ),
        "muted": ParagraphStyle(
            "muted",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=7.6,
            textColor=TEXT_MUTED,
            leading=10.5,
            spaceAfter=4,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=15.0,
            textColor=NAVY,
            leading=18,
            alignment=TA_CENTER,
        ),
        "kpi_lbl": ParagraphStyle(
            "kpi_lbl",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.6,
            textColor=CYAN,
            leading=10,
            alignment=TA_CENTER,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.0,
            textColor=TEXT_MUTED,
            leading=9.5,
            alignment=TA_CENTER,
        ),
        "cite_mono": ParagraphStyle(
            "cite_mono",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=7.2,
            textColor=TEXT_DARK,
            leading=10.0,
        ),
        "cell": ParagraphStyle(
            "cell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.8,
            textColor=TEXT_DARK,
            leading=10,
        ),
        "cell_bold": ParagraphStyle(
            "cell_bold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.8,
            textColor=NAVY,
            leading=10,
        ),
        "cell_hdr": ParagraphStyle(
            "cell_hdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.8,
            textColor=colors.white,
            leading=10,
        ),
    }


def _section_header(title: str, styles: dict, content_w: float) -> Table:
    tbl = Table([[Paragraph(title, styles["section"])]], colWidths=[content_w])
    tbl.setStyle(
        TableStyle([
            ("LINEBELOW", (0, 0), (-1, -1), 1.4, CYAN),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    return tbl


def generate_ruo_pdf_report(
    results_df: pd.DataFrame,
    cohort_name: str = "Uploaded Cohort",
    gene_coverage_pct: float = 100.0,
    top_drivers: Optional[Union[pd.DataFrame, dict, Sequence]] = None,
) -> bytes:
    """
    Generate a branded 3-page Executive RUO PDF report in memory.

    Args:
        results_df: DataFrame of sample predictions (must contain subtype and/or probability columns).
        cohort_name: Label displayed on the Executive Summary banner and metadata table.
        gene_coverage_pct: Percentage (0-100) of active consensus panel genes matched in input data.
        top_drivers: Optional DataFrame/dict/list of top contributing biomarkers for Page 2 Panel B.

    Returns:
        Raw PDF bytes (starting with b'%PDF').
    """
    norm_df = _normalize_results_df(results_df)
    n_total = len(norm_df)
    n_ox = int((norm_df["Subtype"] == "ALS-Ox").sum())
    n_sg = int((norm_df["Subtype"] == "ALS-SG").sum())
    pct_ox = 100.0 * n_ox / n_total
    pct_sg = 100.0 * n_sg / n_total
    mean_conf_pct = float(norm_df["Confidence"].mean() * 100.0)
    high_conf_n = int((norm_df["Confidence"] >= 0.80).sum())
    coverage = float(np.clip(gene_coverage_pct, 0.0, 100.0))
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # QC guardrail checks
    qc_warnings = []
    if coverage < 80.0:
        qc_warnings.append(
            f"<b>Low Gene Panel Coverage ({coverage:.1f}%):</b> Fewer than 80% of consensus "
            "biomarkers matched. Missing transcripts were imputed from GSE234297 reference medians; "
            "verify gene identifiers (HGNC / Entrez) and whole-blood normalization."
        )
    if n_total >= 5 and pct_sg > 90.0:
        qc_warnings.append(
            f"<b>Extreme ALS-SG Collapse ({pct_sg:.1f}% ALS-SG, {n_sg}/{n_total}):</b> "
            "More than 90% of samples collapsed to ALS-SG. This pattern indicates potential "
            "<b>PBMC or erythrocyte-depleted tissue mismatch</b> (whole-blood heme/oxygen-transport "
            "signals are absent in PBMCs) or severe cross-platform batch shift."
        )
    qc_passed = len(qc_warnings) == 0

    # Prepare document buffer & layout geometry
    pdf_buf = io.BytesIO()
    page_w, _ = letter
    margin_x = 0.52 * inch
    content_w = page_w - 2 * margin_x

    doc = SimpleDocTemplate(
        pdf_buf,
        pagesize=letter,
        leftMargin=margin_x,
        rightMargin=margin_x,
        topMargin=0.58 * inch,
        bottomMargin=0.62 * inch,
        title=f"AXIS Executive RUO Report — {cohort_name}",
        author="Keshav Sharma / Team AXIS",
        subject="Sporadic ALS Whole-Blood Transcriptomic Stratification (RUO)",
    )

    styles = _make_styles()
    story = []

    # =========================================================================
    # PAGE 1: EXECUTIVE SUMMARY
    # =========================================================================
    banner_left = [
        Paragraph("TEAM AXIS &bull; RESEARCH USE ONLY (RUO)", styles["banner_kicker"]),
        Paragraph("AXIS &mdash; Adaptive eXpression &amp; Intervention System", styles["banner_title"]),
        Paragraph(
            "Executive Whole-Blood Transcriptomic Stratification &amp; Drug-Repurposing Report",
            styles["banner_sub"],
        ),
    ]
    banner_right = [
        Paragraph(
            f"<b>ZENODO PREPRINT</b><br/>DOI: {DOI_STR}<br/>Consensus 20-Gene Panel",
            ParagraphStyle(
                "badge_r",
                fontName="Helvetica",
                fontSize=7.4,
                leading=10.5,
                textColor=colors.HexColor("#BAE6FD"),
                alignment=TA_RIGHT,
            ),
        )
    ]
    banner_tbl = Table([[banner_left, banner_right]], colWidths=[content_w * 0.72, content_w * 0.28])
    banner_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), NAVY),
            ("LINEBELOW", (0, 0), (-1, -1), 3.0, CYAN),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 14),
            ("RIGHTPADDING", (0, 0), (-1, -1), 14),
            ("TOPPADDING", (0, 0), (-1, -1), 11),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
        ])
    )
    story.append(banner_tbl)
    story.append(Spacer(1, 0.10 * inch))

    # Metadata summary table
    story.append(_section_header("1. Cohort Metadata &amp; Run Summary", styles, content_w))
    story.append(Spacer(1, 0.04 * inch))
    meta_rows = [
        [
            Paragraph("Cohort Name", styles["cell_bold"]),
            Paragraph(cohort_name, styles["cell"]),
            Paragraph("Generated (UTC)", styles["cell_bold"]),
            Paragraph(ts_utc, styles["cell"]),
        ],
        [
            Paragraph("Total Samples (N)", styles["cell_bold"]),
            Paragraph(f"{n_total}", styles["cell"]),
            Paragraph("Gene Panel Coverage", styles["cell_bold"]),
            Paragraph(f"{coverage:.1f}%", styles["cell"]),
        ],
        [
            Paragraph("Active Classifier", styles["cell_bold"]),
            Paragraph("Consensus k=20 Logistic Pipeline", styles["cell"]),
            Paragraph("Discovery Cohort", styles["cell_bold"]),
            Paragraph("GSE234297 (N = 96 sALS + 48 Ctrl)", styles["cell"]),
        ],
        [
            Paragraph("External Validation", styles["cell_bold"]),
            Paragraph("Pooled Dutch ALS (N = 397)", styles["cell"]),
            Paragraph("Governance Status", styles["cell_bold"]),
            Paragraph("Strict Research Use Only (RUO)", styles["cell"]),
        ],
    ]
    meta_tbl = Table(
        meta_rows,
        colWidths=[content_w * 0.21, content_w * 0.29, content_w * 0.21, content_w * 0.29],
    )
    meta_tbl.setStyle(
        TableStyle([
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, SLATE_BG]),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_CLR),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 4.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4.2),
        ])
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 0.10 * inch))

    # 4-card KPI strip
    kpi_data = [
        (
            f"{n_ox} ({pct_ox:.1f}%)",
            "ALS-Ox / Vascular-Immune",
            "Bulbar-enriched (44.7% in N=397)",
            NAVY,
        ),
        (
            f"{n_sg} ({pct_sg:.1f}%)",
            "ALS-SG / Interferon-Stress",
            "Spinal-enriched (73.7% in N=397)",
            CYAN,
        ),
        (
            f"{mean_conf_pct:.1f}%",
            "Mean Confidence",
            f"{high_conf_n}/{n_total} samples \u2265 80% tier",
            NAVY,
        ),
        (
            f"{coverage:.1f}%",
            "Panel Coverage",
            "Target threshold: \u2265 80% matched",
            PASS_BORDER if coverage >= 80.0 else AMBER_BORDER,
        ),
    ]
    kpi_cells = []
    for val, lbl, sub, accent in kpi_data:
        card = Table(
            [
                [Paragraph(val, styles["kpi_val"])],
                [Paragraph(lbl, styles["kpi_lbl"])],
                [Paragraph(sub, styles["kpi_sub"])],
            ],
            colWidths=[content_w / 4.0 - 7],
        )
        card.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), SLATE_BG),
                ("LINEABOVE", (0, 0), (-1, 0), 2.5, accent),
                ("BOX", (0, 0), (-1, -1), 0.6, BORDER_CLR),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 1),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 1),
                ("TOPPADDING", (0, 2), (-1, 2), 1),
                ("BOTTOMPADDING", (0, 2), (-1, 2), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ])
        )
        kpi_cells.append(card)
    kpi_row = Table([kpi_cells], colWidths=[content_w / 4.0] * 4)
    kpi_row.setStyle(
        TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ])
    )
    story.append(kpi_row)
    story.append(Spacer(1, 0.08 * inch))

    # Automatic QC Guardrail Box
    story.append(_section_header("2. Automated Quality-Control (QC) Guardrails", styles, content_w))
    story.append(Spacer(1, 0.04 * inch))
    if qc_passed:
        qc_note = (
            "<b>QC STATUS: PASS</b> &mdash; Biomarker coverage exceeds the 80% minimum threshold "
            f"({coverage:.1f}% matched). "
        )
        if n_total >= 5:
            qc_note += (
                f"Subtype balance ({pct_ox:.1f}% ALS-Ox / {pct_sg:.1f}% ALS-SG) shows no evidence of "
                "PBMC/erythrocyte-depleted tissue collapse (>90% ALS-SG)."
            )
        else:
            qc_note += (
                f"Small-sample run (N = {n_total}); cohort-level balance guardrail (>90% ALS-SG collapse "
                "check) activates automatically for cohorts with N \u2265 5 samples."
            )
        qc_tbl = Table(
            [[Paragraph(qc_note, ParagraphStyle("qc_p", parent=styles["body"], textColor=PASS_TEXT, leading=11.6))]],
            colWidths=[content_w],
        )
        qc_tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), PASS_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 4.0, PASS_BORDER),
                ("BOX", (0, 0), (-1, -1), 0.7, PASS_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 11),
                ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ])
        )
    else:
        warn_html = "<b>QC STATUS: WARNING &mdash; REVIEW BEFORE DOWNSTREAM INTERPRETATION</b><br/>" + "<br/>".join(
            f"&bull; {w}" for w in qc_warnings
        )
        qc_tbl = Table(
            [[Paragraph(warn_html, ParagraphStyle("qc_w", parent=styles["body"], textColor=AMBER_TEXT, leading=11.2))]],
            colWidths=[content_w],
        )
        qc_tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 4.0, AMBER_BORDER),
                ("BOX", (0, 0), (-1, -1), 0.7, AMBER_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 11),
                ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ])
        )
    story.append(qc_tbl)
    story.append(Spacer(1, 0.08 * inch))

    # Validation Reference Table
    story.append(_section_header("3. Reference Benchmark &amp; External Validation Context", styles, content_w))
    story.append(Spacer(1, 0.04 * inch))
    ref_rows = [
        [
            Paragraph("Benchmark / Endpoint", styles["cell_hdr"]),
            Paragraph("Cohort", styles["cell_hdr"]),
            Paragraph("Verified Result", styles["cell_hdr"]),
            Paragraph("Statistical Test / Note", styles["cell_hdr"]),
        ],
        [
            Paragraph("Discovery PCA Separation", styles["cell_bold"]),
            Paragraph("GSE234297 (N = 96 sALS)", styles["cell"]),
            Paragraph("PC1: 64.1% | PC2: 4.7%", styles["cell"]),
            Paragraph("Top 2,000 variable genes, K-Means k=2", styles["cell"]),
        ],
        [
            Paragraph("Cross-Platform k=20 Panel", styles["cell_bold"]),
            Paragraph("GSE234297 \u2229 GSE112680", styles["cell"]),
            Paragraph("CV AUC = 0.9963 \u00b1 0.0074", styles["cell"]),
            Paragraph("5-fold stratified CV; hold-out AUC 1.000", styles["cell"]),
        ],
        [
            Paragraph("Pooled Subtype Proportions", styles["cell_bold"]),
            Paragraph("Dutch Whole-Blood (N = 397)", styles["cell"]),
            Paragraph("226 ALS-Ox (56.9%) / 171 ALS-SG (43.1%)", styles["cell"]),
            Paragraph("GSE112676 (233) + GSE112680 (164)", styles["cell"]),
        ],
        [
            Paragraph("Site of Onset (Bulbar vs Spinal)", styles["cell_bold"]),
            Paragraph("Dutch Whole-Blood (N = 397)", styles["cell"]),
            Paragraph("44.7% vs. 26.3% Bulbar", styles["cell"]),
            Paragraph("Chi-Square \u03c7\u00b2 = 13.36, p = 2.58e-4", styles["cell"]),
        ],
        [
            Paragraph("Age at Onset", styles["cell_bold"]),
            Paragraph("Dutch Whole-Blood (N = 397)", styles["cell"]),
            Paragraph("63.49 vs. 64.06 yr (median)", styles["cell"]),
            Paragraph("Mann-Whitney U, p = 0.891 (null)", styles["cell"]),
        ],
        [
            Paragraph("Overall Survival / Mortality", styles["cell_bold"]),
            Paragraph("Dutch Whole-Blood (N = 397)", styles["cell"]),
            Paragraph("KM med 2.44 vs. 2.50 yr | OR = 1.33", styles["cell"]),
            Paragraph("Log-Rank p = 0.244 | Fisher p = 0.379 (null)", styles["cell"]),
        ],
        [
            Paragraph("Cell-Type-Adjusted Residuals", styles["cell_bold"]),
            Paragraph("GSE234297 (4 lineages)", styles["cell"]),
            Paragraph("CV AUC = 0.7945 \u00b1 0.1170", styles["cell"]),
            Paragraph("Independent signal after lineage regression", styles["cell"]),
        ],
    ]
    ref_tbl = Table(
        ref_rows,
        colWidths=[content_w * 0.27, content_w * 0.22, content_w * 0.25, content_w * 0.26],
    )
    ref_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_BG]),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_CLR),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 3.8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
        ])
    )
    story.append(ref_tbl)
    story.append(Spacer(1, 0.08 * inch))
    story.append(
        Paragraph(
            "Interpretation Note: AXIS molecular subtypes capture orthogonal anatomical-onset biology "
            "(bulbar-enriched ALS-Ox vs. spinal-enriched ALS-SG) rather than baseline survival divergence "
            "under standard-of-care cohorts. Subtype stratification is intended exclusively to enrich "
            "targeted Phase II trial arms and guide preclinical mechanism-of-action research.",
            styles["body"],
        )
    )

    # =========================================================================
    # PAGE 2: VISUAL STRATIFICATION & SAMPLE TABLE
    # =========================================================================
    story.append(PageBreak())
    story.append(_section_header("4. Visual Stratification &amp; Biomarker Weights", styles, content_w))
    story.append(Spacer(1, 0.06 * inch))

    fig_buf = _render_page2_figure_png(norm_df, top_drivers)
    img_w = content_w
    img_h = img_w * (2.48 / 7.45)
    story.append(Image(fig_buf, width=img_w, height=img_h))
    story.append(
        Paragraph(
            "Figure: (A) Cohort subtype distribution and assigned prediction confidence histogram "
            "(dashed amber line denotes 80% high-confidence tier). (B) Top 10 consensus biomarker "
            "model weights (or per-sample weighted attributions when provided).",
            styles["muted"],
        )
    )
    story.append(Spacer(1, 0.04 * inch))

    # Sample-level predictions table (top 25 rows)
    story.append(_section_header("5. Sample-Level Stratification Predictions", styles, content_w))
    story.append(Spacer(1, 0.03 * inch))

    cell_compact = ParagraphStyle(
        "cell_compact",
        parent=styles["cell"],
        fontSize=7.1,
        leading=8.5,
    )
    max_rows = 25
    shown_df = norm_df.head(max_rows)
    samp_rows = [
        [
            Paragraph("Sample ID", styles["cell_hdr"]),
            Paragraph("Predicted Subtype", styles["cell_hdr"]),
            Paragraph("ALS-Ox Prob", styles["cell_hdr"]),
            Paragraph("ALS-SG Prob", styles["cell_hdr"]),
            Paragraph("Confidence Tier", styles["cell_hdr"]),
        ]
    ]
    for _, r in shown_df.iterrows():
        sub_color = CYAN_HEX if r["Subtype"] == "ALS-SG" else NAVY_HEX
        samp_rows.append([
            Paragraph(str(r["Sample_ID"])[:34], cell_compact),
            Paragraph(f"<font color='{sub_color}'><b>{r['Subtype']}</b></font>", cell_compact),
            Paragraph(f"{r['ALS_Ox_Prob']:.4f}", cell_compact),
            Paragraph(f"{r['ALS_SG_Prob']:.4f}", cell_compact),
            Paragraph(str(r["Confidence_Tier"]), cell_compact),
        ])

    samp_tbl = Table(
        samp_rows,
        colWidths=[content_w * 0.30, content_w * 0.18, content_w * 0.14, content_w * 0.14, content_w * 0.24],
        repeatRows=1,
    )
    samp_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_BG]),
            ("GRID", (0, 0), (-1, -1), 0.45, BORDER_CLR),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (2, 0), (3, -1), "CENTER"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ])
    )
    story.append(samp_tbl)

    if n_total > max_rows:
        story.append(Spacer(1, 0.06 * inch))
        story.append(
            Paragraph(
                f"Note: Table truncated to the first {max_rows} of {n_total} stratified samples for "
                "executive readability. Export the companion CSV from the AXIS Batch Trial Stratification "
                "tab for complete sample-level assignments.",
                styles["muted"],
            )
        )

    # =========================================================================
    # PAGE 3: SUBTYPE-MATCHED DRUG REPURPOSING & RUO GOVERNANCE
    # =========================================================================
    story.append(PageBreak())
    story.append(_section_header("6. Subtype-Matched LINCS L1000 Candidates (NB-GLM Pipeline)", styles, content_w))
    story.append(Spacer(1, 0.05 * inch))
    story.append(
        Paragraph(
            "Candidate perturbations were prioritized by Enrichr <b>LINCS_L1000_Chem_Pert_down</b> "
            "signature reversal using DESeq2-style median-of-ratios normalization and per-gene "
            "Negative Binomial GLMs (<i>11_nb_glm_deg_l1000.py</i>; top 3,500 variable genes per "
            "subtype vs. 48 controls, BH FDR &lt; 0.05). ALS-SG reflects 150 up-regulated query genes; "
            "ALS-Ox reflects 24 up-regulated query genes and is flagged <b>Exploratory</b>.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.06 * inch))

    drug_rows = [
        [
            Paragraph("Subtype", styles["cell_hdr"]),
            Paragraph("Compound", styles["cell_hdr"]),
            Paragraph("LINCS Context", styles["cell_hdr"]),
            Paragraph("Combined Score", styles["cell_hdr"]),
            Paragraph("Adj. P-value", styles["cell_hdr"]),
            Paragraph("Evidence Tier", styles["cell_hdr"]),
        ]
    ]
    for sub, name, ctx, score, adjp, tier in VERIFIED_L1000_ROWS:
        sub_clr = CYAN_HEX if sub == "ALS-SG" else NAVY_HEX
        tier_clr = "#0F766E" if "FDR" in tier else "#B45309"
        drug_rows.append([
            Paragraph(f"<font color='{sub_clr}'><b>{sub}</b></font>", styles["cell"]),
            Paragraph(f"<b>{name}</b>", styles["cell"]),
            Paragraph(ctx, styles["cell"]),
            Paragraph(score, styles["cell"]),
            Paragraph(adjp, styles["cell"]),
            Paragraph(f"<font color='{tier_clr}'><b>{tier}</b></font>", styles["cell"]),
        ])

    drug_tbl = Table(
        drug_rows,
        colWidths=[
            content_w * 0.11,
            content_w * 0.19,
            content_w * 0.25,
            content_w * 0.14,
            content_w * 0.13,
            content_w * 0.18,
        ],
    )
    drug_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, 5), [colors.white, SLATE_BG]),
            ("ROWBACKGROUNDS", (0, 6), (-1, 10), [colors.HexColor("#FFFBEB"), colors.HexColor("#FEF9E7")]),
            ("LINEABOVE", (0, 6), (-1, 6), 1.0, AMBER_BORDER),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER_CLR),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
        ])
    )
    story.append(drug_tbl)
    story.append(Spacer(1, 0.08 * inch))
    story.append(
        Paragraph(
            "<b>Complementary Initial log2(CPM) Hits (02_map_and_repurpose.py):</b> "
            "ALS-SG (FDR &lt; 0.05): <i>Withaferin A</i> (Score 477.55, Adj. p = 5.82e-08), "
            "<i>Celastrol</i> (Score 153.45, Adj. p = 6.19e-04). "
            "ALS-Ox (Exploratory): <i>PHA-767491</i> (Score 932.21, Adj. p = 0.108), "
            "<i>Docetaxel</i> (Score 799.14, Adj. p = 0.108).",
            styles["muted"],
        )
    )
    story.append(Spacer(1, 0.22 * inch))

    # Prominent Research Use Only Disclaimer
    story.append(_section_header("7. Research Use Only (RUO) Governance &amp; Disclaimer", styles, content_w))
    story.append(Spacer(1, 0.06 * inch))
    ruo_html = (
        "<b>STRICT RESEARCH USE ONLY (RUO) NOTICE</b><br/><br/>"
        "This report is generated by a computational bioinformatics prototype trained and validated "
        "on public transcriptomic repositories (NCBI GEO: GSE234297, GSE112676, GSE112680, GSE115259). "
        "All subtype assignments, confidence tiers, biomarker weights, and LINCS L1000 compound "
        "rankings are provided strictly for <b>preclinical research, target prioritization, and "
        "retrospective or exploratory Phase II clinical-trial stratification design</b>.<br/><br/>"
        "This software has <b>NOT</b> been cleared, approved, or certified by the FDA, EMA, CDSCO, "
        "or any regulatory authority for clinical diagnosis, prognosis, or treatment selection. "
        "Do not use these outputs to direct medical care or therapeutic prescribing."
    )
    ruo_tbl = Table(
        [[Paragraph(ruo_html, ParagraphStyle("ruo_txt", parent=styles["body"], textColor=AMBER_TEXT, leading=12.6))]],
        colWidths=[content_w],
    )
    ruo_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG),
            ("LINEBEFORE", (0, 0), (0, -1), 4.0, AMBER_BORDER),
            ("BOX", (0, 0), (-1, -1), 0.9, AMBER_BORDER),
            ("LEFTPADDING", (0, 0), (-1, -1), 13),
            ("RIGHTPADDING", (0, 0), (-1, -1), 13),
            ("TOPPADDING", (0, 0), (-1, -1), 11),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 11),
        ])
    )
    story.append(ruo_tbl)
    story.append(Spacer(1, 0.24 * inch))

    # Citation & Author Governance Card
    story.append(_section_header("8. Citation &amp; Author Contact", styles, content_w))
    story.append(Spacer(1, 0.06 * inch))
    cite_html = (
        "<b>Primary Preprint Reference (APA):</b><br/>"
        "Sharma, K. (2026). AXIS: Cross-Platform Blood Transcriptomic Stratification, External "
        "Clinical Anchoring, and Subtype-Matched Drug Repurposing in Sporadic Amyotrophic Lateral "
        f"Sclerosis. Zenodo. <font color='{CYAN_HEX}'>{DOI_URL}</font><br/><br/>"
        "<b>Author &amp; Repository:</b><br/>"
        f"Keshav Sharma &nbsp;|&nbsp; ORCID: {ORCID_STR} &nbsp;|&nbsp; "
        f"DOI: {DOI_STR} &nbsp;|&nbsp; {CONTACT_EMAIL}<br/>"
        f"GitHub: https://github.com/{GITHUB_REPO} &nbsp;|&nbsp; License: MIT"
    )
    cite_tbl = Table([[Paragraph(cite_html, styles["body"])]], colWidths=[content_w])
    cite_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), SLATE_BG),
            ("LINEBEFORE", (0, 0), (0, -1), 3.5, NAVY),
            ("BOX", (0, 0), (-1, -1), 0.7, BORDER_CLR),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ])
    )
    story.append(cite_tbl)

    # Build PDF with two-pass NumberedCanvas
    doc.build(story, canvasmaker=_NumberedCanvas)
    pdf_bytes = pdf_buf.getvalue()
    pdf_buf.close()
    return pdf_bytes
