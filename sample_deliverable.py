"""
Team AXIS — Sample Client Deliverable PDF Generator (Pure-Python reportlab)
Generates a publication-grade 5-page sample RUO bioinformatics deliverable
(`docs/AXIS_Sample_Client_Report.pdf`) embedding the repository's verified
300-DPI figures and real validation tables.

Strictly Research Use Only (RUO) — Clinical-Trial Stratification & Drug Discovery.
Zero patient/consumer wording.
"""

import io
import os
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")
DEFAULT_OUTPUT_PATH = os.path.join(BASE_DIR, "docs", "AXIS_Sample_Client_Report.pdf")

NAVY = colors.HexColor("#1B365D")
NAVY_DARK = colors.HexColor("#0F2342")
CYAN = colors.HexColor("#0077B6")
CYAN_LIGHT = colors.HexColor("#E0F2FE")
SLATE_BG = colors.HexColor("#F4F7FA")
SLATE_BORDER = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#1E293B")
TEXT_MUTED = colors.HexColor("#475569")
AMBER_BG = colors.HexColor("#FEF3C7")
AMBER_BORDER = colors.HexColor("#D97706")
AMBER_TEXT = colors.HexColor("#78350F")


class _NumberedCanvas(canvas.Canvas):
    """Two-pass canvas drawing running RUO header and Page X of Y footer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int):
        w, h = letter
        page_num = self._pageNumber
        self.saveState()

        # Subtle running header on pages 2+
        if page_num >= 2:
            self.setStrokeColor(CYAN)
            self.setLineWidth(1.0)
            self.line(0.75 * inch, h - 0.52 * inch, w - 0.75 * inch, h - 0.52 * inch)
            self.setFont("Helvetica-Bold", 7.2)
            self.setFillColor(NAVY)
            self.drawString(0.75 * inch, h - 0.45 * inch, "TEAM AXIS  •  SAMPLE CLIENT DELIVERABLE (RUO)")
            self.setFont("Helvetica", 7.2)
            self.setFillColor(TEXT_MUTED)
            self.drawRightString(w - 0.75 * inch, h - 0.45 * inch, "Sporadic ALS Benchmark  |  N = 96 Discovery + N = 397 Validation")

        # Running footer on every page
        self.setStrokeColor(SLATE_BORDER)
        self.setLineWidth(0.7)
        self.line(0.75 * inch, 0.54 * inch, w - 0.75 * inch, 0.54 * inch)
        self.setFont("Helvetica", 7.2)
        self.setFillColor(TEXT_MUTED)
        self.drawString(
            0.75 * inch,
            0.39 * inch,
            f"Page {page_num} of {total_pages}  •  Research Use Only  •  DOI: 10.5281/zenodo.25750263",
        )
        self.drawRightString(
            w - 0.75 * inch,
            0.39 * inch,
            "https://als-precision-router.streamlit.app",
        )
        self.restoreState()


def _styles():
    base = getSampleStyleSheet()
    return {
        "banner_kicker": ParagraphStyle(
            "BannerKicker",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.0,
            textColor=colors.HexColor("#7CE8FF"),
            leading=10,
            spaceAfter=4,
        ),
        "banner_title": ParagraphStyle(
            "BannerTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=19.5,
            textColor=colors.white,
            leading=23,
            alignment=0,
            spaceAfter=5,
        ),
        "banner_sub": ParagraphStyle(
            "BannerSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.6,
            textColor=colors.HexColor("#E2E8F0"),
            leading=13.5,
        ),
        "h1": ParagraphStyle(
            "SectionH1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14.0,
            textColor=NAVY,
            leading=17.5,
            spaceBefore=2,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "SectionH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.2,
            textColor=CYAN,
            leading=13.5,
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            textColor=TEXT_DARK,
            leading=12.6,
            spaceAfter=5,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=7.8,
            textColor=TEXT_MUTED,
            leading=10.6,
            spaceBefore=3,
            spaceAfter=8,
        ),
        "cell": ParagraphStyle(
            "Cell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.8,
            textColor=TEXT_DARK,
            leading=10.2,
        ),
        "cell_bold": ParagraphStyle(
            "CellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.8,
            textColor=NAVY,
            leading=10.2,
        ),
        "cell_hdr": ParagraphStyle(
            "CellHdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.9,
            textColor=colors.white,
            leading=10.2,
        ),
        "kpi_val": ParagraphStyle(
            "KpiVal",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=14.0,
            textColor=NAVY,
            leading=16.5,
            alignment=1,
        ),
        "kpi_lbl": ParagraphStyle(
            "KpiLbl",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.3,
            textColor=CYAN,
            leading=9.6,
            alignment=1,
        ),
        "kpi_sub": ParagraphStyle(
            "KpiSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=6.8,
            textColor=TEXT_MUTED,
            leading=8.8,
            alignment=1,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.3,
            textColor=TEXT_DARK,
            leading=12.0,
        ),
        "amber_callout": ParagraphStyle(
            "AmberCallout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            textColor=AMBER_TEXT,
            leading=11.8,
        ),
    }


def _styled_table(data, col_widths, st_map, pad_v=4.8, header_bg=NAVY):
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_BG]),
                ("GRID", (0, 0), (-1, -1), 0.45, SLATE_BORDER),
                ("LINEBELOW", (0, 0), (-1, 0), 1.2, CYAN),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), pad_v),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
            ]
        )
    )
    return tbl


def _embed_figure(rel_name: str, target_width_in: float = 6.95):
    fpath = os.path.join(FIG_DIR, rel_name)
    if not os.path.exists(fpath):
        return Paragraph(f"[Figure asset missing: {rel_name}]", _styles()["caption"])
    # Preserve exact native aspect ratio via reportlab Image reader
    from reportlab.lib.utils import ImageReader

    reader = ImageReader(fpath)
    iw, ih = reader.getSize()
    tw = target_width_in * inch
    th = tw * (ih / float(iw))
    img = RLImage(fpath, width=tw, height=th)
    img.hAlign = "CENTER"
    return img


def _callout_box(html_text: str, st_map, bg=CYAN_LIGHT, border=CYAN, is_amber=False, width=7.0 * inch):
    p = Paragraph(html_text, st_map["amber_callout"] if is_amber else st_map["callout"])
    box = Table([[p]], colWidths=[width])
    box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("BOX", (0, 0), (-1, -1), 0.6, border),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, border),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return box


def build_sample_client_report_pdf(output_path: Optional[str] = DEFAULT_OUTPUT_PATH) -> bytes:
    """
    Build the exact 5-page branded AXIS Sample Client Deliverable PDF in memory
    (and optionally write it to output_path). Returns the raw PDF bytes.
    """
    st_map = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.68 * inch,
        title="AXIS Translational Bioinformatics — Sample Client Deliverable (RUO)",
        author="Keshav Sharma | Team AXIS",
        subject="Research Use Only Transcriptomic Stratification & Drug Repurposing Deliverable",
    )
    story = []

    # =========================================================================
    # PAGE 1 — EXECUTIVE COVER & ENGAGEMENT SUMMARY
    # =========================================================================
    banner = Table(
        [
            [
                Paragraph(
                    "TEAM AXIS  •  RESEARCH USE ONLY (RUO)  •  SAMPLE DELIVERABLE",
                    st_map["banner_kicker"],
                )
            ],
            [
                Paragraph(
                    "AXIS Translational Bioinformatics<br/>Sample Client Deliverable",
                    st_map["banner_title"],
                )
            ],
            [
                Paragraph(
                    "Adaptive eXpression &amp; Intervention System — End-to-End Whole-Blood Transcriptomic "
                    "Stratification, External Clinical Anchoring, Confounding Audit &amp; Subtype-Matched "
                    "LINCS L1000 Drug Repurposing Report",
                    st_map["banner_sub"],
                )
            ],
        ],
        colWidths=[7.0 * inch],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY_DARK),
                ("LINEBELOW", (0, -1), (-1, -1), 3.5, CYAN),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (-1, 0), 11),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 11),
                ("TOPPADDING", (0, 1), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -2), 1),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 8))

    # Showcase Cohort Metadata Grid
    meta_rows = [
        [
            Paragraph("Showcase Benchmark Cohort", st_map["cell_bold"]),
            Paragraph("Sporadic ALS (sALS) — Whole-Blood Transcriptomics", st_map["cell"]),
            Paragraph("Document Type", st_map["cell_bold"]),
            Paragraph("Sample Client Report (RUO)", st_map["cell"]),
        ],
        [
            Paragraph("Discovery Cohort", st_map["cell_bold"]),
            Paragraph("GSE234297 (N = 96 sALS + 48 Controls; RNA-seq)", st_map["cell"]),
            Paragraph("Pooled Validation", st_map["cell_bold"]),
            Paragraph("N = 397 Dutch ALS (GSE112676 + GSE112680)", st_map["cell"]),
        ],
        [
            Paragraph("Published Preprint DOI", st_map["cell_bold"]),
            Paragraph("10.5281/zenodo.25750263", st_map["cell"]),
            Paragraph("Lead Author / ORCID", st_map["cell_bold"]),
            Paragraph("Keshav Sharma • 0009-0009-8578-5444", st_map["cell"]),
        ],
        [
            Paragraph("Tissue Guardrail Test", st_map["cell_bold"]),
            Paragraph("GSE115259 (PBMC Erythrocyte-Depletion QC)", st_map["cell"]),
            Paragraph("Service Platform", st_map["cell_bold"]),
            Paragraph("als-precision-router.streamlit.app", st_map["cell"]),
        ],
    ]
    meta_tbl = Table(meta_rows, colWidths=[1.55 * inch, 2.25 * inch, 1.35 * inch, 1.85 * inch])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), SLATE_BG),
                ("BACKGROUND", (2, 0), (2, -1), SLATE_BG),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3.6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 9))

    # 4-KPI Highlight Strip
    kpi_data = [
        [
            Paragraph("p = 2.58e-4", st_map["kpi_val"]),
            Paragraph("0.9963", st_map["kpi_val"]),
            Paragraph("5 Hits", st_map["kpi_val"]),
            Paragraph("0.7945", st_map["kpi_val"]),
        ],
        [
            Paragraph("SITE OF ONSET", st_map["kpi_lbl"]),
            Paragraph("CROSS-PLATFORM CV AUC", st_map["kpi_lbl"]),
            Paragraph("NB-GLM L1000 DRUG HITS", st_map["kpi_lbl"]),
            Paragraph("CELL-ADJUSTED RESIDUAL AUC", st_map["kpi_lbl"]),
        ],
        [
            Paragraph("Bulbar: 44.7% Ox vs 26.3% SG", st_map["kpi_sub"]),
            Paragraph("Frozen 20-gene panel", st_map["kpi_sub"]),
            Paragraph("ALS-SG (all FDR &lt; 0.05)", st_map["kpi_sub"]),
            Paragraph("± 0.1170 (independent signal)", st_map["kpi_sub"]),
        ],
    ]
    kpi_tbl = Table(kpi_data, colWidths=[1.75 * inch] * 4)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), CYAN_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.8, CYAN),
                ("LINEBEFORE", (1, 0), (-1, -1), 0.6, colors.HexColor("#7DD3FC")),
                ("LINEABOVE", (0, 0), (-1, 0), 2.5, NAVY),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
                ("TOPPADDING", (0, 1), (-1, 1), 1),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 1),
                ("TOPPADDING", (0, 2), (-1, 2), 1),
                ("BOTTOMPADDING", (0, 2), (-1, 2), 6),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 9))

    story.append(Paragraph("What Every Client Receives", st_map["h1"]))
    story.append(
        Paragraph(
            "This sample report demonstrates the exact analytical rigor, publication-grade visuals, and transparent "
            "statistical reporting delivered to academic labs, biotech translational teams, and CROs under the "
            "<b>AXIS Custom Cohort Report</b> and <b>AXIS Pro Private / CRO Pilot</b> tiers (Research Use Only).",
            st_map["body"],
        )
    )

    checklist_rows = [
        [
            Paragraph("#", st_map["cell_hdr"]),
            Paragraph("Deliverable Module", st_map["cell_hdr"]),
            Paragraph("Output Format", st_map["cell_hdr"]),
            Paragraph("Core Scientific Scope", st_map["cell_hdr"]),
        ],
        [Paragraph("1", st_map["cell_bold"]), Paragraph("Subtype Calls &amp; Confidence", st_map["cell_bold"]), Paragraph("CSV Table", st_map["cell"]), Paragraph("Per-sample cluster/subtype assignments, PCA coordinates, and confidence tiers.", st_map["cell"])],
        [Paragraph("2", st_map["cell_bold"]), Paragraph("NB-GLM / Welch Differential Expression", st_map["cell_bold"]), Paragraph("CSV + Volcano/MA", st_map["cell"]), Paragraph("DESeq2-style median-of-ratios NB-GLM (raw counts) or Welch t-test with BH FDR.", st_map["cell"])],
        [Paragraph("3", st_map["cell_bold"]), Paragraph("Pathway Enrichment (Enrichr)", st_map["cell_bold"]), Paragraph("CSV + Bar Chart", st_map["cell"]), Paragraph("GO Biological Process 2023, KEGG 2021 Human, and Reactome 2022 enrichment.", st_map["cell"])],
        [Paragraph("4", st_map["cell_bold"]), Paragraph("LINCS L1000 Drug Repurposing", st_map["cell_bold"]), Paragraph("CSV + Ranked Table", st_map["cell"]), Paragraph("Signature-reversal screen with strict FDR &lt; 0.05 vs. exploratory labeling.", st_map["cell"])],
        [Paragraph("5", st_map["cell_bold"]), Paragraph("STRING-db PPI Network &amp; Hubs", st_map["cell_bold"]), Paragraph("300-DPI PNG + CSV", st_map["cell"]), Paragraph("Protein-protein interaction bridges, degree, weighted strength &amp; centrality.", st_map["cell"])],
        [Paragraph("6", st_map["cell_bold"]), Paragraph("Cell-Type Confounding Audit", st_map["cell_bold"]), Paragraph("CSV + 3-Bar AUC", st_map["cell"]), Paragraph("OLS residual decomposition across Blood, Tumor, or CNS lineage presets.", st_map["cell"])],
        [Paragraph("7", st_map["cell_bold"]), Paragraph("300-DPI Publication Figure Pack", st_map["cell_bold"]), Paragraph("PNG (Journal-Ready)", st_map["cell"]), Paragraph("Clean white-background multi-panel figures sized for manuscripts &amp; pitch decks.", st_map["cell"])],
        [Paragraph("8", st_map["cell_bold"]), Paragraph("Branded Executive RUO PDF Report", st_map["cell_bold"]), Paragraph("PDF (5+ Pages)", st_map["cell"]), Paragraph("Stakeholder-ready summary with methods, QC guardrails &amp; honest null reporting.", st_map["cell"])],
    ]
    story.append(_styled_table(checklist_rows, [0.35 * inch, 2.05 * inch, 1.25 * inch, 3.35 * inch], st_map, pad_v=3.2))
    story.append(Spacer(1, 8))

    story.append(
        _callout_box(
            "<b>Engagement Guide (Founding Lab Launch Offer — First 5 Labs):</b> "
            "Academic and biotech teams can commission this complete deliverable on any bulk RNA-seq or microarray cohort "
            "(cancer, Alzheimer's, Parkinson's, autoimmune, or ALS) at <b>50% off launch pricing</b>: "
            "<b>₹1,999</b> / cohort (reg. ₹3,999) in India or <b>$39</b> / cohort (reg. $79) globally, with 48–72 hr turnaround. "
            "Private offline Docker + FastAPI CRO pilots are available from ₹7,499 ($125). "
            "<i>Strictly Research Use Only (RUO) — not for clinical diagnosis or prescribing.</i>",
            st_map,
            bg=SLATE_BG,
            border=NAVY,
        )
    )

    # =========================================================================
    # PAGE 2 — DISCOVERY SUBTYPING & NB-GLM DRUG REPURPOSING
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("1. Discovery Subtyping &amp; NB-GLM Drug Repurposing", st_map["h1"]))
    story.append(
        Paragraph(
            "In the showcase <b>GSE234297</b> whole-blood RNA-seq discovery cohort (N = 96 sporadic ALS cases vs. 48 healthy controls), "
            "unsupervised PCA + clustering separates two distinct molecular subtypes — <b>ALS-Ox</b> (oxidative/metabolic, n = 57) "
            "and <b>ALS-SG</b> (stress-granule / interferon-innate immune, n = 39) — capturing 64.1% variance along PC1. "
            "Raw-count DESeq2-style median-of-ratios normalization and Negative Binomial GLM testing (<code>statsmodels</code>) "
            "identified <b>1,481 FDR &lt; 0.05 DEGs</b> in ALS-SG and <b>80 DEGs</b> in ALS-Ox, which were queried against "
            "Enrichr's <code>LINCS_L1000_Chem_Pert_down</code> signature-reversal library.",
            st_map["body"],
        )
    )

    story.append(_embed_figure("fig1_discovery_l1000.png", target_width_in=6.55))
    story.append(
        Paragraph(
            "Figure 1. (A) GSE234297 discovery PCA scatter (PC1 64.1% variance, PC2 4.7% variance; ALS-Ox n = 57 vs. ALS-SG n = 39). "
            "(B) Top 5 NB-GLM raw-count LINCS L1000 signature-reversal drug hits for ALS-SG annotated with Combined Score and BH Adj. P-value.",
            st_map["caption"],
        )
    )

    story.append(Paragraph("Top 5 NB-GLM LINCS L1000 Reversal Candidates — ALS-SG (FDR &lt; 0.05)", st_map["h2"]))
    sg_rows = [
        [
            Paragraph("Rank", st_map["cell_hdr"]),
            Paragraph("Compound (LINCS Perturbation)", st_map["cell_hdr"]),
            Paragraph("Combined Score", st_map["cell_hdr"]),
            Paragraph("Adj. P-value", st_map["cell_hdr"]),
            Paragraph("Overlap", st_map["cell_hdr"]),
            Paragraph("Overlapping Target Genes", st_map["cell_hdr"]),
        ],
        [Paragraph("1", st_map["cell_bold"]), Paragraph("<b>AS-601245</b><br/><font size='6.5' color='#64748B'>LJP005 MDAMB231 24H-1.11</font>", st_map["cell"]), Paragraph("205.76", st_map["cell"]), Paragraph("0.0012", st_map["cell_bold"]), Paragraph("9 / 150", st_map["cell"]), Paragraph("HERC5, ABCA1, OAS3, IFI44, EIF2AK2, IFIT1, DDX60, SMC4, IFI44L", st_map["cell"])],
        [Paragraph("2", st_map["cell_bold"]), Paragraph("<b>GW-843682X</b><br/><font size='6.5' color='#64748B'>LJP006 SKBR3 24H-3.33</font>", st_map["cell"]), Paragraph("263.21", st_map["cell"]), Paragraph("0.0070", st_map["cell_bold"]), Paragraph("6 / 150", st_map["cell"]), Paragraph("DDX3Y, HERC5, EIF1AY, FAS, IFIT1, IFI44L", st_map["cell"])],
        [Paragraph("3", st_map["cell_bold"]), Paragraph("<b>BI-2536</b><br/><font size='6.5' color='#64748B'>LJP006 PC3 24H-0.37</font>", st_map["cell"]), Paragraph("179.20", st_map["cell"]), Paragraph("0.0070", st_map["cell_bold"]), Paragraph("7 / 150", st_map["cell"]), Paragraph("TNFAIP6, RSAD2, IFIT5, IFI44, IFIT1, PTGS2, IFI44L", st_map["cell"])],
        [Paragraph("4", st_map["cell_bold"]), Paragraph("<b>HG-5-88-01</b><br/><font size='6.5' color='#64748B'>LJP006 MCF10A 3H-0.04</font>", st_map["cell"]), Paragraph("155.85", st_map["cell"]), Paragraph("0.0093", st_map["cell_bold"]), Paragraph("7 / 150", st_map["cell"]), Paragraph("DDX3Y, ATP8A1, EIF1AY, RSAD2, IFI44, F2RL1, IFIT1", st_map["cell"])],
        [Paragraph("5", st_map["cell_bold"]), Paragraph("<b>BMS-387032</b><br/><font size='6.5' color='#64748B'>LJP006 A549 24H-0.12</font>", st_map["cell"]), Paragraph("132.18", st_map["cell"]), Paragraph("0.0136", st_map["cell_bold"]), Paragraph("7 / 150", st_map["cell"]), Paragraph("ARG1, CEACAM6, DMXL2, IFI44, IFIT1, SMC4, IFI44L", st_map["cell"])],
    ]
    story.append(_styled_table(sg_rows, [0.40 * inch, 1.65 * inch, 0.85 * inch, 0.72 * inch, 0.63 * inch, 2.75 * inch], st_map, pad_v=3.4))
    story.append(Spacer(1, 6))

    story.append(
        _callout_box(
            "<b>Honest Exploratory Reporting — ALS-Ox (Adj. p = 0.0989, Not FDR-Significant):</b> "
            "Because only <b>24 up-regulated genes</b> met NB-GLM criteria (log2FC &gt; 0.3, FDR &lt; 0.05) in ALS-Ox, "
            "signature-reversal screening produced exploratory trends only (all Adj. p = 0.0989): "
            "<b>s1169</b> (Combined Score 371.76; GP9, MYL9, PTPRF), "
            "<b>BI-2536</b> (364.99; TGFB1I1, MYL9, PTPRF), "
            "<b>BRD-A65327625</b> (1,508.89; GP9, IGFBP2), "
            "<b>JAK3 inhibitor I</b> (235.71; GP9, PTPRF, AP1M2), and "
            "<b>Tyrphostin 47</b> (731.63; GP9, PTPRF). "
            "<i>Every AXIS client report strictly separates FDR-significant candidates from exploratory hypotheses. "
            "In silico hits require wet-lab validation before preclinical advancement.</i>",
            st_map,
            bg=AMBER_BG,
            border=AMBER_BORDER,
            is_amber=True,
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            "<b>Cross-Check vs. Initial log2(CPM) Screen:</b> Complementary early log2(CPM) enrichment nominated "
            "Withaferin A (NF-κB/IKK pathway modulation), Celastrol (HSP70/proteostasis), and PHA-767491 (CDC7 kinase). "
            "Presenting both raw-count NB-GLM and normalized log2(CPM) screens helps medicinal chemistry teams prioritize "
            "convergent pathway mechanisms.",
            st_map["body"],
        )
    )

    # =========================================================================
    # PAGE 3 — EXTERNAL CLINICAL ANCHORING & SURVIVAL VALIDATION (N = 397)
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("2. External Clinical Anchoring &amp; Survival Validation (N = 397)", st_map["h1"]))
    story.append(
        Paragraph(
            "To eliminate circularity and verify cross-platform generalization, the frozen 20-gene consensus classifier "
            "(trained exclusively on RNA-seq cohort <b>GSE234297</b>; cross-platform CV AUC = <b>0.9963</b>) was applied "
            "without retraining to two independent Dutch Illumina microarray cohorts: <b>GSE112676</b> (N = 233 confirmed ALS) "
            "and <b>GSE112680</b> (N = 164 confirmed ALS), yielding a pooled external validation cohort of <b>N = 397</b> "
            "confirmed ALS samples (<b>226 ALS-Ox [56.9%]</b> vs. <b>171 ALS-SG [43.1%]</b>).",
            st_map["body"],
        )
    )

    story.append(_embed_figure("fig2_pooled_n397_validation.png", target_width_in=6.60))
    story.append(
        Paragraph(
            "Figure 2. Pooled N = 397 Dutch external validation (GSE112676 + GSE112680). (A) Anatomical Site of Onset showing "
            "significant bulbar enrichment in ALS-Ox (44.7% Bulbar vs. 26.3% in ALS-SG; Chi-Square χ² = 13.36, p = 2.58e-4). "
            "(B) Kaplan-Meier overall survival curves showing an honest null difference (Log-Rank p = 0.244).",
            st_map["caption"],
        )
    )

    story.append(Paragraph("Pooled N = 397 External Clinical Validation Summary Table", st_map["h2"]))
    val_rows = [
        [
            Paragraph("Endpoint / Metric", st_map["cell_hdr"]),
            Paragraph("ALS-Ox", st_map["cell_hdr"]),
            Paragraph("ALS-SG", st_map["cell_hdr"]),
            Paragraph("Statistical Test", st_map["cell_hdr"]),
            Paragraph("Statistic", st_map["cell_hdr"]),
            Paragraph("P-value", st_map["cell_hdr"]),
        ],
        [Paragraph("Pooled Cohort Size (N)", st_map["cell_bold"]), Paragraph("226 (56.9%)", st_map["cell"]), Paragraph("171 (43.1%)", st_map["cell"]), Paragraph("Descriptive", st_map["cell"]), Paragraph("Total N = 397", st_map["cell"]), Paragraph("—", st_map["cell"])],
        [Paragraph("&nbsp;&nbsp;GSE112676 Split", st_map["cell"]), Paragraph("126 (54.1%)", st_map["cell"]), Paragraph("107 (45.9%)", st_map["cell"]), Paragraph("Descriptive", st_map["cell"]), Paragraph("n = 233", st_map["cell"]), Paragraph("—", st_map["cell"])],
        [Paragraph("&nbsp;&nbsp;GSE112680 Split", st_map["cell"]), Paragraph("100 (61.0%)", st_map["cell"]), Paragraph("64 (39.0%)", st_map["cell"]), Paragraph("Descriptive", st_map["cell"]), Paragraph("n = 164", st_map["cell"]), Paragraph("—", st_map["cell"])],
        [Paragraph("Site of Onset (Bulbar vs. Spinal)", st_map["cell_bold"]), Paragraph("101B / 125S (44.7% B)", st_map["cell_bold"]), Paragraph("45B / 126S (26.3% B)", st_map["cell_bold"]), Paragraph("Chi-Square", st_map["cell"]), Paragraph("χ² = 13.3559", st_map["cell"]), Paragraph("<b>2.58e-4</b>", st_map["cell_bold"])],
        [Paragraph("Age at Onset, median [IQR] (yr)", st_map["cell_bold"]), Paragraph("63.49 [54.32–70.94]", st_map["cell"]), Paragraph("64.06 [56.59–70.31]", st_map["cell"]), Paragraph("Mann-Whitney U", st_map["cell"]), Paragraph("U = 19,478.5", st_map["cell"]), Paragraph("0.8911", st_map["cell"])],
        [Paragraph("Mortality (censored == 0)", st_map["cell_bold"]), Paragraph("198 / 226 (87.6%)", st_map["cell"]), Paragraph("144 / 171 (84.2%)", st_map["cell"]), Paragraph("Fisher's Exact", st_map["cell"]), Paragraph("OR = 1.3259", st_map["cell"]), Paragraph("0.3794", st_map["cell"])],
        [Paragraph("Overall Survival, KM median (yr)", st_map["cell_bold"]), Paragraph("2.44 yr", st_map["cell"]), Paragraph("2.50 yr", st_map["cell"]), Paragraph("Mantel-Haenszel Log-Rank", st_map["cell"]), Paragraph("χ² = 1.3567", st_map["cell"]), Paragraph("0.2441 (null)", st_map["cell"])],
    ]
    story.append(_styled_table(val_rows, [1.85 * inch, 1.25 * inch, 1.20 * inch, 1.15 * inch, 0.80 * inch, 0.75 * inch], st_map, pad_v=4.0))
    story.append(Spacer(1, 8))

    story.append(
        _callout_box(
            "<b>Clinical-Trial Stratification Interpretation (Non-Circular Anchoring &amp; Honest Null):</b><br/>"
            "• <b>Biological Anchoring Confirmed:</b> Without ever seeing clinical metadata during training, the blood-based "
            "20-gene signature cleanly enriches bulbar-onset ALS within ALS-Ox (<b>44.7% vs. 26.3%, p = 2.58e-4</b>), "
            "independently of age at onset (p = 0.891) — ruling out demographic confounding.<br/>"
            "• <b>Honest Null on Overall Survival:</b> In the pooled N = 397 cohort, neither cumulative mortality (OR = 1.33, "
            "p = 0.379) nor Kaplan-Meier overall survival (2.44 vs. 2.50 yr, Log-Rank p = 0.244) separates significantly. "
            "This confirms AXIS subtypes represent <b>mechanistic stratification arms</b> for targeted Phase II drug trials "
            "rather than standalone prognostic survival predictors — preventing overclaimed trial-power assumptions.",
            st_map,
            bg=SLATE_BG,
            border=CYAN,
        )
    )

    # =========================================================================
    # PAGE 4 — CONFOUNDING DECOMPOSITION, TISSUE GUARDRAIL & PPI BRIDGES
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("3. Confounding Decomposition, Tissue Guardrail &amp; PPI Bridges", st_map["h1"]))
    story.append(
        Paragraph(
            "A critical reviewer objection in bulk whole-blood transcriptomics is whether subtype signatures merely track "
            "neutrophil-to-lymphocyte ratio shifts rather than intracellular disease biology. AXIS audits every candidate panel "
            "with (1) <b>OLS residual decomposition</b> against blood cell-type markers, (2) a <b>STRING-db protein-protein "
            "interaction (PPI) bridge screen</b> linking biomarkers to canonical disease genes, and (3) an automated "
            "<b>PBMC / erythrocyte-depletion tissue guardrail</b>.",
            st_map["body"],
        )
    )

    story.append(_embed_figure("fig3_confounding_and_ppi.png", target_width_in=6.60))
    story.append(
        Paragraph(
            "Figure 3. (A) 5-fold CV ROC-AUC comparing Cell Counts Alone (0.8825 ± 0.0426), Cell-Type-Adjusted 20-Gene Residuals "
            "Alone (0.7945 ± 0.1170), and Full 20-Gene Panel (1.000). (B) Top verified STRING-db PPI bridges (confidence ≥ 0.400) "
            "connecting AXIS blood biomarkers to canonical ALS and NF-κB/stress-granule targets.",
            st_map["caption"],
        )
    )

    story.append(Paragraph("Verified STRING-db Protein-Protein Interaction Bridges (Score ≥ 0.400)", st_map["h2"]))
    ppi_rows = [
        [
            Paragraph("Protein Pair", st_map["cell_hdr"]),
            Paragraph("STRING Score", st_map["cell_hdr"]),
            Paragraph("Confidence Tier", st_map["cell_hdr"]),
            Paragraph("Mechanistic / Pathway Relevance", st_map["cell_hdr"]),
        ],
        [Paragraph("<b>SOD1 – RNF19A</b>", st_map["cell_bold"]), Paragraph("0.954", st_map["cell_bold"]), Paragraph("Highest (≥ 0.90)", st_map["cell"]), Paragraph("E3 ubiquitin ligase directly linked to familial ALS SOD1 turnover.", st_map["cell"])],
        [Paragraph("<b>TARDBP – FMR1</b>", st_map["cell_bold"]), Paragraph("0.686", st_map["cell_bold"]), Paragraph("Medium-High", st_map["cell"]), Paragraph("TDP-43 ribonucleoprotein granule &amp; RNA-binding partner.", st_map["cell"])],
        [Paragraph("<b>IQGAP2 – RELA</b>", st_map["cell_bold"]), Paragraph("0.654", st_map["cell_bold"]), Paragraph("Medium-High", st_map["cell"]), Paragraph("Links blood consensus marker IQGAP2 to NF-κB p65 signaling.", st_map["cell"])],
        [Paragraph("<b>FMR1 – TIA1</b>", st_map["cell_bold"]), Paragraph("0.648", st_map["cell_bold"]), Paragraph("Medium-High", st_map["cell"]), Paragraph("Core stress-granule nucleation &amp; translational arrest axis.", st_map["cell"])],
        [Paragraph("<b>FMR1 – DDX3X</b>", st_map["cell_bold"]), Paragraph("0.568", st_map["cell"]), Paragraph("Medium", st_map["cell"]), Paragraph("RNA helicase coupling stress granules to innate immune sensing.", st_map["cell"])],
        [Paragraph("<b>RNF146 – RELA</b>", st_map["cell_bold"]), Paragraph("0.460", st_map["cell"]), Paragraph("Medium", st_map["cell"]), Paragraph("Ubiquitin/PARP-mediated regulation of NF-κB activation.", st_map["cell"])],
        [Paragraph("<b>NFKB1 – IQGAP2</b>", st_map["cell_bold"]), Paragraph("0.418", st_map["cell"]), Paragraph("Medium", st_map["cell"]), Paragraph("Secondary bridge between IQGAP2 and canonical NF-κB subunit.", st_map["cell"])],
        [Paragraph("<b>TIA1 – PNISR</b>", st_map["cell_bold"]), Paragraph("0.407", st_map["cell"]), Paragraph("Medium", st_map["cell"]), Paragraph("Links top panel weight PNISR to stress-granule splicing control.", st_map["cell"])],
    ]
    story.append(_styled_table(ppi_rows, [1.40 * inch, 0.90 * inch, 1.15 * inch, 3.55 * inch], st_map, pad_v=3.8))
    story.append(Spacer(1, 8))

    story.append(
        _callout_box(
            "<b>Cell-Type Confounding &amp; Out-of-Distribution Tissue Guardrail (GSE115259):</b><br/>"
            "• <b>Residual Signal Retained:</b> After linearly regressing out blood leukocyte composition via OLS, "
            "the 20-gene residuals alone retain <b>0.7945 ± 0.1170</b> 5-fold CV ROC-AUC — verifying substantial "
            "intracellular transcriptional signal independent of bulk cell counts.<br/>"
            "• <b>Automated PBMC Tissue Guardrail:</b> During stress-testing on erythrocyte-depleted PBMC cohort "
            "<b>GSE115259</b>, the classifier detected loss of whole-blood erythroid transcripts "
            "(<i>HBA1, HBA2, HBB, HBM, ALAS2, GYPA</i>) and flagged potential matrix mismatch to prevent silent "
            "misclassification. Every client pipeline runs this QC guardrail automatically before reporting.",
            st_map,
            bg=AMBER_BG,
            border=AMBER_BORDER,
            is_amber=True,
        )
    )

    # =========================================================================
    # PAGE 5 — METHODS, ZERO-RETENTION PRIVACY & RUO GOVERNANCE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("4. Methods, Zero-Retention Privacy &amp; RUO Governance", st_map["h1"]))
    story.append(
        Paragraph(
            "All AXIS client deliverables follow reproducible, leak-free computational workflows documented openly "
            "in the published Zenodo preprint and GitHub repository.",
            st_map["body"],
        )
    )

    methods_rows = [
        [
            Paragraph("Pipeline Stage", st_map["cell_hdr"]),
            Paragraph("Methodology &amp; Statistical Safeguards", st_map["cell_hdr"]),
        ],
        [Paragraph("Normalization &amp; DEGs", st_map["cell_bold"]), Paragraph("DESeq2-style median-of-ratios size factors + Negative Binomial GLM (<code>statsmodels</code>) on raw counts; vectorized Welch's t-test for log-normalized arrays. Benjamini-Hochberg FDR applied across all tested genes.", st_map["cell"])],
        [Paragraph("Unsupervised Subtyping", st_map["cell_bold"]), Paragraph("Top highly variable genes (HVG) → gene-wise Z-scoring → PCA dimensionality reduction → Silhouette-guided K-Means (<code>n_init=20</code>, fixed random seed 42) across K = 2–5.", st_map["cell"])],
        [Paragraph("Zero-Leakage ML Panels", st_map["cell_bold"]), Paragraph("<code>StratifiedKFold</code> CV with <code>StandardScaler → SelectKBest(f_classif) → LogisticRegression</code> fitted strictly inside each training fold. Exported as portable JSON weights (zero pickle version drift).", st_map["cell"])],
        [Paragraph("Pathways &amp; Drug Screen", st_map["cell_bold"]), Paragraph("On-demand Enrichr REST API queries against <code>GO_Biological_Process_2023</code>, <code>KEGG_2021_Human</code>, <code>Reactome_2022</code>, and <code>LINCS_L1000_Chem_Pert_down/up</code> with FDR &lt; 0.05 vs. exploratory stratification.", st_map["cell"])],
        [Paragraph("External Validation", st_map["cell_bold"]), Paragraph("Frozen model evaluated without retraining on independent cohorts. Chi-Square / Fisher's Exact for categorical endpoints, Mann-Whitney U / Kruskal-Wallis for continuous metrics, and Mantel-Haenszel Log-Rank Kaplan-Meier survival.", st_map["cell"])],
        [Paragraph("Confounding &amp; PPI", st_map["cell_bold"]), Paragraph("In-fold OLS residual decomposition against canonical Blood, Solid Tumor, or CNS lineage markers; STRING-db REST API (taxon 9606, score ≥ 0.400) with undirected edge deduplication and NetworkX centrality.", st_map["cell"])],
    ]
    story.append(_styled_table(methods_rows, [1.65 * inch, 5.35 * inch], st_map, pad_v=3.8))
    story.append(Spacer(1, 9))

    story.append(
        _callout_box(
            "<b>STRICT RESEARCH USE ONLY (RUO) DISCLAIMER</b><br/>"
            "AXIS software, reports, biomarker panels, and LINCS L1000 drug-repurposing outputs are strictly intended for "
            "<b>preclinical research, translational biomarker discovery, and clinical-trial stratification design</b>. "
            "They are <b>NOT</b> cleared, approved, or intended for clinical diagnosis, prognosis, screening, or "
            "therapeutic prescribing in human subjects. All in silico drug-reversal candidates require independent "
            "experimental and regulatory validation prior to any translational application.",
            st_map,
            bg=AMBER_BG,
            border=AMBER_BORDER,
            is_amber=True,
        )
    )
    story.append(Spacer(1, 8))

    story.append(
        _callout_box(
            "<b>Zero-Retention Data Confidentiality &amp; Private Deployment</b><br/>"
            "• <b>Ephemeral RAM Processing:</b> Matrices uploaded via the live web platform are processed strictly in RAM "
            "and purged immediately upon session close — never written to disk, logged, or reused for model training.<br/>"
            "• <b>NDA-Ready Engagements:</b> Mutual non-disclosure agreements are available for unpublished academic, "
            "biotech, and CRO datasets prior to file transfer.<br/>"
            "• <b>On-Premise Firewall Option:</b> Under <i>AXIS Pro Private / CRO Pilot</i>, AXIS ships as a containerized "
            "offline Docker + FastAPI bundle running entirely inside your organization's firewall with zero outbound upload.",
            st_map,
            bg=SLATE_BG,
            border=NAVY,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("Official Citation &amp; Preprint Reference", st_map["h2"]))
    cite_box = Table(
        [
            [
                Paragraph(
                    "Sharma, K. (2026). <i>AXIS: Cross-Platform Blood Transcriptomic Stratification, External Clinical "
                    "Anchoring, and Subtype-Matched Drug Repurposing in Sporadic Amyotrophic Lateral Sclerosis.</i> "
                    "Zenodo. https://doi.org/10.5281/zenodo.25750263",
                    st_map["callout"],
                )
            ]
        ],
        colWidths=[7.0 * inch],
    )
    cite_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ("BOX", (0, 0), (-1, -1), 0.7, SLATE_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(cite_box)
    story.append(Spacer(1, 10))

    # Booking & Contact Card
    contact_tbl = Table(
        [
            [
                Paragraph(
                    "<font color='#7CE8FF' size='7.8'><b>BOOK YOUR COHORT ANALYSIS OR PRIVATE CRO PILOT</b></font><br/>"
                    "<font color='white' size='11.5'><b>Keshav Sharma — Team AXIS</b></font><br/>"
                    "<font color='#CBD5E1' size='8.2'>"
                    "ORCID: 0009-0009-8578-5444 &nbsp;|&nbsp; Email: ks9460296@gmail.com<br/>"
                    "Live Platform: https://als-precision-router.streamlit.app<br/>"
                    "Source Code: https://github.com/ks9460296-cpu/AXIS-Precision-ALS<br/>"
                    "Preprint DOI: https://doi.org/10.5281/zenodo.25750263"
                    "</font>",
                    ParagraphStyle("Contact", fontName="Helvetica", fontSize=8.2, leading=12.6, textColor=colors.white),
                )
            ]
        ],
        colWidths=[7.0 * inch],
    )
    contact_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY_DARK),
                ("LINEBEFORE", (0, 0), (0, -1), 4.0, CYAN),
                ("LEFTPADDING", (0, 0), (-1, -1), 15),
                ("RIGHTPADDING", (0, 0), (-1, -1), 15),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(contact_tbl)

    doc.build(story, canvasmaker=_NumberedCanvas)
    pdf_bytes = buf.getvalue()

    if output_path:
        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(pdf_bytes)

    return pdf_bytes


if __name__ == "__main__":
    raw = build_sample_client_report_pdf(DEFAULT_OUTPUT_PATH)
    print(f"[OK] Generated {DEFAULT_OUTPUT_PATH} ({len(raw):,} bytes)")
