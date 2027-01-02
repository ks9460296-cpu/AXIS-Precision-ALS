"""
Team AXIS — AXIS Pro Pricing & Research Use Only (RUO) Service Tiers
Dark navy (#060B16) & electric cyan (#00D4FF) glassmorphism pricing showcase with
INR (₹) / USD ($) currency toggle, 50% Founding Lab Launch Discount (First 5 Labs),
deliverables comparison matrix, and RUO governance & data privacy guarantee.

Strictly Research Use Only (RUO) — Clinical-Trial Stratification & Drug Discovery.
Zero patient/consumer wording.
"""

import os

import pandas as pd
import streamlit as st

_SAMPLE_PDF_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "docs",
    "AXIS_Sample_Client_Report.pdf",
)


@st.cache_data(show_spinner=False)
def _load_sample_client_pdf_bytes() -> bytes:
    if os.path.exists(_SAMPLE_PDF_PATH):
        with open(_SAMPLE_PDF_PATH, "rb") as f:
            return f.read()
    from sample_deliverable import build_sample_client_report_pdf

    return build_sample_client_report_pdf(output_path=None)

MAILTO_TIER2 = (
    "mailto:ks9460296@gmail.com"
    "?subject=AXIS%20Custom%20Cohort%20Report%20(50%25%20Founding%20Offer)"
    "&body=Hi%20Keshav%2C%0A%0AI%20would%20like%20to%20book%20the%20AXIS%20Custom%20Cohort%20Report%20(Founding%2050%25%20Off)."
    "%0A-%20Disease%20%2F%20Organism%3A"
    "%0A-%20Number%20of%20Samples%3A"
    "%0A-%20Data%20Format%20(CSV%20counts%20%2F%20GEO%20ID)%3A"
    "%0A-%20Target%20Deadline%3A"
)

MAILTO_TIER3 = (
    "mailto:ks9460296@gmail.com"
    "?subject=AXIS%20Pro%20Private%20%2F%20CRO%20Pilot%20(50%25%20Founding%20Offer)"
    "&body=Hi%20Keshav%2C%0A%0AWe%20are%20interested%20in%20an%20AXIS%20Pro%20Private%20%2F%20CRO%20Pilot."
    "%0A-%20Organization%20%2F%20Lab%3A"
    "%0A-%20Disease%20Focus%3A"
    "%0A-%20Approximate%20Cohort%20Size%3A"
    "%0A-%20Deployment%20Preference%20(Offline%20Docker%20%2F%20Managed%20Report)%3A"
)

_PRICING_CSS = """
<style>
@keyframes axisPulseGlow {
    0%   { box-shadow: 0 0 0 0 rgba(0, 212, 255, 0.48); }
    70%  { box-shadow: 0 0 0 9px rgba(0, 212, 255, 0.0); }
    100% { box-shadow: 0 0 0 0 rgba(0, 212, 255, 0.0); }
}
.axis-pricing-hero {
    background: linear-gradient(135deg, rgba(10, 24, 48, 0.86) 0%, rgba(6, 14, 30, 0.92) 100%);
    border: 1px solid rgba(0, 212, 255, 0.28);
    border-left: 4px solid #00D4FF;
    border-radius: 16px;
    padding: 20px 24px;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    margin-bottom: 16px;
}
.axis-founding-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #061322;
    background: linear-gradient(90deg, #00D4FF 0%, #38BDF8 100%);
    animation: axisPulseGlow 2.4s infinite;
    margin-bottom: 10px;
}
.axis-price-card {
    background: rgba(10, 22, 44, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 16px;
    padding: 22px 20px 18px 20px;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    min-height: 455px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
}
.axis-price-card:hover {
    transform: translateY(-4px);
    border-color: rgba(0, 212, 255, 0.55);
    box-shadow: 0 12px 30px rgba(0, 212, 255, 0.14);
}
.axis-price-card-featured {
    background: linear-gradient(180deg, rgba(0, 119, 182, 0.20) 0%, rgba(10, 22, 44, 0.86) 42%);
    border: 1.8px solid #00D4FF;
    box-shadow: 0 8px 28px rgba(0, 212, 255, 0.18);
}
.axis-popular-badge {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    padding: 3px 10px;
    border-radius: 999px;
    color: #061322;
    background: #00D4FF;
    margin-bottom: 8px;
}
.axis-tier-badge {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    padding: 3px 10px;
    border-radius: 999px;
    color: #7CE8FF;
    background: rgba(0, 212, 255, 0.12);
    border: 1px solid rgba(0, 212, 255, 0.34);
    margin-bottom: 8px;
}
.axis-price-title {
    font-size: 1.18rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 2px 0 8px 0;
}
.axis-price-row {
    display: flex;
    align-items: baseline;
    gap: 10px;
    flex-wrap: wrap;
    margin: 6px 0 4px 0;
}
.axis-price-old {
    font-size: 1.05rem;
    color: #94A3B8;
    text-decoration: line-through;
    font-weight: 500;
}
.axis-price-main {
    font-size: 2.05rem;
    font-weight: 800;
    color: #00D4FF;
    line-height: 1.05;
}
.axis-price-unit {
    font-size: 0.85rem;
    color: #CBD5E1;
}
.axis-price-sub {
    font-size: 0.82rem;
    color: #94A3B8;
    margin-bottom: 12px;
    line-height: 1.4;
}
.axis-price-list {
    list-style: none;
    padding: 0;
    margin: 10px 0 14px 0;
    border-top: 1px solid rgba(148, 163, 184, 0.18);
    padding-top: 12px;
}
.axis-price-list li {
    color: #E2E8F0;
    font-size: 0.85rem;
    line-height: 1.45;
    margin-bottom: 8px;
    padding-left: 18px;
    position: relative;
}
.axis-price-list li::before {
    content: "✓";
    color: #00D4FF;
    font-weight: 800;
    position: absolute;
    left: 0;
    top: 0;
}
.axis-cta-note {
    text-align: center;
    padding: 8px 10px;
    border-radius: 10px;
    background: rgba(148, 163, 184, 0.10);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #CBD5E1;
    font-size: 0.82rem;
    font-weight: 600;
    margin-top: 8px;
}
.axis-gov-card {
    background: rgba(10, 22, 44, 0.68);
    border: 1px solid rgba(0, 212, 255, 0.25);
    border-left: 3px solid #F59E0B;
    border-radius: 14px;
    padding: 16px 20px;
    margin-top: 14px;
    backdrop-filter: blur(10px);
}
</style>
"""


def _build_card_html(
    badge_text: str,
    badge_cls: str,
    title: str,
    old_price: str,
    new_price: str,
    unit: str,
    ideal_for: str,
    features: list,
    featured: bool = False,
    footer_note: str = "",
) -> str:
    card_cls = "axis-price-card axis-price-card-featured" if featured else "axis-price-card"
    old_html = f'<span class="axis-price-old">{old_price}</span>' if old_price else ""
    items_html = "".join(f"<li>{feat}</li>" for feat in features)
    foot_html = f'<div class="axis-cta-note">{footer_note}</div>' if footer_note else ""
    return (
        f'<div class="{card_cls}">'
        f'<div>'
        f'<span class="{badge_cls}">{badge_text}</span>'
        f'<div class="axis-price-title">{title}</div>'
        f'<div class="axis-price-row">{old_html}<span class="axis-price-main">{new_price}</span><span class="axis-price-unit">{unit}</span></div>'
        f'<div class="axis-price-sub"><b>Ideal for:</b> {ideal_for}</div>'
        f'<ul class="axis-price-list">{items_html}</ul>'
        f'</div>'
        f'{foot_html}'
        f'</div>'
    )


def render_pricing_and_services_tab() -> None:
    """Render the AXIS Pro Pricing & RUO Service Tiers tab."""
    st.markdown(_PRICING_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="axis-pricing-hero">'
        '<div class="axis-founding-pill">🎉 FOUNDING LAB OFFER: 50% OFF FIRST 5 LABS</div>'
        '<h3 style="margin:0 0 6px 0; color:#F8FAFC; font-weight:800;">'
        'AXIS Pro — Research Use Only (RUO) Bioinformatics &amp; Stratification Services'
        '</h3>'
        '<p style="margin:0; color:#CBD5E1; font-size:0.92rem; line-height:1.45;">'
        'Turn raw bulk RNA-seq or microarray matrices into publication-ready molecular subtypes, '
        'LINCS L1000 reversal drug hypotheses, STRING-db PPI networks, and zero-leakage ML biomarker panels — '
        'engineered for academic PIs, biotech translational teams, and CROs.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    currency_choice = st.radio(
        "Display Currency",
        ["INR (₹) — India Academic & Biotech", "USD ($) — Global"],
        horizontal=True,
        index=0,
        key="pricing_currency_radio",
    )
    is_inr = currency_choice.startswith("INR")

    if is_inr:
        t1_price, t1_old, t1_unit = "₹0", "", "Free Forever"
        t2_price, t2_old, t2_unit = "₹1,999", "₹3,999", "/ cohort (Founding 50% Off)"
        t3_price, t3_old, t3_unit = "₹7,499", "₹14,999", "/ pilot (Founding 50% Off)"
    else:
        t1_price, t1_old, t1_unit = "$0", "", "Free Forever"
        t2_price, t2_old, t2_unit = "$39", "$79", "/ cohort (Founding 50% Off)"
        t3_price, t3_old, t3_unit = "$125", "$249", "/ pilot (Founding 50% Off)"

    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(
            _build_card_html(
                badge_text="OPEN ACCESS",
                badge_cls="axis-tier-badge",
                title="Tier 1 — AXIS Open Explorer",
                old_price=t1_old,
                new_price=t1_price,
                unit=t1_unit,
                ideal_for="Students, reviewers & PIs evaluating AXIS.",
                features=[
                    "Full ALS N = 397 pooled external validation showcase",
                    "Live browser preview (up to 25 samples)",
                    "Interactive QC, XAI Waterfall, NB-GLM Volcano & GEO preview",
                    "Direct Zenodo DOI (10.5281/zenodo.25750263) & preprint citation access",
                ],
                featured=False,
                footer_note="Active Now — Explore Any Tab Above",
            ),
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            _build_card_html(
                badge_text="★ MOST POPULAR • 50% OFF",
                badge_cls="axis-popular-badge",
                title="Tier 2 — Custom Cohort Report",
                old_price=t2_old,
                new_price=t2_price,
                unit=t2_unit,
                ideal_for="PhD scholars, university PIs & small biotech labs with count/GEO matrices.",
                features=[
                    "Up to 100 samples (any disease: Cancer, Neuro, Autoimmune, ALS)",
                    "Full Universal / NB-GLM subtyping & BH-FDR marker DEGs",
                    "Live Enrichr (GO/KEGG/Reactome) + LINCS L1000 drug repurposing",
                    "STRING-db PPI network + OLS cell-type confounding audit",
                    "300-DPI publication figure pack + branded Executive RUO PDF report",
                    "48–72 hr turnaround + 1 revision round",
                ],
                featured=True,
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        st.link_button(
            "📩 Request Custom Cohort Report (50% Off)",
            MAILTO_TIER2,
            type="primary",
            width="stretch",
        )

    with c3:
        st.markdown(
            _build_card_html(
                badge_text="ENTERPRISE / CRO • 50% OFF",
                badge_cls="axis-tier-badge",
                title="Tier 3 — AXIS Pro Private / CRO Pilot",
                old_price=t3_old,
                new_price=t3_price,
                unit=t3_unit,
                ideal_for="Biotech startups, CROs & translational labs with proprietary/unpublished data.",
                features=[
                    "Up to 500 samples — everything in Custom Cohort Report",
                    "Zero-leakage custom ML biomarker panel (CSV + portable JSON weights)",
                    "Clinical survival & non-circular anchoring statistics",
                    "Offline Docker + FastAPI deployment inside your firewall (zero cloud upload)",
                    "1-on-1 technical walkthrough & integration handover",
                ],
                featured=False,
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        st.link_button(
            "🚀 Book Private CRO Pilot (50% Off)",
            MAILTO_TIER3,
            type="secondary",
            width="stretch",
        )

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    sc_left, sc_right = st.columns([2.35, 1.0], gap="medium")
    with sc_left:
        st.markdown(
            '<div class="axis-card" style="border-left:4px solid #00D4FF; padding:16px 20px; '
            'background:linear-gradient(120deg, rgba(0,119,182,0.16) 0%, rgba(10,22,44,0.82) 100%);">'
            '<div style="font-size:0.70rem; font-weight:800; letter-spacing:0.08em; color:#7CE8FF; margin-bottom:4px;">'
            'SAMPLE DELIVERABLE PREVIEW • 5 PAGES • 300-DPI FIGURES'
            '</div>'
            '<h4 style="margin:0 0 6px 0; color:#F8FAFC;">Inspect Before You Book — Sample Client Deliverable</h4>'
            '<p style="margin:0; color:#CBD5E1; font-size:0.84rem; line-height:1.48;">'
            'Download the complete 5-page branded <b>Sporadic ALS Benchmark PDF</b> (N = 96 discovery + N = 397 pooled validation): '
            'Executive Cover &amp; 4-KPI Summary • Fig 1 Discovery PCA &amp; Top 5 NB-GLM LINCS L1000 Drug Hits • '
            'Fig 2 External Clinical Anchoring &amp; Honest Null KM Survival • Fig 3 Cell-Type Confounding Audit, PBMC Guardrail &amp; STRING-db PPI Bridges • '
            'Reproducible Methods, Zero-Retention Privacy &amp; RUO Governance.'
            '</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with sc_right:
        st.markdown("<div style='height:1.15rem;'></div>", unsafe_allow_html=True)
        try:
            sample_pdf_bytes = _load_sample_client_pdf_bytes()
            st.download_button(
                "📄 Download Sample Client Report (PDF)",
                data=sample_pdf_bytes,
                file_name="AXIS_Sample_Client_Report.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
                key="pricing_dl_sample_pdf",
            )
            st.caption(
                f"5-page RUO PDF • {len(sample_pdf_bytes) / 1024:.0f} KB • Verified repo figures",
            )
        except Exception as exc:
            st.warning(f"Could not prepare sample PDF: {exc}")

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    st.markdown("#### Deliverables & Turnaround Comparison")

    price_row = (
        ["₹0", "₹1,999 (reg. ₹3,999)", "₹7,499 (reg. ₹14,999)"]
        if is_inr
        else ["$0", "$39 (reg. $79)", "$125 (reg. $249)"]
    )
    comp_df = pd.DataFrame(
        {
            "Capability / Deliverable": [
                "Founding Launch Price (First 5 Labs)",
                "Cohort Sample Capacity",
                "Disease Scope",
                "Subtyping & Marker DEGs",
                "Enrichr Pathways + LINCS L1000 Screen",
                "STRING-db PPI + Cell-Type Confounding Audit",
                "300-DPI Figure Pack & Executive RUO PDF",
                "Zero-Leakage ML Panel (CSV + Portable JSON)",
                "Clinical Anchoring & Survival Stats",
                "Private Offline Docker + FastAPI Deployment",
                "Turnaround & Revisions",
            ],
            "Tier 1: Open Explorer": [
                price_row[0],
                "Up to 25 (browser preview)",
                "ALS showcase + Universal preview",
                "Included (interactive)",
                "On-demand preview",
                "On-demand preview",
                "Sample PDF only",
                "Preview export",
                "Pooled ALS N = 397 demo",
                "—",
                "Self-serve (Instant)",
            ],
            "Tier 2: Custom Cohort Report": [
                price_row[1],
                "Up to 100 samples",
                "Any disease / GEO cohort",
                "Full Universal + NB-GLM",
                "Included (full report)",
                "Included (full audit)",
                "Included (300-DPI + PDF)",
                "Included on request",
                "Optional metadata add-on",
                "—",
                "48–72 hrs + 1 revision",
            ],
            "Tier 3: Private / CRO Pilot": [
                price_row[2],
                "Up to 500 samples",
                "Proprietary / multi-cohort",
                "Full Universal + NB-GLM",
                "Included + target curation",
                "Included (custom presets)",
                "Included (white-label ready)",
                "Included (frozen JSON)",
                "Included (KM + Log-Rank)",
                "Included (on-prem firewall)",
                "Priority SLA + 1-on-1 call",
            ],
        }
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    from client_intake import render_client_intake_section

    render_client_intake_section(default_currency="INR" if is_inr else "USD")

    st.markdown(
        '<div class="axis-gov-card">'
        '<div style="color:#FBBF24; font-weight:700; font-size:0.88rem; margin-bottom:6px;">'
        '⚠️ RUO Governance &amp; Data Privacy Guarantee'
        '</div>'
        '<p style="color:#E2E8F0; font-size:0.84rem; line-height:1.5; margin:0;">'
        '<b>Strict Research Use Only (RUO):</b> AXIS services and reports support preclinical discovery, '
        'biomarker research, and clinical-trial stratification design only — <b>not</b> for clinical diagnosis, '
        'screening, or therapeutic prescribing. '
        '<b>Zero-Retention RAM-Only Processing:</b> Browser uploads are processed exclusively in ephemeral RAM '
        'and never written to disk or logged. '
        '<b>NDA-Ready:</b> Mutual NDAs and on-premise offline Docker execution are available for unpublished or '
        'proprietary cohorts. '
        'Led by <b>Keshav Sharma</b> (Team AXIS) &nbsp;|&nbsp; '
        'ORCID: <a href="https://orcid.org/0009-0009-8578-5444" target="_blank" style="color:#38BDF8;">0009-0009-8578-5444</a> &nbsp;|&nbsp; '
        'Zenodo DOI: <a href="https://doi.org/10.5281/zenodo.25750263" target="_blank" style="color:#38BDF8;">10.5281/zenodo.25750263</a> &nbsp;|&nbsp; '
        'Contact: <a href="mailto:ks9460296@gmail.com" style="color:#38BDF8;">ks9460296@gmail.com</a>.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    with st.expander("⚡ For Biotech & CRO Engineers: FastAPI REST Endpoint Preview", expanded=False):
        st.caption(
            "AXIS ships a standalone, Streamlit-free **FastAPI REST backend (`api.py`)** with interactive "
            "OpenAPI/Swagger docs at **`/docs`** and offline Docker readiness for on-premise Python, R, "
            "and Nextflow pipelines. Strictly Research Use Only (RUO)."
        )
        st.code(
            """cp .env.example .env
docker compose up --build  # Web UI: :8501 | Swagger API: :8000/docs""",
            language="bash",
        )
        st.code(
            """curl -X POST "http://localhost:8000/v1/predict/als" \\
  -H "Content-Type: application/json" \\
  -d '{
    "apply_zscore": true,
    "samples": [
      {
        "sample_id": "LAB_SAMPLE_001",
        "expression": {"PNISR": 5.4, "IQGAP2": 4.9, "UBL3": 4.6, "HBA1": 11.2, "HBB": 12.0}
      },
      {
        "sample_id": "LAB_SAMPLE_002",
        "expression": {"PNISR": 3.1, "IQGAP2": 2.7, "UBL3": 2.8, "HBA1": 11.5, "HBB": 11.8}
      }
    ]
  }'""",
            language="bash",
        )
        st.caption(
            "Available endpoints: `GET /health` • `GET /v1/models/als-k20` • "
            "`POST /v1/predict/als` • `POST /v1/subtyping/universal` • Interactive Swagger UI: `/docs`."
        )
