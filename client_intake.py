"""
Team AXIS — Interactive Client Project Intake & Instant RUO Quote Estimator
Allows researchers, academic PIs, biotech translational teams, and CROs to configure
cohort scope, preview an instant Founding-Offer quote (INR ₹ or USD $), and submit
via optional webhook, pre-filled mailto:, 1-click copyable brief, or downloadable .txt.

Strictly Research Use Only (RUO). Zero patient/consumer wording.
"""

from datetime import datetime, timezone
import os
from typing import Dict, List, Tuple
from urllib.parse import quote as url_quote

import requests
import streamlit as st

CONTACT_EMAIL = "ks9460296@gmail.com"
DOI = "10.5281/zenodo.25750263"

_PRICING_TABLE: Dict[str, dict] = {
    "INR": {
        "symbol": "₹",
        "custom_reg": 3999,
        "custom_founding": 1999,
        "pilot_reg": 14999,
        "pilot_founding": 7499,
        "ml_panel": 1500,
        "clinical_stats": 1000,
        "urgent_24h": 1500,
    },
    "USD": {
        "symbol": "$",
        "custom_reg": 79,
        "custom_founding": 39,
        "pilot_reg": 249,
        "pilot_founding": 125,
        "ml_panel": 30,
        "clinical_stats": 20,
        "urgent_24h": 30,
    },
}

DISEASE_AREAS: List[str] = [
    "ALS / Neurodegeneration",
    "Oncology / Solid Tumor",
    "Alzheimer's / Parkinson's",
    "Autoimmune / Immunology",
    "Other RNA-seq / GEO Cohort",
]

DATA_FORMATS: List[str] = [
    "Raw RNA-seq Count Matrix (CSV/TSV)",
    "Log-Normalized / TPM / FPKM Matrix (CSV/TSV)",
    "Microarray Matrix (Illumina / Affymetrix)",
    "Public NCBI GEO Accession (GSE...)",
    "Multi-Cohort / Private Proprietary Dataset",
]


def _fmt_price(amount: int, symbol: str) -> str:
    return f"{symbol}{int(amount):,}"


def calculate_ruo_quote(
    sample_count: int,
    currency: str = "INR",
    include_biomarker_ml: bool = False,
    include_clinical_stats: bool = False,
    include_docker_api: bool = False,
    urgent_24h: bool = False,
    apply_founding_discount: bool = True,
) -> dict:
    """
    Calculate an instant Research Use Only (RUO) cohort quote aligned with AXIS Pro tiers.

    Auto-recommends 'AXIS Pro Private / CRO Pilot' when sample_count > 100, Docker/API
    deployment is requested, or both Biomarker ML Panel and Clinical Stats are selected.
    """
    curr = "USD" if str(currency).strip().upper().startswith("USD") else "INR"
    cfg = _PRICING_TABLE[curr]
    sym = cfg["symbol"]
    n_samples = max(1, int(sample_count))

    is_pilot = (
        n_samples > 100
        or bool(include_docker_api)
        or (bool(include_biomarker_ml) and bool(include_clinical_stats))
    )

    line_items: List[dict] = []
    if is_pilot:
        tier_name = "AXIS Pro Private / CRO Pilot"
        base_reg = cfg["pilot_reg"]
        base_founding = cfg["pilot_founding"]
        turnaround = "24 hrs (Urgent SLA)" if urgent_24h else "Priority 48 hr SLA + 1-on-1 call"
        line_items.append(
            {
                "item": "AXIS Pro Private / CRO Pilot (up to 500 samples, ML Panel + Clinical Stats + Docker/API)",
                "regular_price": base_reg,
                "founding_price": base_founding,
            }
        )
        addon_reg_total = 0
        addon_founding_total = 0
    else:
        tier_name = "Custom Cohort Report"
        base_reg = cfg["custom_reg"]
        base_founding = cfg["custom_founding"]
        turnaround = "24 hrs (Urgent)" if urgent_24h else "48–72 hrs (+ 1 revision)"
        line_items.append(
            {
                "item": "Custom Cohort Report (up to 100 samples, Subtyping + DEGs + Enrichr + L1000 + PPI + Audit + PDF)",
                "regular_price": base_reg,
                "founding_price": base_founding,
            }
        )
        addon_reg_total = 0
        addon_founding_total = 0
        if include_biomarker_ml:
            p_reg = cfg["ml_panel"]
            p_fnd = p_reg // 2
            addon_reg_total += p_reg
            addon_founding_total += p_fnd
            line_items.append(
                {
                    "item": "Add-on: Zero-Leakage ML Biomarker Panel (CSV + Portable JSON)",
                    "regular_price": p_reg,
                    "founding_price": p_fnd,
                }
            )
        if include_clinical_stats:
            p_reg = cfg["clinical_stats"]
            p_fnd = p_reg // 2
            addon_reg_total += p_reg
            addon_founding_total += p_fnd
            line_items.append(
                {
                    "item": "Add-on: Clinical Anchoring & Kaplan-Meier Survival Stats",
                    "regular_price": p_reg,
                    "founding_price": p_fnd,
                }
            )

    if urgent_24h:
        p_reg = cfg["urgent_24h"]
        p_fnd = p_reg // 2
        addon_reg_total += p_reg
        addon_founding_total += p_fnd
        line_items.append(
            {
                "item": "Add-on: Urgent 24-Hour Turnaround",
                "regular_price": p_reg,
                "founding_price": p_fnd,
            }
        )

    regular_total = base_reg + addon_reg_total
    final_total = (base_founding + addon_founding_total) if apply_founding_discount else regular_total
    savings = regular_total - final_total

    return {
        "currency": curr,
        "currency_symbol": sym,
        "sample_count": n_samples,
        "recommended_tier": tier_name,
        "regular_total": int(regular_total),
        "final_total": int(final_total),
        "savings": int(savings),
        "discount_applied": bool(apply_founding_discount),
        "turnaround": turnaround,
        "line_items": line_items,
    }


def format_project_brief(form_data: dict, quote: dict) -> str:
    """Generate a structured plain-text Project Scope & Quote Brief ready for email/PI approval."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sym = quote["currency_symbol"]
    items_txt = "\n".join(
        f"  - {li['item']}: {_fmt_price(li['founding_price'] if quote['discount_applied'] else li['regular_price'], sym)}"
        f" (reg. {_fmt_price(li['regular_price'], sym)})"
        for li in quote["line_items"]
    )
    discount_note = "50% Founding Lab Launch Discount (First 5 Labs)" if quote["discount_applied"] else "Standard Pricing"

    lines = [
        "============================================================",
        "TEAM AXIS — RUO PROJECT SCOPE & INSTANT QUOTE BRIEF",
        "============================================================",
        f"Generated:            {ts}",
        f"Contact Name:         {form_data.get('name', '').strip()}",
        f"Contact Email:        {form_data.get('email', '').strip()}",
        f"Organization / Lab:   {form_data.get('organization', '').strip() or 'Not specified'}",
        "",
        "COHORT SCOPE",
        f"  Disease Area:       {form_data.get('disease_area', '')}",
        f"  Data Format:        {form_data.get('data_format', '')}",
        f"  Sample Count:       {quote['sample_count']} samples",
        f"  Notes / GEO ID:     {form_data.get('notes', '').strip() or 'None'}",
        "",
        "RECOMMENDED TIER & DELIVERABLES",
        f"  Recommended Tier:   {quote['recommended_tier']}",
        f"  Pricing Basis:      {discount_note}",
        f"  Est. Turnaround:    {quote['turnaround']}",
        "  Line Items:",
        items_txt,
        "",
        f"  Regular Total:      {_fmt_price(quote['regular_total'], sym)} ({quote['currency']})",
        f"  Estimated Quote:    {_fmt_price(quote['final_total'], sym)} ({quote['currency']})",
        f"  You Save:           {_fmt_price(quote['savings'], sym)}",
        "",
        "RUO ACKNOWLEDGMENT & GOVERNANCE",
        "  Strictly Research Use Only (RUO) — preclinical discovery,",
        "  biomarker research, and clinical-trial stratification only.",
        "  Not for clinical diagnosis, screening, or prescribing.",
        "  Zero-retention RAM-only processing; NDA-ready.",
        f"  Reference Preprint: https://doi.org/{DOI}",
        f"  Booking Contact:    Keshav Sharma ({CONTACT_EMAIL})",
        "============================================================",
    ]
    return "\n".join(lines)


def _read_webhook_url() -> str:
    env_url = os.environ.get("AXIS_INTAKE_WEBHOOK_URL", "").strip()
    if env_url:
        return env_url
    try:
        if "AXIS_INTAKE_WEBHOOK_URL" in st.secrets:
            return str(st.secrets["AXIS_INTAKE_WEBHOOK_URL"]).strip()
    except Exception:
        pass
    return ""


def submit_intake_webhook(payload: dict, timeout: int = 10) -> Tuple[bool, str]:
    """POST project intake payload to optional webhook URL if configured in env/secrets."""
    url = _read_webhook_url()
    if not url:
        return False, "not_configured"
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if 200 <= resp.status_code < 300:
            return True, f"HTTP {resp.status_code}"
        return False, f"Webhook returned HTTP {resp.status_code}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def render_client_intake_section(default_currency: str = "INR") -> None:
    """Render the interactive RUO Quote Estimator & Client Project Intake form."""
    st.markdown(
        '<div class="axis-card" style="border-left:4px solid #00D4FF; padding:16px 20px; '
        'background:linear-gradient(125deg, rgba(10,24,48,0.88) 0%, rgba(6,14,30,0.92) 100%); margin-bottom:12px;">'
        '<div style="font-size:0.70rem; font-weight:800; letter-spacing:0.08em; color:#7CE8FF; margin-bottom:4px;">'
        'INSTANT RUO QUOTE ESTIMATOR • ZERO-FRICTION INTAKE'
        '</div>'
        '<h4 style="margin:0 0 4px 0; color:#F8FAFC;">📋 Instant Quote Estimator &amp; Project Intake</h4>'
        '<p style="margin:0; color:#94A3B8; font-size:0.84rem;">'
        'Configure your cohort scope to calculate an instant 50% Founding Lab quote, then submit via webhook, '
        'pre-filled email, 1-click copyable brief, or downloadable TXT summary for PI/grant approval.'
        '</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    curr = "USD" if str(default_currency).upper().startswith("USD") else "INR"

    # Live scope controls (outside st.form so quote updates instantaneously)
    sc1, sc2 = st.columns([1.35, 1.0])
    with sc1:
        sample_count = st.slider(
            "Estimated Cohort Size (Samples)",
            min_value=10,
            max_value=500,
            value=50,
            step=10,
            key="intake_sample_count",
        )
    with sc2:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        founding_toggle = st.checkbox(
            "Apply 50% Founding Lab Launch Discount (First 5 Labs)",
            value=True,
            key="intake_founding_toggle",
        )

    opt1, opt2, opt3, opt4 = st.columns(4)
    with opt1:
        inc_ml = st.checkbox("Zero-Leakage ML Panel", value=False, key="intake_opt_ml")
    with opt2:
        inc_clin = st.checkbox("Clinical / Survival Stats", value=False, key="intake_opt_clin")
    with opt3:
        inc_docker = st.checkbox("Offline Docker + FastAPI", value=False, key="intake_opt_docker")
    with opt4:
        inc_urgent = st.checkbox("Urgent 24h Turnaround", value=False, key="intake_opt_urgent")

    quote = calculate_ruo_quote(
        sample_count=sample_count,
        currency=curr,
        include_biomarker_ml=inc_ml,
        include_clinical_stats=inc_clin,
        include_docker_api=inc_docker,
        urgent_24h=inc_urgent,
        apply_founding_discount=founding_toggle,
    )
    sym = quote["currency_symbol"]

    # Live Quote Preview Strip (4 glassmorphism metric cells)
    old_span = (
        f'<span style="color:#94A3B8; text-decoration:line-through; font-size:0.95rem;">'
        f'{_fmt_price(quote["regular_total"], sym)}</span>'
        if quote["discount_applied"]
        else f'<span style="color:#CBD5E1; font-size:0.95rem;">Standard</span>'
    )
    st.markdown(
        f'<div style="display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin:8px 0 14px 0;">'
        f'<div style="background:rgba(10,22,44,0.82); border:1px solid rgba(0,212,255,0.34); border-radius:12px; padding:10px 12px;">'
        f'<div style="font-size:0.69rem; color:#7CE8FF; font-weight:700; letter-spacing:0.06em;">RECOMMENDED TIER</div>'
        f'<div style="font-size:0.94rem; color:#F8FAFC; font-weight:700; margin-top:3px;">{quote["recommended_tier"]}</div>'
        f'</div>'
        f'<div style="background:rgba(10,22,44,0.82); border:1px solid rgba(148,163,184,0.24); border-radius:12px; padding:10px 12px;">'
        f'<div style="font-size:0.69rem; color:#94A3B8; font-weight:700; letter-spacing:0.06em;">REGULAR PRICE</div>'
        f'<div style="margin-top:3px;">{old_span}</div>'
        f'</div>'
        f'<div style="background:linear-gradient(135deg, rgba(0,119,182,0.26) 0%, rgba(10,22,44,0.92) 100%); '
        f'border:1px solid #00D4FF; border-radius:12px; padding:10px 12px;">'
        f'<div style="font-size:0.69rem; color:#7CE8FF; font-weight:700; letter-spacing:0.06em;">'
        f'{"FOUNDING LAB PRICE (50% OFF)" if quote["discount_applied"] else "ESTIMATED TOTAL"}</div>'
        f'<div style="font-size:1.30rem; color:#00D4FF; font-weight:800; margin-top:1px;">'
        f'{_fmt_price(quote["final_total"], sym)}</div>'
        f'</div>'
        f'<div style="background:rgba(10,22,44,0.82); border:1px solid rgba(148,163,184,0.24); border-radius:12px; padding:10px 12px;">'
        f'<div style="font-size:0.69rem; color:#94A3B8; font-weight:700; letter-spacing:0.06em;">ESTIMATED TURNAROUND</div>'
        f'<div style="font-size:0.86rem; color:#E2E8F0; font-weight:600; margin-top:3px;">{quote["turnaround"]}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    with st.form("axis_client_intake_form", clear_on_submit=False):
        f1, f2, f3 = st.columns(3)
        with f1:
            name = st.text_input("Researcher / PI Name *", placeholder="Dr. A. Verma")
        with f2:
            email = st.text_input("Institutional Email *", placeholder="name@institute.edu")
        with f3:
            org = st.text_input("Organization / Lab", placeholder="IIT / University / Biotech")

        g1, g2 = st.columns(2)
        with g1:
            disease_area = st.selectbox("Disease Area", DISEASE_AREAS, index=0)
        with g2:
            data_format = st.selectbox("Data Format", DATA_FORMATS, index=0)

        notes = st.text_area(
            "Optional Notes / Public GEO Accession (GSE...)",
            placeholder="e.g., GSE4290 glioma cohort, need drug repurposing targets & 300-DPI figures for submission.",
            height=80,
        )
        submitted = st.form_submit_button(
            "🚀 Generate Quote Brief & Submit Inquiry",
            type="primary",
            width="stretch",
        )

    if submitted:
        name_clean = name.strip()
        email_clean = email.strip()
        if not name_clean:
            st.warning("Please enter your **Researcher / PI Name** before submitting.")
            return
        if not email_clean or "@" not in email_clean or "." not in email_clean.split("@")[-1]:
            st.warning("Please enter a valid **email address** (containing `@` and domain).")
            return

        form_data = {
            "name": name_clean,
            "email": email_clean,
            "organization": org.strip(),
            "disease_area": disease_area,
            "data_format": data_format,
            "notes": notes.strip(),
        }
        brief_text = format_project_brief(form_data, quote)
        webhook_payload = {
            "source": "AXIS_Streamlit_Intake_RUO",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "form": form_data,
            "quote": quote,
            "brief": brief_text,
        }
        ok, status_msg = submit_intake_webhook(webhook_payload)
        st.session_state["axis_last_intake"] = {
            "form": form_data,
            "quote": quote,
            "brief": brief_text,
            "webhook_ok": ok,
            "webhook_status": status_msg,
        }

    saved = st.session_state.get("axis_last_intake")
    if not saved:
        return

    if saved["webhook_ok"]:
        st.success(
            f"Inquiry received via direct webhook ({saved['webhook_status']})! "
            "You can also download or email a copy of your scope brief below."
        )
    elif saved["webhook_status"] == "not_configured":
        st.info(
            "Your **RUO Project Scope & Quote Brief** is ready below. Send it in one click via email, "
            "copy it into webmail, or download the `.txt` summary for PI/grant approval."
        )
    else:
        st.warning(
            f"Direct webhook submission was unavailable ({saved['webhook_status']}). "
            "Please use the 1-click email button or copyable brief below."
        )

    brief = saved["brief"]
    s_quote = saved["quote"]
    s_form = saved["form"]
    subj = f"AXIS RUO Quote Request — {s_quote['recommended_tier']} ({s_form.get('name', 'Lab')})"
    mailto_url = f"mailto:{CONTACT_EMAIL}?subject={url_quote(subj)}&body={url_quote(brief)}"

    act1, act2 = st.columns(2)
    with act1:
        st.link_button(
            "📩 Send Brief via Email (Pre-Filled)",
            mailto_url,
            type="primary",
            width="stretch",
        )
    with act2:
        st.download_button(
            "📥 Download Quote & Scope Summary (TXT)",
            data=brief.encode("utf-8"),
            file_name="AXIS_RUO_Project_Quote_Brief.txt",
            mime="text/plain",
            width="stretch",
            key="intake_dl_txt_btn",
        )

    st.caption("1-click copyable brief (top-right copy icon) for Gmail / Outlook webmail users:")
    st.code(brief, language="text")
