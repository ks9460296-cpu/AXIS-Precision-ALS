"""
Team AXIS — Live LINCS L1000 Signature-Reversal Drug Repurposing Engine for AXIS Universal
Screens any discovered molecular subtype against Enrichr's LINCS_L1000_Chem_Pert_down
and LINCS_L1000_Chem_Pert_up perturbation libraries in real time with caching, retries,
compound parsing/deduplication, dark-theme Plotly charts, and CSV export.

Styled to match AXIS's dark navy (#060B16) and electric cyan (#00D4FF) Biotech SaaS theme.
Strictly Research Use Only (RUO) — In silico signature-reversal hypotheses only; requires wet-lab validation.
"""

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from universal_pathways import _fetch_enrichr_impl, clean_gene_symbols

L1000_DOWN_LIB = "LINCS_L1000_Chem_Pert_down"
L1000_UP_LIB = "LINCS_L1000_Chem_Pert_up"

MODE_LABELS: Dict[str, str] = {
    "reverse_up": "Reverse Upregulated Signature (Recommended)",
    "restore_down": "Restore Downregulated Signature",
    "up_vs_down": "Dual-Direction Reversal (Combined)",
}

RESULT_COLUMNS: List[str] = [
    "Rank",
    "Compound",
    "Cell_Line",
    "Timepoint",
    "Dose",
    "Direction",
    "Combined_Score",
    "P_value",
    "Adj_P_value",
    "Overlap",
    "Overlap_Genes",
    "Evidence_Tier",
]

TIER_SIG = "FDR < 0.05 (Significant)"
TIER_EXP = "Exploratory (Adj. P >= 0.05)"

CYAN = "#00D4FF"
AMBER = "#F59E0B"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"

# Standard Enrichr LINCS L1000 format:
#   "LJP005 MDAMB231 24H-AS-601245-1.11"
#   "CPC001 HCC515 24H-jak3 inhibitor i-10.0"
#   "LJP006 MCF10A 3H-HG-5-88-01-0.04"
_L1000_STD_RE = re.compile(
    r"^[A-Za-z0-9_]+\s+"
    r"(?P<cell>[A-Za-z0-9._-]+)\s+"
    r"(?P<time>\d+(?:\.\d+)?[HhDdMm])-"
    r"(?P<compound>.+?)-"
    r"(?P<dose>[0-9]+(?:\.[0-9]+)?(?:\s*[uUnNmMpP\u00b5]?[mM])?)$"
)
_L1000_NODOSE_RE = re.compile(
    r"^[A-Za-z0-9_]+\s+"
    r"(?P<cell>[A-Za-z0-9._-]+)\s+"
    r"(?P<time>\d+(?:\.\d+)?[HhDdMm])-"
    r"(?P<compound>.+)$"
)


def _empty_drug_df() -> pd.DataFrame:
    return pd.DataFrame(columns=RESULT_COLUMNS)


def parse_l1000_term(raw_term: str) -> dict:
    """
    Parse an Enrichr LINCS L1000 perturbation string into structured metadata.

    Handles compounds containing hyphens and spaces (e.g.,
    'LJP005 MDAMB231 24H-AS-601245-1.11' and 'CPC001 HCC515 24H-jak3 inhibitor i-10.0')
    with safe fallbacks for non-standard formats.
    """
    raw = str(raw_term).strip() if raw_term is not None else ""
    if not raw:
        return {
            "Compound": "Unknown",
            "Cell_Line": "Unknown",
            "Timepoint": "Unknown",
            "Dose": "Unknown",
            "Raw_Perturbation": "",
        }

    m = _L1000_STD_RE.match(raw)
    if m:
        return {
            "Compound": m.group("compound").strip(),
            "Cell_Line": m.group("cell").strip(),
            "Timepoint": m.group("time").strip().upper(),
            "Dose": m.group("dose").strip(),
            "Raw_Perturbation": raw,
        }

    m2 = _L1000_NODOSE_RE.match(raw)
    if m2:
        return {
            "Compound": m2.group("compound").strip(),
            "Cell_Line": m2.group("cell").strip(),
            "Timepoint": m2.group("time").strip().upper(),
            "Dose": "N/A",
            "Raw_Perturbation": raw,
        }

    # Safe fallback for underscore/hyphen-delimited or unusual strings
    parts = raw.split()
    if len(parts) >= 3 and "-" in parts[2]:
        tail = " ".join(parts[2:])
        segs = tail.split("-")
        timepoint = segs[0].strip().upper() if segs else "Unknown"
        if len(segs) >= 3:
            compound = "-".join(segs[1:-1]).strip() or raw
            dose = segs[-1].strip() or "N/A"
        elif len(segs) == 2:
            compound = segs[1].strip() or raw
            dose = "N/A"
        else:
            compound = tail
            dose = "N/A"
        return {
            "Compound": compound,
            "Cell_Line": parts[1].strip(),
            "Timepoint": timepoint,
            "Dose": dose,
            "Raw_Perturbation": raw,
        }

    return {
        "Compound": raw,
        "Cell_Line": "Unknown",
        "Timepoint": "Unknown",
        "Dose": "N/A",
        "Raw_Perturbation": raw,
    }


def _normalize_mode(mode: str) -> str:
    m = str(mode).strip().lower()
    if m in {"reverse_up", "up", "reverse upregulated signature (recommended)", "reverse upregulated signature"}:
        return "reverse_up"
    if m in {"restore_down", "down", "restore downregulated signature"}:
        return "restore_down"
    return "up_vs_down"


def _enrichment_df_to_drug_rows(df: pd.DataFrame, direction_tag: str) -> List[dict]:
    if df is None or df.empty:
        return []
    rows = []
    for _, r in df.iterrows():
        meta = parse_l1000_term(str(r.get("Term", "")))
        adj_p = float(np.clip(np.nan_to_num(float(r.get("Adj_P_value", 1.0)), nan=1.0), 1e-300, 1.0))
        pval = float(np.clip(np.nan_to_num(float(r.get("P_value", 1.0)), nan=1.0), 1e-300, 1.0))
        comb = float(np.nan_to_num(float(r.get("Combined_Score", 0.0)), nan=0.0, posinf=0.0, neginf=0.0))
        rows.append(
            {
                "Compound": meta["Compound"],
                "Cell_Line": meta["Cell_Line"],
                "Timepoint": meta["Timepoint"],
                "Dose": meta["Dose"],
                "Direction": direction_tag,
                "Combined_Score": comb,
                "P_value": pval,
                "Adj_P_value": adj_p,
                "Overlap": str(r.get("Overlap", "0")),
                "Overlap_Genes": str(r.get("Genes", "")),
                "Evidence_Tier": TIER_SIG if adj_p < 0.05 else TIER_EXP,
            }
        )
    return rows


def _finalize_drug_df(rows: List[dict], deduplicate: bool, top_n: int) -> pd.DataFrame:
    if not rows:
        return _empty_drug_df()

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["Adj_P_value", "Combined_Score", "P_value"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    if deduplicate:
        df["_cmp_key"] = df["Compound"].astype(str).str.strip().str.lower()
        df = df.drop_duplicates(subset=["_cmp_key"], keep="first").drop(columns=["_cmp_key"])

    df = df.head(max(1, int(top_n))).reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df[RESULT_COLUMNS]


def _fetch_l1000_impl(
    up_key: Tuple[str, ...],
    down_key: Tuple[str, ...],
    norm_mode: str,
    top_n: int = 20,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    fetch_k = max(int(top_n) * 3, 60)
    combined_rows: List[dict] = []
    warnings: List[str] = []

    if norm_mode in {"reverse_up", "up_vs_down"}:
        if up_key:
            res_up, w_up = _fetch_enrichr_impl(
                genes_key=up_key,
                libraries=(L1000_DOWN_LIB,),
                top_n=fetch_k,
                timeout=15,
            )
            warnings.extend(w_up)
            combined_rows.extend(
                _enrichment_df_to_drug_rows(res_up.get(L1000_DOWN_LIB), "Suppresses Up-DEGs")
            )
        elif norm_mode == "reverse_up":
            warnings.append("No valid upregulated HGNC symbols available for LINCS L1000 query.")

    if norm_mode in {"restore_down", "up_vs_down"}:
        if down_key:
            res_dn, w_dn = _fetch_enrichr_impl(
                genes_key=down_key,
                libraries=(L1000_UP_LIB,),
                top_n=fetch_k,
                timeout=15,
            )
            warnings.extend(w_dn)
            combined_rows.extend(
                _enrichment_df_to_drug_rows(res_dn.get(L1000_UP_LIB), "Restores Down-DEGs")
            )
        elif norm_mode == "restore_down":
            warnings.append("No valid downregulated HGNC symbols available for LINCS L1000 query.")

    return _finalize_drug_df(combined_rows, deduplicate=deduplicate, top_n=top_n), warnings


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_l1000_query(
    up_key: Tuple[str, ...],
    down_key: Tuple[str, ...],
    norm_mode: str,
    top_n: int = 20,
    deduplicate: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    return _fetch_l1000_impl(
        up_key=up_key,
        down_key=down_key,
        norm_mode=norm_mode,
        top_n=top_n,
        deduplicate=deduplicate,
    )


def query_l1000_reversal(
    up_genes: Sequence[str],
    down_genes: Optional[Sequence[str]] = None,
    mode: str = "up_vs_down",
    top_n: int = 20,
    deduplicate: bool = True,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Screen upregulated and/or downregulated cluster signatures against Enrichr LINCS L1000.

    Modes:
      - 'reverse_up' / 'Reverse Upregulated Signature (Recommended)': up_genes -> Chem_Pert_down
      - 'restore_down' / 'Restore Downregulated Signature': down_genes -> Chem_Pert_up
      - 'up_vs_down' / 'Dual-Direction Reversal (Combined)': runs both & merges by Adj. P / Combined Score
    """
    up_key = tuple(clean_gene_symbols(up_genes or []))
    down_key = tuple(clean_gene_symbols(down_genes or []))
    norm_mode = _normalize_mode(mode)
    if use_cache:
        df, _ = _cached_l1000_query(up_key, down_key, norm_mode, int(top_n), bool(deduplicate))
    else:
        df, _ = _fetch_l1000_impl(up_key, down_key, norm_mode, int(top_n), bool(deduplicate))
    return df


def _build_l1000_bar_fig(df: pd.DataFrame, max_bars: int = 12) -> go.Figure:
    plot_df = df.head(max_bars).copy().iloc[::-1].reset_index(drop=True)
    y_labels = [
        f"{row['Compound']} ({row['Cell_Line']})"
        if len(str(row["Compound"])) <= 26
        else f"{str(row['Compound'])[:25]}… ({row['Cell_Line']})"
        for _, row in plot_df.iterrows()
    ]
    colors = [CYAN if tier == TIER_SIG else AMBER for tier in plot_df["Evidence_Tier"]]

    hover_text = [
        (
            f"<b>{row['Compound']}</b><br>"
            f"Direction: {row['Direction']}<br>"
            f"Cell Line: {row['Cell_Line']} ({row['Timepoint']})<br>"
            f"Dose: {row['Dose']}<br>"
            f"Combined Score: {row['Combined_Score']:.2f}<br>"
            f"Adj. P-value: {row['Adj_P_value']:.3e}<br>"
            f"Tier: {row['Evidence_Tier']}<br>"
            f"Overlap ({row['Overlap']}): {str(row['Overlap_Genes'])[:120]}"
            f"{'…' if len(str(row['Overlap_Genes'])) > 120 else ''}"
        )
        for _, row in plot_df.iterrows()
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=plot_df["Combined_Score"],
            y=y_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.20)", width=0.6)),
            text=[f"{v:.1f}" for v in plot_df["Combined_Score"]],
            textposition="outside",
            textfont=dict(size=10, color="#CBD5E1"),
            customdata=hover_text,
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Bar(x=[None], y=[None], orientation="h", marker=dict(color=CYAN), name=TIER_SIG, showlegend=True)
    )
    fig.add_trace(
        go.Bar(x=[None], y=[None], orientation="h", marker=dict(color=AMBER), name=TIER_EXP, showlegend=True)
    )

    x_max = float(plot_df["Combined_Score"].max()) if not plot_df.empty else 1.0
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"Top {len(plot_df)} LINCS L1000 Signature-Reversal Candidates",
            font=dict(size=14, color="#F8FAFC"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=max(360, 34 * len(plot_df) + 115),
        margin=dict(l=20, r=56, t=58, b=48),
        barmode="overlay",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(6,11,22,0.45)",
            bordercolor="rgba(56,189,248,0.22)",
            borderwidth=1,
            font=dict(size=10.5),
        ),
    )
    fig.update_xaxes(
        title_text="Enrichr Combined Score",
        range=[0, max(x_max * 1.18, 1.0)],
        gridcolor=GRID_COLOR,
        zerolinecolor="rgba(148,163,184,0.28)",
    )
    fig.update_yaxes(automargin=True, gridcolor="rgba(0,0,0,0)")
    return fig


def _extract_top_hgnc(cdf: pd.DataFrame, direction: str, limit: int) -> List[str]:
    if cdf is None or cdf.empty:
        return []
    sub = cdf[cdf["Log2FC"] > 0] if direction == "up" else cdf[cdf["Log2FC"] < 0]
    out: List[str] = []
    seen = set()
    for raw in sub["Gene"].tolist():
        sym = str(raw).strip().upper()
        if not sym or sym.isdigit() or sym in {"NAN", "NONE", "NA", "NULL"} or sym in seen:
            continue
        seen.add(sym)
        out.append(sym)
        if len(out) >= limit:
            break
    return out


def render_universal_drug_section(universal_results: Optional[dict] = None) -> None:
    """Render live LINCS L1000 signature-reversal drug repurposing UI inside AXIS Universal."""
    results = universal_results if universal_results is not None else st.session_state.get("universal_results")
    if not results or "markers_by_cluster" not in results:
        st.info("Run AXIS Universal subtyping above to unlock live LINCS L1000 drug repurposing.")
        return

    markers_by_cluster = results.get("markers_by_cluster", {})
    cluster_names = list(markers_by_cluster.keys())
    if not cluster_names:
        st.info("No clusters with marker genes are available for signature-reversal screening.")
        return

    st.caption(
        "Screens subtype-specific marker signatures in real time against Enrichr's "
        "`LINCS_L1000_Chem_Pert_down` and `LINCS_L1000_Chem_Pert_up` perturbation libraries (1-hour cache)."
    )

    c1, c2, c3, c4 = st.columns([0.95, 1.55, 1.05, 0.95])
    with c1:
        selected_cluster = st.selectbox(
            "Target Cluster",
            options=cluster_names,
            key="universal_drug_cluster",
        )
    with c2:
        selected_mode_label = st.selectbox(
            "Reversal Mode",
            options=list(MODE_LABELS.values()),
            index=0,
            key="universal_drug_mode",
        )
    with c3:
        top_n_genes = st.slider(
            "Top-N Signature Genes",
            min_value=30,
            max_value=200,
            value=100,
            step=10,
            key="universal_drug_topn_genes",
        )
    with c4:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        dedup_flag = st.checkbox(
            "Deduplicate by Compound",
            value=True,
            key="universal_drug_dedup",
            help="Keeps the strongest statistical hit per unique compound across cell lines/doses.",
        )

    cdf = markers_by_cluster.get(selected_cluster, pd.DataFrame())
    up_genes = _extract_top_hgnc(cdf, "up", top_n_genes)
    down_genes = _extract_top_hgnc(cdf, "down", top_n_genes)
    norm_mode = _normalize_mode(selected_mode_label)

    ready_count = (
        len(up_genes)
        if norm_mode == "reverse_up"
        else len(down_genes)
        if norm_mode == "restore_down"
        else len(up_genes) + len(down_genes)
    )

    btn_col, info_col = st.columns([1.35, 2.15])
    with btn_col:
        run_btn = st.button(
            "💊 Run Live LINCS L1000 Drug Screen",
            type="primary",
            width="stretch",
            key="universal_drug_run_btn",
            disabled=(ready_count < 5),
        )
    with info_col:
        st.caption(
            f"Prepared **{len(up_genes)}** up-regulated and **{len(down_genes)}** down-regulated HGNC symbols "
            f"from `{selected_cluster}` (BH FDR-ranked)."
        )

    if run_btn:
        up_key = tuple(sorted(set(up_genes)))
        down_key = tuple(sorted(set(down_genes)))
        with st.spinner(f"Screening LINCS L1000 perturbations for {selected_cluster}..."):
            drug_df, drug_warnings = _cached_l1000_query(
                up_key=up_key,
                down_key=down_key,
                norm_mode=norm_mode,
                top_n=20,
                deduplicate=dedup_flag,
            )

        st.session_state["universal_drugs"] = {
            "cluster": selected_cluster,
            "mode_label": selected_mode_label,
            "mode": norm_mode,
            "deduplicated": dedup_flag,
            "n_up_submitted": len(up_key) if norm_mode != "restore_down" else 0,
            "n_down_submitted": len(down_key) if norm_mode != "reverse_up" else 0,
            "df": drug_df,
            "warnings": drug_warnings,
            "cohort_label": results.get("cohort_label", "AXIS Universal Cohort"),
        }

    saved = st.session_state.get("universal_drugs")
    if not saved:
        st.info(
            "Click **💊 Run Live LINCS L1000 Drug Screen** to query signature-reversal candidates "
            "(never auto-fired on page load to keep startup fast)."
        )
        return

    for warn_msg in saved.get("warnings", []):
        st.warning(warn_msg)

    drug_df: pd.DataFrame = saved.get("df", _empty_drug_df())
    if drug_df.empty:
        st.warning("No LINCS L1000 candidates were returned for this query.")
        return

    n_sig = int((drug_df["Evidence_Tier"] == TIER_SIG).sum())
    top_row = drug_df.iloc[0]

    k1, k2, k3 = st.columns(3)
    k1.metric("FDR-Significant Candidates (<0.05)", f"{n_sig} / {len(drug_df)}")
    k2.metric("Top Compound", str(top_row["Compound"]), f"{top_row['Cell_Line']} • {top_row['Dose']}")
    k3.metric(
        "Best Combined Score / Adj. P",
        f"{float(top_row['Combined_Score']):.1f}",
        f"Adj. p = {float(top_row['Adj_P_value']):.2e}",
    )

    st.caption(
        f"Showing top **{len(drug_df)}** compounds for **{saved['cluster']}** ({saved['mode_label']}) • "
        f"Cohort: `{saved['cohort_label']}`"
    )

    st.plotly_chart(_build_l1000_bar_fig(drug_df, max_bars=12), use_container_width=True)

    st.dataframe(
        drug_df.style.format(
            {
                "Combined_Score": "{:.2f}",
                "P_value": "{:.3e}",
                "Adj_P_value": "{:.3e}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "📥 Export LINCS L1000 Drug Candidates (CSV)",
        data=drug_df.to_csv(index=False).encode("utf-8"),
        file_name=f"axis_universal_l1000_{saved['cluster']}.csv",
        mime="text/csv",
        width="stretch",
        key="universal_drug_export_csv",
    )

    st.caption(
        "⚠️ **Research Use Only (RUO):** In silico signature-reversal hypotheses only; requires wet-lab validation. "
        "Not for clinical prescribing or consumer use."
    )
