"""
Team AXIS — Interactive NB-GLM Volcano & MA Plot Explorer (Plotly)
Backed by DESeq2-style median-of-ratios Negative Binomial GLM results from 11_nb_glm_deg_l1000.py.
Styled to match AXIS's dark navy (#060B16) and electric cyan (#00D4FF) Biotech SaaS theme.

Strictly Research Use Only (RUO).
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUT_DIR = os.path.join(BASE_DIR, "als_ideathon_outputs")

SUMMARY_CSV = os.path.join(DATA_DIR, "nb_glm_deg_summary.csv")
SG_VS_CTRL_CSV = os.path.join(OUT_DIR, "nb_glm_ALS-SG_DEGs_vs_Control.csv")
OX_VS_CTRL_CSV = os.path.join(OUT_DIR, "nb_glm_ALS-Ox_DEGs_vs_Control.csv")

CYAN = "#00D4FF"
AMBER = "#F59E0B"
SLATE_NS = "#475569"
HIGHLIGHT_WHITE = "#F8FAFC"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"

KEY_L1000_GENES: List[str] = [
    "IFIT1",
    "IFI44L",
    "OAS3",
    "EIF2AK2",
    "RSAD2",
    "HERC5",
    "GP9",
    "MYL9",
    "PTPRF",
]


def _standardize_deg_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize NB-GLM column names to gene, baseMean, log2FoldChange, pvalue, padj."""
    work = df.copy()
    col_map = {}
    for c in work.columns:
        cl = c.strip().lower()
        if cl in {"gene", "symbol", "gene_symbol"}:
            col_map[c] = "gene"
        elif cl == "basemean":
            col_map[c] = "baseMean"
        elif cl in {"log2foldchange", "log2fc"}:
            col_map[c] = "log2FoldChange"
        elif cl in {"pvalue", "pval"}:
            col_map[c] = "pvalue"
        elif cl in {"padj", "fdr"}:
            col_map[c] = "padj"
    work = work.rename(columns=col_map)

    if "gene" not in work.columns:
        fallback = "EntrezGeneID" if "EntrezGeneID" in work.columns else work.columns[0]
        work["gene"] = work[fallback].astype(str)
    if "EntrezGeneID" in work.columns:
        entrez_str = work["EntrezGeneID"].astype(str).str.strip()
        work["gene"] = work["gene"].astype(str).str.strip()
        missing_sym = work["gene"].isin(["", "nan", "NaN", "None"])
        work.loc[missing_sym, "gene"] = entrez_str[missing_sym]
    else:
        work["gene"] = work["gene"].astype(str).str.strip()

    for col, default in [("baseMean", 0.0), ("log2FoldChange", 0.0), ("pvalue", 1.0), ("padj", 1.0)]:
        if col not in work.columns:
            work[col] = default
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(default)

    # Guard against inf / invalid numeric edge cases
    work["baseMean"] = np.clip(np.nan_to_num(work["baseMean"].values, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    work["log2FoldChange"] = np.nan_to_num(work["log2FoldChange"].values, nan=0.0, posinf=0.0, neginf=0.0)
    work["pvalue"] = np.clip(np.nan_to_num(work["pvalue"].values, nan=1.0, posinf=1.0, neginf=1e-300), 1e-300, 1.0)
    work["padj"] = np.clip(np.nan_to_num(work["padj"].values, nan=1.0, posinf=1.0, neginf=1e-300), 1e-300, 1.0)
    return work


def filter_deg_table(
    df: pd.DataFrame,
    fdr_thresh: float = 0.05,
    lfc_thresh: float = 1.0,
    pos_label: str = "ALS-SG Enriched",
    neg_label: str = "ALS-Ox Enriched",
) -> Tuple[pd.DataFrame, dict]:
    """
    Classify NB-GLM DEGs against live FDR and |log2FoldChange| cutoffs.

    Safely clips padj at 1e-300 before computing -log10(padj) to prevent inf/NaN values.

    Returns:
        (classified_df, counts_dict)
    """
    out = _standardize_deg_columns(df)
    padj_clipped = np.clip(out["padj"].values, 1e-300, 1.0)
    out["neg_log10_padj"] = -np.log10(padj_clipped)
    out["log10_baseMean"] = np.log10(np.maximum(out["baseMean"].values, 0.0) + 1.0)

    is_sig = out["padj"] <= float(fdr_thresh)
    is_pos = is_sig & (out["log2FoldChange"] >= float(lfc_thresh))
    is_neg = is_sig & (out["log2FoldChange"] <= -float(lfc_thresh))

    status = np.full(len(out), "Not Significant", dtype=object)
    status[is_pos.values] = pos_label
    status[is_neg.values] = neg_label
    out["Significance"] = status

    n_pos = int(is_pos.sum())
    n_neg = int(is_neg.sum())
    counts = {
        "als_sg_sig": n_pos,
        "als_ox_sig": n_neg,
        "total_sig": n_pos + n_neg,
        "total_genes": int(len(out)),
        "pos_label": pos_label,
        "neg_label": neg_label,
    }
    return out, counts


def _apply_dark_plotly_theme(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=14, color="#F8FAFC"), x=0.01, xanchor="left"),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=height,
        margin=dict(l=52, r=24, t=54, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(6,11,22,0.55)",
            bordercolor="rgba(56,189,248,0.22)",
            borderwidth=1,
            font=dict(size=10),
        ),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)")
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)")
    return fig


def _select_annotation_genes(df: pd.DataFrame, pos_label: str, neg_label: str, highlight_genes: Sequence[str]) -> pd.DataFrame:
    """Choose up to top 8-10 significant genes (balanced pos/neg) plus any user-highlighted genes."""
    top_pos = df[df["Significance"] == pos_label].nsmallest(5, "padj")
    top_neg = df[df["Significance"] == neg_label].nsmallest(4, "padj")
    hl_upper = {str(g).strip().upper() for g in highlight_genes if str(g).strip()}
    hl_df = df[df["gene"].str.upper().isin(hl_upper)]
    combined = pd.concat([top_pos, top_neg, hl_df], ignore_index=True)
    return combined.drop_duplicates(subset=["gene"], keep="first")


def _build_hover_text(sub: pd.DataFrame) -> List[str]:
    return [
        f"<b>{g}</b><br>"
        f"Log2FC: {lfc:+.3f}<br>"
        f"BaseMean: {bm:,.1f}<br>"
        f"Adj. P (FDR): {padj:.3e}"
        for g, lfc, bm, padj in zip(sub["gene"], sub["log2FoldChange"], sub["baseMean"], sub["padj"])
    ]


def build_volcano_fig(
    df: pd.DataFrame,
    fdr_thresh: float,
    lfc_thresh: float,
    highlight_genes: Sequence[str],
    pos_label: str = "ALS-SG Enriched",
    neg_label: str = "ALS-Ox Enriched",
    pos_color: str = CYAN,
    neg_color: str = AMBER,
) -> go.Figure:
    """Build interactive dark-theme Plotly Volcano Plot (Log2FC vs. -log10(Adj. P))."""
    fig = go.Figure()

    for label, color, size, opacity in [
        ("Not Significant", SLATE_NS, 4.5, 0.48),
        (neg_label, neg_color, 6.8, 0.88),
        (pos_label, pos_color, 6.8, 0.88),
    ]:
        sub = df[df["Significance"] == label]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["log2FoldChange"],
                y=sub["neg_log10_padj"],
                mode="markers",
                name=f"{label} ({len(sub)})",
                marker=dict(color=color, size=size, opacity=opacity, line=dict(width=0)),
                text=_build_hover_text(sub),
                hovertemplate="%{text}<extra></extra>",
            )
        )

    # Highlighted user genes with crisp ring & annotation
    hl_upper = {str(g).strip().upper() for g in highlight_genes if str(g).strip()}
    if hl_upper:
        hl_sub = df[df["gene"].str.upper().isin(hl_upper)]
        if not hl_sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=hl_sub["log2FoldChange"],
                    y=hl_sub["neg_log10_padj"],
                    mode="markers",
                    name="Highlighted",
                    marker=dict(
                        color="rgba(0,0,0,0)",
                        size=12,
                        line=dict(color=HIGHLIGHT_WHITE, width=1.8),
                    ),
                    text=_build_hover_text(hl_sub),
                    hovertemplate="%{text}<extra></extra>",
                )
            )

    # Add non-crowded text labels for top key genes + highlighted genes
    annot_df = _select_annotation_genes(df, pos_label, neg_label, highlight_genes)
    for _, row in annot_df.iterrows():
        is_hl = str(row["gene"]).upper() in hl_upper
        fig.add_annotation(
            x=float(row["log2FoldChange"]),
            y=float(row["neg_log10_padj"]),
            text=f"<b>{row['gene']}</b>" if is_hl else str(row["gene"]),
            showarrow=True,
            arrowhead=0,
            arrowcolor="rgba(226,232,240,0.45)",
            arrowwidth=0.8,
            ax=0,
            ay=-14,
            font=dict(size=9.5 if is_hl else 8.5, color=HIGHLIGHT_WHITE if is_hl else "#CBD5E1"),
        )

    # Threshold lines
    y_thr = -np.log10(max(float(fdr_thresh), 1e-300))
    fig.add_hline(y=y_thr, line_dash="dash", line_color="rgba(226,232,240,0.48)", line_width=1.0)
    fig.add_vline(x=float(lfc_thresh), line_dash="dash", line_color="rgba(0,212,255,0.48)", line_width=1.0)
    fig.add_vline(x=-float(lfc_thresh), line_dash="dash", line_color="rgba(245,158,11,0.48)", line_width=1.0)

    fig.update_xaxes(title_text="Log2 Fold Change")
    fig.update_yaxes(title_text="-log10 (Adj. P-value)")
    return _apply_dark_plotly_theme(fig, "Volcano Plot — Differential Expression", height=450)


def build_ma_fig(
    df: pd.DataFrame,
    lfc_thresh: float,
    highlight_genes: Sequence[str],
    pos_label: str = "ALS-SG Enriched",
    neg_label: str = "ALS-Ox Enriched",
    pos_color: str = CYAN,
    neg_color: str = AMBER,
) -> go.Figure:
    """Build interactive dark-theme Plotly MA Plot (log10(BaseMean + 1) vs. Log2FC)."""
    fig = go.Figure()

    for label, color, size, opacity in [
        ("Not Significant", SLATE_NS, 4.5, 0.48),
        (neg_label, neg_color, 6.8, 0.88),
        (pos_label, pos_color, 6.8, 0.88),
    ]:
        sub = df[df["Significance"] == label]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["log10_baseMean"],
                y=sub["log2FoldChange"],
                mode="markers",
                name=f"{label} ({len(sub)})",
                marker=dict(color=color, size=size, opacity=opacity, line=dict(width=0)),
                text=_build_hover_text(sub),
                hovertemplate="%{text}<extra></extra>",
            )
        )

    hl_upper = {str(g).strip().upper() for g in highlight_genes if str(g).strip()}
    if hl_upper:
        hl_sub = df[df["gene"].str.upper().isin(hl_upper)]
        if not hl_sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=hl_sub["log10_baseMean"],
                    y=hl_sub["log2FoldChange"],
                    mode="markers",
                    name="Highlighted",
                    marker=dict(
                        color="rgba(0,0,0,0)",
                        size=12,
                        line=dict(color=HIGHLIGHT_WHITE, width=1.8),
                    ),
                    text=_build_hover_text(hl_sub),
                    hovertemplate="%{text}<extra></extra>",
                )
            )

    fig.add_hline(y=0.0, line_dash="solid", line_color="rgba(226,232,240,0.5)", line_width=1.0)
    fig.add_hline(y=float(lfc_thresh), line_dash="dash", line_color="rgba(0,212,255,0.45)", line_width=1.0)
    fig.add_hline(y=-float(lfc_thresh), line_dash="dash", line_color="rgba(245,158,11,0.45)", line_width=1.0)

    fig.update_xaxes(title_text="log10 (BaseMean + 1)")
    fig.update_yaxes(title_text="Log2 Fold Change")
    return _apply_dark_plotly_theme(fig, "MA Plot — Abundance vs. Fold Change Stability", height=450)


@st.cache_data
def _load_deg_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def render_deg_explorer(key_prefix: str = "deg") -> None:
    """Render the interactive NB-GLM Volcano & MA Plot Explorer inside Streamlit."""
    available_contrasts: Dict[str, Tuple[str, str, str, str, str]] = {}
    if os.path.exists(SUMMARY_CSV):
        available_contrasts["ALS-SG vs. ALS-Ox (Direct Δlog2FC · 2,998 genes)"] = (
            SUMMARY_CSV,
            "ALS-SG Enriched",
            "ALS-Ox Enriched",
            CYAN,
            AMBER,
        )
    if os.path.exists(SG_VS_CTRL_CSV):
        available_contrasts["ALS-SG vs. Controls (3,500 genes)"] = (
            SG_VS_CTRL_CSV,
            "ALS-SG Enriched",
            "Down vs. Control",
            CYAN,
            AMBER,
        )
    if os.path.exists(OX_VS_CTRL_CSV):
        available_contrasts["ALS-Ox vs. Controls (3,500 genes)"] = (
            OX_VS_CTRL_CSV,
            "ALS-Ox Enriched",
            "Down vs. Control",
            AMBER,
            CYAN,
        )

    if not available_contrasts:
        st.warning("NB-GLM DEG summary files not found. Run `11_nb_glm_deg_l1000.py` first.")
        return

    st.caption(
        "DESeq2-style median-of-ratios Negative Binomial GLM differential expression explorer "
        "(`11_nb_glm_deg_l1000.py`) — strictly Research Use Only (RUO)."
    )

    contrast_label = st.selectbox(
        "Select NB-GLM Contrast:",
        options=list(available_contrasts.keys()),
        index=0,
        key=f"{key_prefix}_contrast",
    )
    csv_path, pos_label, neg_label, pos_color, neg_color = available_contrasts[contrast_label]
    raw_df = _load_deg_csv(csv_path)

    # Top interactive filter bar
    f_col1, f_col2, f_col3 = st.columns([1.0, 1.0, 1.6])
    with f_col1:
        fdr_thresh = st.slider(
            "Adj. P-value (FDR)",
            min_value=0.001,
            max_value=0.25,
            value=0.05,
            step=0.001,
            format="%.3f",
            key=f"{key_prefix}_fdr",
        )
    with f_col2:
        lfc_thresh = st.slider(
            "|Log2 Fold Change|",
            min_value=0.25,
            max_value=3.0,
            value=1.0,
            step=0.05,
            format="%.2f",
            key=f"{key_prefix}_lfc",
        )

    filtered_df, counts = filter_deg_table(
        raw_df,
        fdr_thresh=fdr_thresh,
        lfc_thresh=lfc_thresh,
        pos_label=pos_label,
        neg_label=neg_label,
    )

    all_genes_sorted = sorted(filtered_df["gene"].astype(str).unique().tolist())
    default_opts = [g for g in KEY_L1000_GENES if g in all_genes_sorted]
    ordered_opts = default_opts + [g for g in all_genes_sorted if g not in default_opts]
    with f_col3:
        highlight_genes = st.multiselect(
            "Highlight / Search Genes (LINCS L1000 & custom):",
            options=ordered_opts,
            default=default_opts[:3],
            key=f"{key_prefix}_highlight_{csv_path}",
        )

    # 3-card dynamic KPI row
    k1, k2, k3 = st.columns(3)
    k1.metric(
        f"{pos_label} DEGs",
        f"{counts['als_sg_sig']}",
        f"Log2FC ≥ +{lfc_thresh:.2f} · FDR ≤ {fdr_thresh:.3f}",
    )
    k2.metric(
        f"{neg_label} DEGs",
        f"{counts['als_ox_sig']}",
        f"Log2FC ≤ -{lfc_thresh:.2f} · FDR ≤ {fdr_thresh:.3f}",
    )
    k3.metric(
        "Total Genes Passing Filter",
        f"{counts['total_sig']}",
        f"of {counts['total_genes']:,} tested genes",
    )

    # Side-by-side Plotly Volcano & MA plots
    p_left, p_right = st.columns(2)
    with p_left:
        volcano_fig = build_volcano_fig(
            filtered_df, fdr_thresh, lfc_thresh, highlight_genes, pos_label, neg_label, pos_color, neg_color
        )
        st.plotly_chart(volcano_fig, use_container_width=True, key=f"{key_prefix}_volcano")
    with p_right:
        ma_fig = build_ma_fig(
            filtered_df, lfc_thresh, highlight_genes, pos_label, neg_label, pos_color, neg_color
        )
        st.plotly_chart(ma_fig, use_container_width=True, key=f"{key_prefix}_ma")

    # Sortable filtered DEG table + 1-click CSV export
    sig_only_df = filtered_df[filtered_df["Significance"] != "Not Significant"].sort_values("padj", ascending=True)
    export_cols = ["gene", "baseMean", "log2FoldChange", "pvalue", "padj", "neg_log10_padj", "Significance"]
    display_df = sig_only_df[export_cols].copy() if not sig_only_df.empty else filtered_df[export_cols].head(50).copy()

    tbl_label = (
        f"Filtered Significant NB-GLM DEGs ({len(sig_only_df)} genes)"
        if not sig_only_df.empty
        else "No genes met cutoff — showing top 50 by Adj. P-value"
    )
    with st.expander(f"📋 {tbl_label}", expanded=False):
        st.dataframe(display_df, width="stretch")
        st.download_button(
            "📥 Export Filtered NB-GLM DEGs (CSV)",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name="AXIS_Filtered_NB_GLM_DEGs.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv_dl",
        )
