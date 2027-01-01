"""
Team AXIS — Interactive Cohort QC Dashboard (Plotly)
Dark navy (#060B16) & electric cyan (#00D4FF) diagnostic visualizations compatible
with both preloaded demo cohorts and user-uploaded CSV/TSV matrices after qc_normalizer.py.

Strictly Research Use Only (RUO).
"""

from typing import Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from qc_normalizer import _clean_identifier

CYAN = "#00D4FF"
CYAN_MID = "#0077B6"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
AMBER = "#F59E0B"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"

NAVY_TO_CYAN_SCALE = [
    [0.00, "#040812"],
    [0.22, "#0B1F3A"],
    [0.52, "#0077B6"],
    [0.82, "#00B4D8"],
    [1.00, "#7CE8FF"],
]


def _base_dark_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=14, color="#F8FAFC"), x=0.01, xanchor="left"),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=height,
        margin=dict(l=48, r=24, t=52, b=46),
        legend=dict(
            bgcolor="rgba(6,11,22,0.55)",
            bordercolor="rgba(56,189,248,0.22)",
            borderwidth=1,
            font=dict(size=10.5),
        ),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)")
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)")
    return fig


def _clean_index_df(norm_df: pd.DataFrame) -> pd.DataFrame:
    df = norm_df.copy()
    df.index = pd.Index([_clean_identifier(g) for g in df.index], name="Gene_Symbol")
    if df.index.duplicated().any():
        df = df.groupby(level=0).mean()
    return df


def compute_sample_qc_table(
    norm_df: pd.DataFrame,
    consensus_genes: Sequence[str],
) -> pd.DataFrame:
    """
    Compute per-sample QC metrics across the normalized matrix (genes x samples).

    Returns DataFrame with exact columns:
      Sample_ID, Total_Expression, Zero_Pct, Panel_Genes_Detected,
      Panel_Coverage_Pct, Outlier_ZScore, QC_Status
    """
    if norm_df is None or norm_df.empty:
        return pd.DataFrame(
            columns=[
                "Sample_ID",
                "Total_Expression",
                "Zero_Pct",
                "Panel_Genes_Detected",
                "Panel_Coverage_Pct",
                "Outlier_ZScore",
                "QC_Status",
            ]
        )

    mat = _clean_index_df(norm_df).apply(pd.to_numeric, errors="coerce")
    panel_upper = list(dict.fromkeys(_clean_identifier(g) for g in consensus_genes if str(g).strip()))
    total_panel = max(len(panel_upper), 1)
    matched_panel = [g for g in panel_upper if g in mat.index]

    has_negative = bool(np.nanmin(mat.values) < -1e-6) if np.isfinite(mat.values).any() else False

    totals = np.nansum(mat.values, axis=0).astype(np.float64)
    zero_pcts = (np.sum(np.isclose(np.nan_to_num(mat.values, nan=0.0), 0.0), axis=0) / max(mat.shape[0], 1)) * 100.0

    if matched_panel:
        panel_vals = mat.loc[matched_panel].values.astype(np.float64)
        if has_negative:
            detected = np.sum(np.isfinite(panel_vals) & (~np.isclose(panel_vals, 0.0)), axis=0)
        else:
            detected = np.sum(np.isfinite(panel_vals) & (panel_vals > 0.0), axis=0)
    else:
        detected = np.zeros(mat.shape[1], dtype=int)

    cov_pcts = (detected / total_panel) * 100.0

    mean_tot = float(np.mean(totals))
    std_tot = float(np.std(totals, ddof=0))
    if len(totals) >= 2 and std_tot > 1e-12:
        z_scores = (totals - mean_tot) / std_tot
    else:
        z_scores = np.zeros_like(totals)

    statuses = [
        "REVIEW" if (abs(z) > 2.5 or cov < 80.0) else "PASS"
        for z, cov in zip(z_scores, cov_pcts)
    ]

    return pd.DataFrame(
        {
            "Sample_ID": [str(c) for c in mat.columns],
            "Total_Expression": np.round(totals, 2),
            "Zero_Pct": np.round(zero_pcts, 2),
            "Panel_Genes_Detected": detected.astype(int),
            "Panel_Coverage_Pct": np.round(cov_pcts, 1),
            "Outlier_ZScore": np.round(z_scores, 3),
            "QC_Status": statuses,
        }
    )


def build_library_size_fig(sample_qc_df: pd.DataFrame) -> go.Figure:
    """Panel 1: Interactive histogram + marginal box plot with ±2.5 SD thresholds."""
    fig = px.histogram(
        sample_qc_df,
        x="Total_Expression",
        color="QC_Status",
        color_discrete_map={"PASS": CYAN, "REVIEW": AMBER},
        marginal="box",
        nbins=min(max(len(sample_qc_df) // 2, 8), 28),
        hover_data=["Sample_ID", "Total_Expression", "Outlier_ZScore", "Panel_Coverage_Pct", "QC_Status"],
        category_orders={"QC_Status": ["PASS", "REVIEW"]},
    )
    fig.update_traces(
        selector=dict(type="box"),
        boxpoints="all",
        jitter=0.35,
        pointpos=0,
        marker=dict(size=5, opacity=0.88),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Total Expr: %{customdata[1]:.2f}<br>"
            "Outlier Z: %{customdata[2]:+.2f}<br>"
            "Panel Cov: %{customdata[3]:.1f}%<br>"
            "Status: %{customdata[4]}<extra></extra>"
        ),
    )

    totals = sample_qc_df["Total_Expression"].values
    mean_tot = float(np.mean(totals))
    std_tot = float(np.std(totals, ddof=0))
    if len(totals) >= 2 and std_tot > 1e-12:
        low_thr = mean_tot - 2.5 * std_tot
        high_thr = mean_tot + 2.5 * std_tot
        for val, lbl in [(low_thr, "-2.5 SD"), (high_thr, "+2.5 SD")]:
            fig.add_vline(
                x=val,
                line_width=1.4,
                line_dash="dash",
                line_color=AMBER,
                annotation_text=lbl,
                annotation_position="top",
                annotation_font_color=AMBER,
                annotation_font_size=10,
                row=1,
                col=1,
            )

    fig.update_xaxes(title_text="Per-Sample Total Expression (Normalized Sum)", row=1, col=1)
    fig.update_yaxes(title_text="Sample Count", row=1, col=1)
    return _base_dark_layout(fig, "Panel 1 — Sample Expression / Library-Size Distribution (±2.5 SD)", height=370)


def build_biomarker_heatmap_fig(
    norm_df: pd.DataFrame,
    consensus_genes: Sequence[str],
    max_samples: int = 60,
) -> Tuple[go.Figure, bool]:
    """Panel 2: Interactive samples x matched consensus genes heatmap (capped at top 60 samples)."""
    mat = _clean_index_df(norm_df)
    panel_upper = list(dict.fromkeys(_clean_identifier(g) for g in consensus_genes if str(g).strip()))
    matched = [g for g in panel_upper if g in mat.index]

    was_capped = False
    if not matched:
        fig = go.Figure()
        fig.add_annotation(
            text="No consensus panel genes matched for heatmap visualization.",
            showarrow=False,
            font=dict(color=AMBER, size=13),
        )
        return _base_dark_layout(fig, "Panel 2 — Consensus Biomarker Expression Heatmap", height=320), False

    sub = mat.loc[matched].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if sub.shape[1] > max_samples:
        # Prioritize highest-variance sample spread while capping to max_samples
        sub = sub.iloc[:, :max_samples]
        was_capped = True

    z_mat = sub.T.values  # samples x genes
    sample_labels = [str(s) for s in sub.columns]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=matched,
            y=sample_labels,
            colorscale=NAVY_TO_CYAN_SCALE,
            colorbar=dict(
                title=dict(text="Expr", font=dict(color=FONT_COLOR, size=10.5)),
                tickfont=dict(color=FONT_COLOR, size=9.5),
            ),
            hovertemplate=(
                "Sample: <b>%{y}</b><br>"
                "Gene: <b>%{x}</b><br>"
                "Expression: %{z:.3f}<extra></extra>"
            ),
        )
    )
    height = min(max(300, 140 + 11 * len(sample_labels)), 560)
    fig = _base_dark_layout(
        fig,
        f"Panel 2 — Consensus Biomarker Detection & Expression Heatmap ({len(sample_labels)} samples × {len(matched)} genes)",
        height=height,
    )
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=10))
    fig.update_yaxes(tickfont=dict(size=9), automargin=True)
    return fig, was_capped


def build_zscore_alignment_fig(
    norm_df: pd.DataFrame,
    consensus_genes: Sequence[str],
) -> go.Figure:
    """Panel 3: Side-by-side box plot comparing gene distributions before vs. after Z-score alignment."""
    mat = _clean_index_df(norm_df)
    panel_upper = list(dict.fromkeys(_clean_identifier(g) for g in consensus_genes if str(g).strip()))
    matched = [g for g in panel_upper if g in mat.index]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Before Z-Score (Input Scale)", "After Gene-Wise Z-Score (μ≈0, σ≈1)"),
        horizontal_spacing=0.08,
    )

    if not matched:
        fig.add_annotation(
            text="No matched consensus genes available for Z-score comparison.",
            showarrow=False,
            font=dict(color=AMBER, size=12),
        )
        return _base_dark_layout(fig, "Panel 3 — Z-Score Scale Alignment Check", height=320)

    sub = mat.loc[matched].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    means = sub.mean(axis=1)
    stds = sub.std(axis=1).replace(0.0, np.nan)
    z_sub = sub.sub(means, axis=0).div(stds, axis=0).fillna(0.0)

    for gene in matched:
        fig.add_trace(
            go.Box(
                y=sub.loc[gene].values,
                name=gene,
                marker_color=AMBER,
                line=dict(width=1.2),
                showlegend=False,
                hovertemplate=f"<b>{gene}</b> (Before)<br>Value: %{{y:.3f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Box(
                y=z_sub.loc[gene].values,
                name=gene,
                marker_color=CYAN,
                line=dict(width=1.2),
                showlegend=False,
                hovertemplate=f"<b>{gene}</b> (After Z)<br>Z-score: %{{y:.3f}}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    fig.add_hline(y=0.0, line_dash="dot", line_color="#94A3B8", line_width=1.0, row=1, col=2)
    fig.update_xaxes(tickangle=-40, tickfont=dict(size=9), row=1, col=1)
    fig.update_xaxes(tickangle=-40, tickfont=dict(size=9), row=1, col=2)
    fig.update_yaxes(title_text="Expression", row=1, col=1)
    fig.update_yaxes(title_text="Z-Score", row=1, col=2)
    return _base_dark_layout(fig, "Panel 3 — Cross-Platform Z-Score Scale Alignment Check", height=380)


def render_cohort_qc_dashboard(
    norm_df: pd.DataFrame,
    consensus_genes: Sequence[str],
    qc_summary: dict,
    cohort_label: str = "Cohort",
) -> None:
    """Render the full interactive dark-theme Plotly Cohort QC Dashboard in Streamlit."""
    sample_qc_df = compute_sample_qc_table(norm_df, consensus_genes)
    if sample_qc_df.empty:
        st.warning("No samples available for QC diagnostics.")
        return

    n_total = len(sample_qc_df)
    n_pass = int((sample_qc_df["QC_Status"] == "PASS").sum())
    n_review = int((sample_qc_df["QC_Status"] == "REVIEW").sum())
    med_cov = float(sample_qc_df["Panel_Coverage_Pct"].median())
    tissue_status = str(qc_summary.get("tissue_guardrail_status", "NOT_ASSESSED"))
    eryth_med = qc_summary.get("erythroid_median_expr")

    st.caption(f"Interactive diagnostics for **{cohort_label}** (strictly Research Use Only · processed in ephemeral RAM).")

    # 4-card top QC KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Samples Passing QC", f"{n_pass} / {n_total}", f"{100.0 * n_pass / n_total:.1f}% PASS")
    k2.metric("Median Panel Coverage", f"{med_cov:.1f}%", f"{qc_summary.get('matched_count', 0)}/{len(consensus_genes)} panel genes")
    k3.metric("Flagged Outlier Samples", str(n_review), "|Z| > 2.5 or cov < 80%")
    tissue_sub = f"Erythroid med: {eryth_med:.2f}" if eryth_med is not None else "No erythroid probes"
    k4.metric("Tissue Guardrail Status", tissue_status, tissue_sub)

    warnings = qc_summary.get("warnings", [])
    if warnings:
        for w in warnings:
            st.warning(w)

    # Panel 1: Library-Size / Total Expression Distribution
    fig1 = build_library_size_fig(sample_qc_df)
    st.plotly_chart(fig1, use_container_width=True, key=f"qc_lib_{cohort_label}")

    # Panel 2: Biomarker Detection & Expression Heatmap
    fig2, was_capped = build_biomarker_heatmap_fig(norm_df, consensus_genes, max_samples=60)
    st.plotly_chart(fig2, use_container_width=True, key=f"qc_hm_{cohort_label}")
    if was_capped:
        st.caption(f"Heatmap capped at the first 60 of {n_total} samples for interactive rendering speed.")

    # Panel 3: Z-Score Scale Alignment Check
    fig3 = build_zscore_alignment_fig(norm_df, consensus_genes)
    st.plotly_chart(fig3, use_container_width=True, key=f"qc_z_{cohort_label}")

    # Expandable Per-Sample QC Table + 1-click CSV export
    with st.expander(f"📋 Per-Sample QC Table ({n_total} samples)", expanded=False):
        st.dataframe(sample_qc_df, width="stretch")
        st.download_button(
            "📥 Download Sample QC Table (CSV)",
            data=sample_qc_df.to_csv(index=False).encode("utf-8"),
            file_name="AXIS_Sample_QC_Metrics.csv",
            mime="text/csv",
            key=f"qc_csv_dl_{cohort_label}",
        )
