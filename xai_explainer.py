"""
Team AXIS — Per-Sample Explainable AI (XAI) Waterfall & Gene Attribution Explorer
Computes exact linear log-odds / Shapley feature attributions (phi_i = coef_i * x_zscore_i)
directly from the trained Logistic Regression pipeline — zero heavy C++ SHAP dependencies.

Strictly Research Use Only (RUO).
"""

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

CYAN = "#00D4FF"
AMBER = "#F59E0B"
SLATE_TOTAL = "#38BDF8"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"

# Verified biological roles for core consensus AXIS panel biomarkers
GENE_BIOLOGICAL_ROLES: Dict[str, str] = {
    "PNISR": "RNA Splicing / TIA1 Bridge",
    "IQGAP2": "NF-\u03baB / RELA Bridge",
    "UBL3": "Extracellular Vesicle / Ubiquitin Sorting",
    "ABHD3": "Phospholipid / Oxidative Catabolism",
    "AVL9": "Secretory Vesicle Trafficking",
    "RNF19A": "E3 Ubiquitin Ligase / SOD1 Bridge",
    "FAM120A": "Oxidative Stress / RNA-Binding Scaffold",
    "SAMD9": "Interferon / Innate Stress",
    "IPO8": "Nuclear Transport (Importin-8)",
    "SCAF11": "RNA Splicing / Caspase-Like Factor",
    "RNF146": "E3 Ubiquitin Ligase / RELA Bridge",
    "PRPF40A": "Pre-mRNA Splicing Factor",
}


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0.0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))


def _confidence_tier(prob_max: float) -> str:
    pct = prob_max * 100.0
    if pct >= 85.0:
        return "High (\u226585%)"
    if pct >= 65.0:
        return "Moderate (65\u201384%)"
    return "Borderline (<65%)"


def compute_sample_attributions(
    sample_zscores: Sequence[float],
    model_coefs: Sequence[float],
    intercept: float,
    feature_names: Sequence[str],
) -> Tuple[pd.DataFrame, dict]:
    """
    Compute exact per-gene linear log-odds contributions (phi_i = coef_i * zscore_i).

    Mathematically guarantees:
      intercept + df["contribution"].sum() == total_log_odds
      sigmoid(total_log_odds) == prob_sg
      prob_sg + prob_ox == 1.0

    Works dynamically for any panel size k (10, 20, 30, 50, ...).
    """
    z_arr = np.asarray(sample_zscores, dtype=np.float64).ravel()
    w_arr = np.asarray(model_coefs, dtype=np.float64).ravel()
    names = [str(f).strip() for f in feature_names]

    if not (len(z_arr) == len(w_arr) == len(names)):
        raise ValueError(
            f"Length mismatch: zscores={len(z_arr)}, coefs={len(w_arr)}, feature_names={len(names)}"
        )

    contribs = w_arr * z_arr
    intercept_val = float(np.asarray(intercept, dtype=np.float64).ravel()[0])
    total_log_odds = intercept_val + float(np.sum(contribs))
    prob_sg = _sigmoid(total_log_odds)
    prob_ox = 1.0 - prob_sg
    pred_sub = "ALS-SG" if prob_sg >= 0.5 else "ALS-Ox"
    prob_max = prob_sg if prob_sg >= 0.5 else prob_ox
    conf_tier = _confidence_tier(prob_max)

    roles = [
        GENE_BIOLOGICAL_ROLES.get(g.upper(), "Consensus Transcriptomic Marker")
        for g in names
    ]
    directions = [
        "\u2192 ALS-SG" if c >= 0.0 else "\u2190 ALS-Ox"
        for c in contribs
    ]

    df = pd.DataFrame(
        {
            "gene": names,
            "zscore": z_arr,
            "model_weight": w_arr,
            "contribution": contribs,
            "direction": directions,
            "biological_role": roles,
        }
    )
    df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    top_row = df.iloc[0] if not df.empty else None
    summary = {
        "predicted_subtype": pred_sub,
        "prob_sg": prob_sg,
        "prob_ox": prob_ox,
        "confidence_pct": round(prob_max * 100.0, 2),
        "confidence_tier": conf_tier,
        "intercept": intercept_val,
        "total_log_odds": total_log_odds,
        "top_driver_gene": str(top_row["gene"]) if top_row is not None else "N/A",
        "top_driver_contribution": float(top_row["contribution"]) if top_row is not None else 0.0,
        "top_driver_direction": str(top_row["direction"]) if top_row is not None else "",
    }
    return df, summary


def build_waterfall_fig(
    attr_df: pd.DataFrame,
    summary: dict,
    sample_id: str,
    max_features: int = 10,
) -> go.Figure:
    """Build interactive dark-theme Plotly Waterfall chart for exact sample log-odds decomposition."""
    top_df = attr_df.head(max_features)
    rest_df = attr_df.iloc[max_features:]

    x_labels = ["Model Baseline<br>(Intercept)"]
    y_vals = [summary["intercept"]]
    measures = ["absolute"]
    custom_hover = [
        f"<b>Model Baseline (Intercept)</b><br>"
        f"Log-Odds Prior: {summary['intercept']:+.4f}<br>"
        f"Cohort prior before gene features"
    ]

    for _, row in top_df.iterrows():
        x_labels.append(str(row["gene"]))
        y_vals.append(float(row["contribution"]))
        measures.append("relative")
        custom_hover.append(
            f"<b>{row['gene']}</b> ({row['direction']})<br>"
            f"Log-Odds Contribution: {row['contribution']:+.4f}<br>"
            f"Standardized Z-Score: {row['zscore']:+.3f}<br>"
            f"Model Weight: {row['model_weight']:+.4f}<br>"
            f"Role: {row['biological_role']}"
        )

    if len(rest_df) > 0:
        rest_sum = float(rest_df["contribution"].sum())
        x_labels.append(f"Other Panel Genes<br>({len(rest_df)} genes)")
        y_vals.append(rest_sum)
        measures.append("relative")
        custom_hover.append(
            f"<b>Other {len(rest_df)} Panel Genes</b><br>"
            f"Combined Contribution: {rest_sum:+.4f}<br>"
            f"Expand table below for full per-gene breakdown"
        )

    x_labels.append("Final<br>Log-Odds")
    y_vals.append(summary["total_log_odds"])
    measures.append("total")
    custom_hover.append(
        f"<b>Final Log-Odds: {summary['total_log_odds']:+.4f}</b><br>"
        f"Predicted Subtype: {summary['predicted_subtype']}<br>"
        f"P(ALS-SG): {summary['prob_sg']:.4f} | P(ALS-Ox): {summary['prob_ox']:.4f}<br>"
        f"Confidence Tier: {summary['confidence_tier']}"
    )

    text_vals = [f"{v:+.2f}" if m != "absolute" else f"{v:+.2f}" for v, m in zip(y_vals, measures)]

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=x_labels,
            y=y_vals,
            text=text_vals,
            textposition="outside",
            textfont=dict(size=10, color="#F8FAFC"),
            connector=dict(line=dict(color="rgba(148,163,184,0.35)", width=1.2, dash="dot")),
            increasing=dict(marker=dict(color=CYAN, line=dict(color="#0284C7", width=0.8))),
            decreasing=dict(marker=dict(color=AMBER, line=dict(color="#B45309", width=0.8))),
            totals=dict(marker=dict(color=SLATE_TOTAL, line=dict(color="#0077B6", width=1.0))),
            customdata=custom_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )

    fig.add_hline(y=0.0, line_dash="dash", line_color="rgba(226,232,240,0.45)", line_width=1.0)

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"Exact Log-Odds Attribution Waterfall — {sample_id}  (Cyan → ALS-SG | Amber ← ALS-Ox)",
            font=dict(size=13.5, color="#F8FAFC"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=430,
        margin=dict(l=48, r=24, t=56, b=66),
        yaxis_title="Log-Odds Contribution (P(ALS-SG) scale)",
        xaxis_tickangle=-25,
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.35)")
    return fig


def render_sample_xai_explorer(
    zscore_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    model_coefs: Sequence[float],
    intercept: float,
    feature_names: Sequence[str],
    key_prefix: str = "xai",
) -> None:
    """Render interactive Per-Sample XAI Waterfall & Gene Attribution Explorer in Streamlit."""
    if zscore_df is None or zscore_df.empty:
        st.info("Run cohort stratification or load a demo cohort to explore per-sample XAI attributions.")
        return

    sample_ids = [str(s) for s in zscore_df.index]
    st.caption(
        "Exact linear log-odds / Shapley attribution (\u03c6\u1d62 = w\u1d62 \u00d7 z\u1d62) from the active "
        f"Logistic Regression model ({len(feature_names)}-gene panel) — strictly Research Use Only (RUO)."
    )

    selected_id = st.selectbox(
        "Select Sample ID to Explain",
        options=sample_ids,
        index=0,
        key=f"{key_prefix}_sample_select",
    )

    sample_z = zscore_df.loc[selected_id].values if selected_id in zscore_df.index else zscore_df.iloc[0].values
    attr_df, summary = compute_sample_attributions(sample_z, model_coefs, intercept, feature_names)

    # Optional cross-check note against upstream predictions_df when provided
    upstream_note = ""
    if predictions_df is not None and not predictions_df.empty:
        id_col = next((c for c in predictions_df.columns if c.lower() in {"sample_id", "sample"}), None)
        if id_col:
            match = predictions_df[predictions_df[id_col].astype(str) == selected_id]
            if not match.empty and "Prob_ALS_SG" in match.columns:
                p_up = float(match["Prob_ALS_SG"].iloc[0])
                upstream_note = f"Upstream P(ALS-SG): {p_up:.4f} | "

    # 4-card top XAI KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Predicted Subtype",
        summary["predicted_subtype"],
        f"P(SG)={summary['prob_sg']:.3f} · P(Ox)={summary['prob_ox']:.3f}",
    )
    k2.metric(
        "Confidence (%)",
        f"{summary['confidence_pct']:.1f}%",
        f"Log-Odds: {summary['total_log_odds']:+.3f}",
    )
    k3.metric(
        "Confidence Tier",
        summary["confidence_tier"].split(" ")[0],
        summary["confidence_tier"],
    )
    k4.metric(
        "Top Driver Gene",
        summary["top_driver_gene"],
        f"{summary['top_driver_contribution']:+.3f} ({summary['top_driver_direction']})",
    )

    # Interactive Plotly Waterfall Chart
    fig = build_waterfall_fig(attr_df, summary, selected_id, max_features=10)
    st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_waterfall_{selected_id}")

    st.caption(
        f"Exact Fidelity Check: `{summary['intercept']:+.4f}` (intercept) + "
        f"`{attr_df['contribution'].sum():+.4f}` (\u03a3 \u03c6\u1d62) = "
        f"`{summary['total_log_odds']:+.4f}` \u2192 \u03c3 = `{summary['prob_sg']:.4f}` · "
        f"{upstream_note}Zero-Retention RAM execution."
    )

    # Clean display table + 1-click CSV export
    display_df = attr_df.rename(
        columns={
            "gene": "Gene",
            "zscore": "Z-Score",
            "model_weight": "Model Weight",
            "contribution": "Log-Odds Contribution",
            "direction": "Direction",
            "biological_role": "Biological Role",
        }
    ).copy()
    display_df["Z-Score"] = display_df["Z-Score"].round(4)
    display_df["Model Weight"] = display_df["Model Weight"].round(4)
    display_df["Log-Odds Contribution"] = display_df["Log-Odds Contribution"].round(4)

    with st.expander(f"📋 Per-Gene Attribution Table ({len(display_df)} genes)", expanded=False):
        st.dataframe(display_df, width="stretch")
        st.download_button(
            "📥 Export Sample XAI Attribution (CSV)",
            data=display_df.to_csv(index=False).encode("utf-8"),
            file_name=f"AXIS_XAI_Attribution_{selected_id.replace(' ', '_')}.csv",
            mime="text/csv",
            key=f"{key_prefix}_csv_dl_{selected_id}",
        )
