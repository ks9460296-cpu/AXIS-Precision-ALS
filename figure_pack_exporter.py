"""
Team AXIS — 1-Click 300-DPI Publication Figure Pack Exporter (ZIP)
Pure-Python matplotlib + zipfile in-memory generator bundling white-background,
journal-ready 300-DPI PNG figures, source CSV tables, and auto-drafted
manuscript Figure Legends & Methods into a single downloadable ZIP archive.

Strictly Research Use Only (RUO) — Clinical-Trial Stratification & Drug Discovery.
Zero patient/consumer wording.
"""

from datetime import datetime, timezone
import io
import textwrap
from typing import Dict, List, Optional, Sequence, Tuple
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import streamlit as st
except ImportError:  # Allow headless use in pytest / CLI / API
    st = None  # type: ignore[assignment]

# Publication color palette (Team AXIS journal style)
NAVY = "#1B365D"
CYAN = "#0077B6"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_SLATE = "#CBD5E1"
TEAL = "#0D9488"
TEXT_DARK = "#0F172A"
CLUSTER_PUB_PALETTE = [NAVY, CYAN, AMBER, TEAL, "#7C3AED"]

RUO_FOOTER = "Team AXIS • Research Use Only (RUO) • DOI: 10.5281/zenodo.25750263"


def _apply_pub_style(ax: plt.Axes) -> None:
    """Apply clean journal-ready white-background formatting to a matplotlib axis."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors="#1E293B", labelsize=8.5)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)


def _fig_to_png_bytes(fig: plt.Figure, dpi: int = 300) -> bytes:
    """Serialize figure to 300-DPI PNG bytes and unconditionally close figure."""
    buf = io.BytesIO()
    try:
        fig.text(
            0.99,
            0.008,
            RUO_FOOTER,
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="#64748B",
            family="DejaVu Sans",
        )
        fig.savefig(
            buf,
            format="png",
            dpi=dpi,
            bbox_inches="tight",
            facecolor="#FFFFFF",
            pad_inches=0.18,
        )
        buf.seek(0)
        return buf.getvalue()
    finally:
        plt.close(fig)


def _shorten_label(text: str, max_len: int = 44) -> str:
    s = str(text).strip()
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Individual 300-DPI Figure Renderers
# ---------------------------------------------------------------------------


def _render_fig01_pca_silhouette(universal_results: dict) -> bytes:
    pca_df: pd.DataFrame = universal_results["pca_df"]
    var_exp: Sequence[float] = universal_results.get("var_explained", [0.0, 0.0])
    sil_scores: Dict[int, float] = universal_results.get("silhouette_scores", {})
    selected_k = int(universal_results.get("selected_k", 2))
    cohort_label = str(universal_results.get("cohort_label", "AXIS Universal Cohort"))

    pc1_pct = float(var_exp[0]) * 100.0 if len(var_exp) > 0 else 0.0
    pc2_pct = float(var_exp[1]) * 100.0 if len(var_exp) > 1 else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: PCA Scatter
    _apply_pub_style(ax1)
    clusters = sorted(pca_df["Cluster"].astype(str).unique().tolist(), key=lambda c: int(c.split("_")[-1]) if c.split("_")[-1].isdigit() else c)
    for idx, cname in enumerate(clusters):
        sub = pca_df[pca_df["Cluster"] == cname]
        col = CLUSTER_PUB_PALETTE[idx % len(CLUSTER_PUB_PALETTE)]
        ax1.scatter(
            sub["PC1"],
            sub["PC2"],
            s=46,
            alpha=0.88,
            color=col,
            edgecolors="#FFFFFF",
            linewidths=0.6,
            label=f"{cname} (n={len(sub)})",
            zorder=3,
        )
    ax1.set_xlabel(f"PC1 ({pc1_pct:.1f}% variance)", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax1.set_ylabel(f"PC2 ({pc2_pct:.1f}% variance)", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax1.set_title("A. PCA Subtype Separation", fontsize=10.5, color=NAVY, fontweight="bold", loc="left", pad=10)
    ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor=LIGHT_SLATE, fontsize=8, loc="best")

    # Panel B: Silhouette Optimization Curve
    _apply_pub_style(ax2)
    ks = sorted(int(k) for k in sil_scores.keys())
    vals = [float(sil_scores[k]) for k in ks]
    if ks:
        ax2.plot(ks, vals, color=NAVY, linewidth=2.0, marker="o", markersize=7, markerfacecolor="#FFFFFF", markeredgewidth=1.8, zorder=3)
        if selected_k in sil_scores:
            sel_val = float(sil_scores[selected_k])
            ax2.scatter([selected_k], [sel_val], s=110, color=CYAN, edgecolors=NAVY, linewidths=1.5, zorder=4, label=f"Selected K={selected_k} ({sel_val:.3f})")
            ax2.annotate(
                f"K={selected_k}\n({sel_val:.3f})",
                xy=(selected_k, sel_val),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                fontsize=7.8,
                fontweight="bold",
                color=NAVY,
            )
        ax2.set_xticks(ks)
        y_min = min(0.0, min(vals) - 0.08)
        y_max = min(1.05, max(vals) + 0.16)
        ax2.set_ylim(y_min, y_max)
        ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor=LIGHT_SLATE, fontsize=7.8, loc="lower right")
    ax2.set_xlabel("Number of Clusters (K)", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax2.set_ylabel("Mean Silhouette Score", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax2.set_title("B. Silhouette Cluster Optimization", fontsize=10.5, color=NAVY, fontweight="bold", loc="left", pad=10)

    fig.suptitle(f"AXIS Universal Subtyping — {_shorten_label(cohort_label, 68)}", fontsize=11.8, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    return _fig_to_png_bytes(fig)


def _render_fig02_marker_volcano(universal_results: dict) -> bytes:
    markers_by_cluster: Dict[str, pd.DataFrame] = universal_results.get("markers_by_cluster", {})
    primary_cluster = "Cluster_1" if "Cluster_1" in markers_by_cluster else (next(iter(markers_by_cluster.keys()), "Cluster_1"))
    mdf = markers_by_cluster.get(primary_cluster, pd.DataFrame()).copy()

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    fig.patch.set_facecolor("#FFFFFF")
    _apply_pub_style(ax)

    if mdf.empty:
        ax.text(0.5, 0.5, "Insufficient samples for marker DEG volcano plot.", ha="center", va="center", fontsize=10, color=NAVY, transform=ax.transAxes)
        ax.set_axis_off()
        return _fig_to_png_bytes(fig)

    mdf["Log2FC"] = pd.to_numeric(mdf["Log2FC"], errors="coerce").fillna(0.0)
    adj_p = np.clip(pd.to_numeric(mdf["Adj. P-value"], errors="coerce").fillna(1.0).to_numpy(dtype=float), 1e-300, 1.0)
    mdf["NegLog10FDR"] = -np.log10(adj_p)

    lfc_thresh = 0.5
    fdr_thresh = 0.05
    y_thresh = -np.log10(fdr_thresh)

    up_mask = (mdf["Adj. P-value"] < fdr_thresh) & (mdf["Log2FC"] >= lfc_thresh)
    dn_mask = (mdf["Adj. P-value"] < fdr_thresh) & (mdf["Log2FC"] <= -lfc_thresh)
    ns_mask = ~(up_mask | dn_mask)

    ax.scatter(mdf.loc[ns_mask, "Log2FC"], mdf.loc[ns_mask, "NegLog10FDR"], s=20, alpha=0.45, color=SLATE, edgecolors="none", label=f"NS (n={int(ns_mask.sum())})", zorder=2)
    ax.scatter(mdf.loc[up_mask, "Log2FC"], mdf.loc[up_mask, "NegLog10FDR"], s=32, alpha=0.88, color=CYAN, edgecolors="#FFFFFF", linewidths=0.4, label=f"Up in {primary_cluster} (n={int(up_mask.sum())})", zorder=3)
    ax.scatter(mdf.loc[dn_mask, "Log2FC"], mdf.loc[dn_mask, "NegLog10FDR"], s=32, alpha=0.88, color=AMBER, edgecolors="#FFFFFF", linewidths=0.4, label=f"Down in {primary_cluster} (n={int(dn_mask.sum())})", zorder=3)

    ax.axhline(y_thresh, color="#64748B", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.axvline(lfc_thresh, color="#64748B", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.axvline(-lfc_thresh, color="#64748B", linestyle="--", linewidth=0.9, alpha=0.75)

    # Annotate top 8 genes by significance (balanced across up/down when available)
    top_up = mdf.loc[up_mask].sort_values("Adj. P-value").head(4)
    top_dn = mdf.loc[dn_mask].sort_values("Adj. P-value").head(4)
    top_genes = pd.concat([top_up, top_dn], ignore_index=True)
    if len(top_genes) < 8:
        already = set(top_genes["Gene"].astype(str).tolist())
        extra = mdf[~mdf["Gene"].astype(str).isin(already)].sort_values("Adj. P-value").head(8 - len(top_genes))
        top_genes = pd.concat([top_genes, extra], ignore_index=True)

    offsets = [(6, 6), (-8, 8), (6, -10), (-10, -10), (8, 12), (-12, 12), (8, 2), (-12, 2)]
    for i, (_, row) in enumerate(top_genes.iterrows()):
        dx, dy = offsets[i % len(offsets)]
        ha = "left" if dx >= 0 else "right"
        ax.annotate(
            str(row["Gene"]),
            xy=(float(row["Log2FC"]), float(row["NegLog10FDR"])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color=NAVY,
            ha=ha,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6, alpha=0.8),
        )

    ax.set_xlabel(f"Log2 Fold Change ({primary_cluster} vs. Rest)", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax.set_ylabel("−log10(Benjamini-Hochberg Adj. P-value)", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax.set_title(
        f"Differential Marker Genes — {primary_cluster} vs. Rest (Welch's t-test, BH FDR < 0.05)",
        fontsize=10.8,
        color=NAVY,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.legend(frameon=True, facecolor="#F8FAFC", edgecolor=LIGHT_SLATE, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    return _fig_to_png_bytes(fig)


def _extract_primary_pathway_df(pathways_state: dict) -> Tuple[str, pd.DataFrame]:
    res_map = pathways_state.get("results", {})
    if not isinstance(res_map, dict):
        return "", pd.DataFrame()
    for lib_name, df in res_map.items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            return str(lib_name), df.copy()
    return "", pd.DataFrame()


def _render_fig03_enrichr_pathways(pathways_state: dict) -> Optional[Tuple[bytes, pd.DataFrame]]:
    lib_name, df = _extract_primary_pathway_df(pathways_state)
    if df.empty or "Term" not in df.columns or "Combined_Score" not in df.columns:
        return None

    top = df.sort_values("Adj_P_value", ascending=True).head(12).iloc[::-1].copy()
    labels = [_shorten_label(t, 48) for t in top["Term"].tolist()]
    scores = pd.to_numeric(top["Combined_Score"], errors="coerce").fillna(0.0).to_numpy()
    adj_ps = pd.to_numeric(top["Adj_P_value"], errors="coerce").fillna(1.0).to_numpy()
    colors = [CYAN if p < 0.05 else SLATE for p in adj_ps]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    fig.patch.set_facecolor("#FFFFFF")
    _apply_pub_style(ax)

    bars = ax.barh(labels, scores, color=colors, edgecolor="#FFFFFF", height=0.68, zorder=3)
    max_s = max(float(scores.max()), 1.0)
    for bar, pval in zip(bars, adj_ps):
        ax.text(
            bar.get_width() + max_s * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"Adj. p={pval:.2e}",
            va="center",
            ha="left",
            fontsize=7.3,
            color=TEXT_DARK,
        )

    ax.set_xlim(0, max_s * 1.28)
    ax.set_xlabel("Enrichr Combined Score", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    cluster = pathways_state.get("cluster", "Cluster")
    direction = pathways_state.get("direction", "Upregulated")
    ax.set_title(
        f"Enrichr Pathway Enrichment — {cluster} ({direction}) | {lib_name.replace('_', ' ')}",
        fontsize=10.5,
        color=NAVY,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=CYAN, label="FDR-Significant (Adj. p < 0.05)"),
        Patch(facecolor=SLATE, label="Exploratory (Adj. p ≥ 0.05)"),
    ]
    ax.legend(handles=legend_handles, frameon=True, facecolor="#F8FAFC", edgecolor=LIGHT_SLATE, fontsize=7.8, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])

    # Export combined CSV across all non-empty libraries
    all_frames = []
    for ln, ldf in pathways_state.get("results", {}).items():
        if isinstance(ldf, pd.DataFrame) and not ldf.empty:
            tmp = ldf.copy()
            tmp.insert(0, "Library", ln)
            all_frames.append(tmp)
    export_df = pd.concat(all_frames, ignore_index=True) if all_frames else df
    return _fig_to_png_bytes(fig), export_df


def _render_fig04_l1000_drugs(drugs_state: dict) -> Optional[Tuple[bytes, pd.DataFrame]]:
    df = drugs_state.get("df")
    if not isinstance(df, pd.DataFrame) or df.empty or "Compound" not in df.columns:
        return None

    top = df.head(12).iloc[::-1].copy()
    labels = [_shorten_label(c, 32) for c in top["Compound"].tolist()]
    scores = pd.to_numeric(top["Combined_Score"], errors="coerce").fillna(0.0).to_numpy()
    adj_ps = pd.to_numeric(top["Adj_P_value"], errors="coerce").fillna(1.0).to_numpy()
    colors = [CYAN if p < 0.05 else AMBER for p in adj_ps]

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    fig.patch.set_facecolor("#FFFFFF")
    _apply_pub_style(ax)

    bars = ax.barh(labels, scores, color=colors, edgecolor="#FFFFFF", height=0.68, zorder=3)
    max_s = max(float(scores.max()), 1.0)
    for bar, s_val, pval in zip(bars, scores, adj_ps):
        ax.text(
            bar.get_width() + max_s * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{s_val:.1f}  (Adj. p={pval:.2e})",
            va="center",
            ha="left",
            fontsize=7.3,
            color=TEXT_DARK,
        )

    ax.set_xlim(0, max_s * 1.38)
    ax.set_xlabel("LINCS L1000 Combined Score", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    cluster = drugs_state.get("cluster", "Cluster")
    ax.set_title(
        f"LINCS L1000 Signature-Reversal Candidates — {cluster}",
        fontsize=10.8,
        color=NAVY,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=CYAN, label="FDR-Significant (Adj. p < 0.05)"),
        Patch(facecolor=AMBER, label="Exploratory (Adj. p ≥ 0.05)"),
    ]
    ax.legend(handles=legend_handles, frameon=True, facecolor="#F8FAFC", edgecolor=LIGHT_SLATE, fontsize=7.8, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    return _fig_to_png_bytes(fig), df.copy()


def _render_fig05_ppi_network(ppi_state: dict) -> Optional[Tuple[bytes, pd.DataFrame]]:
    edges_df = ppi_state.get("edges_df")
    hubs_df = ppi_state.get("hubs_df")
    graph = ppi_state.get("graph")
    if not isinstance(edges_df, pd.DataFrame) or edges_df.empty:
        return None

    png_bytes = ppi_state.get("png_bytes")
    if not png_bytes and graph is not None and isinstance(hubs_df, pd.DataFrame) and not hubs_df.empty:
        from universal_ppi import export_ppi_png_300dpi

        cluster = ppi_state.get("cluster", "Cluster")
        conf = float(ppi_state.get("confidence", 0.4))
        png_bytes = export_ppi_png_300dpi(
            graph,
            hubs_df,
            title=f"AXIS Universal — {cluster} PPI Network (Score ≥ {conf:.3f})",
            anchor_genes=ppi_state.get("anchor_genes"),
        )
    if not png_bytes:
        return None
    return bytes(png_bytes), edges_df.copy()


def _render_fig06_biomarker_panel(biomarker_state: dict) -> Optional[Tuple[bytes, pd.DataFrame]]:
    bench_df = biomarker_state.get("benchmark_df")
    panels_by_k = biomarker_state.get("panels_by_k", {})
    rec_k = biomarker_state.get("recommended_k")
    if not isinstance(bench_df, pd.DataFrame) or bench_df.empty:
        return None
    panel_df = panels_by_k.get(rec_k) if rec_k in panels_by_k else (next(iter(panels_by_k.values()), pd.DataFrame()) if panels_by_k else pd.DataFrame())
    if not isinstance(panel_df, pd.DataFrame) or panel_df.empty:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1.05, 1.2]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: k vs CV ROC-AUC elbow curve
    _apply_pub_style(ax1)
    ks = bench_df["Panel_Size_k"].to_numpy(dtype=int)
    aucs = bench_df["CV_AUC_Mean"].to_numpy(dtype=float)
    stds = bench_df["CV_AUC_Std"].to_numpy(dtype=float)
    ax1.errorbar(ks, aucs, yerr=stds, color=NAVY, lw=2.0, marker="o", markersize=6.5, capsize=4, ecolor=SLATE, zorder=3)
    if rec_k is not None and int(rec_k) in ks:
        idx = int(np.where(ks == int(rec_k))[0][0])
        ax1.scatter([ks[idx]], [aucs[idx]], s=120, color=CYAN, edgecolors=NAVY, linewidths=1.5, zorder=4, label=f"Recommended k={rec_k} ({aucs[idx]:.3f})")
        ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor=LIGHT_SLATE, fontsize=7.8, loc="lower right")
    ax1.set_xticks(ks)
    ax1.set_ylim(max(0.0, float(np.min(aucs - stds)) - 0.08), min(1.06, float(np.max(aucs + stds)) + 0.06))
    ax1.set_xlabel("Biomarker Panel Size (k genes)", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax1.set_ylabel(f"{biomarker_state.get('effective_splits', 5)}-Fold CV ROC-AUC", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax1.set_title("A. Zero-Leakage Panel Size Benchmark", fontsize=10.3, color=NAVY, fontweight="bold", loc="left", pad=10)

    # Panel B: Top biomarker weights & fold stability
    _apply_pub_style(ax2)
    top_p = panel_df.head(15).iloc[::-1]
    ax2.barh(top_p["Gene"].astype(str), top_p["Abs_Weight"].astype(float), color=CYAN, edgecolor="#FFFFFF", height=0.68, zorder=3)
    max_w = max(float(top_p["Abs_Weight"].max()), 0.05)
    for y_i, (_, row) in enumerate(top_p.iterrows()):
        ax2.text(
            float(row["Abs_Weight"]) + max_w * 0.02,
            y_i,
            f"{float(row['Fold_Stability_Pct']):.0f}% stab",
            va="center",
            ha="left",
            fontsize=7.2,
            color=TEXT_DARK,
        )
    ax2.set_xlim(0, max_w * 1.28)
    ax2.set_xlabel("Absolute Logistic Regression Weight", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax2.set_title(f"B. Top Biomarkers (k={rec_k} Panel)", fontsize=10.3, color=NAVY, fontweight="bold", loc="left", pad=10)
    ax2.grid(axis="y", visible=False)

    fig.suptitle("Zero-Leakage Biomarker Panel Extraction", fontsize=11.8, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])
    return _fig_to_png_bytes(fig), panel_df.copy()


def _render_fig07_confounding_audit(confounding_state: dict) -> Optional[Tuple[bytes, pd.DataFrame]]:
    if confounding_state.get("status") != "ok":
        return None
    cv_df = confounding_state.get("cv_summary_df")
    lin_stats = confounding_state.get("lineage_stats_df")
    if not isinstance(cv_df, pd.DataFrame) or cv_df.empty:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: 3-bar AUC decomposition
    _apply_pub_style(ax1)
    short_labels = ["Cell-Type\nComposition", "Cell-Adjusted\nResiduals", "Full Unadjusted\nPanel"]
    means = cv_df["CV_AUC_Mean"].to_numpy(dtype=float)
    stds = cv_df["CV_AUC_Std"].to_numpy(dtype=float)
    bar_colors = [AMBER, CYAN, NAVY]
    bars = ax1.bar(short_labels[: len(means)], means, yerr=stds, color=bar_colors[: len(means)], edgecolor="#FFFFFF", capsize=4, width=0.58, zorder=3)
    for b, m, s in zip(bars, means, stds):
        ax1.text(b.get_x() + b.get_width() / 2.0, min(1.04, m + s + 0.03), f"{m:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    ax1.axhline(0.50, color="#DC2626", linestyle="--", linewidth=0.9, alpha=0.75, label="Random Chance (0.50)")
    ax1.set_ylim(0.0, 1.16)
    ax1.set_ylabel(f"{confounding_state.get('effective_splits', 5)}-Fold CV ROC-AUC", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
    ax1.set_title("A. Confounding Signal Decomposition", fontsize=10.3, color=NAVY, fontweight="bold", loc="left", pad=10)
    ax1.legend(frameon=True, facecolor="#F8FAFC", edgecolor=LIGHT_SLATE, fontsize=7.6, loc="lower right")
    ax1.grid(axis="x", visible=False)

    # Panel B: Lineage enrichment -log10(P)
    _apply_pub_style(ax2)
    if isinstance(lin_stats, pd.DataFrame) and not lin_stats.empty:
        ls = lin_stats.iloc[::-1].copy()
        neg_logp = -np.log10(np.clip(pd.to_numeric(ls["P_value"], errors="coerce").fillna(1.0).to_numpy(dtype=float), 1e-300, 1.0))
        lin_colors = [CYAN if v >= -np.log10(0.05) else SLATE for v in neg_logp]
        ax2.barh(ls["Lineage"].astype(str), neg_logp, color=lin_colors, edgecolor="#FFFFFF", height=0.62, zorder=3)
        ax2.axvline(-np.log10(0.05), color="#DC2626", linestyle="--", linewidth=0.9, alpha=0.75, label="p = 0.05")
        ax2.set_xlabel("−log10(Cluster Enrichment P-value)", fontsize=9.5, color=TEXT_DARK, fontweight="bold")
        ax2.set_title(f"B. Lineage Shift — {confounding_state.get('tissue_preset', '')}", fontsize=10.0, color=NAVY, fontweight="bold", loc="left", pad=10)
        ax2.legend(frameon=True, facecolor="#F8FAFC", edgecolor=LIGHT_SLATE, fontsize=7.6, loc="lower right")
        ax2.grid(axis="y", visible=False)
    else:
        ax2.set_axis_off()

    mean_r2 = float(confounding_state.get("mean_r2_explained", 0.0)) * 100.0
    verdict = str(confounding_state.get("verdict", ""))
    fig.suptitle(f"Cell-Type Confounding Audit — Mean R² = {mean_r2:.1f}% | {verdict}", fontsize=11.0, fontweight="bold", color=NAVY, y=1.02)
    fig.tight_layout(rect=[0, 0.03, 1, 0.98])

    export_df = lin_stats.copy() if isinstance(lin_stats, pd.DataFrame) else cv_df.copy()
    return _fig_to_png_bytes(fig), export_df


# ---------------------------------------------------------------------------
# Manuscript Figure Legends & Methods Generator
# ---------------------------------------------------------------------------


def _build_legends_text(
    universal_results: dict,
    included_figures: List[Tuple[str, str]],
    pathways_state: Optional[dict],
    drugs_state: Optional[dict],
    ppi_state: Optional[dict],
    biomarker_state: Optional[dict],
    confounding_state: Optional[dict],
) -> str:
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cohort_label = str(universal_results.get("cohort_label", "AXIS Universal Cohort"))
    is_synth = bool(universal_results.get("is_synthetic", False))
    prep = universal_results.get("prep_info", {})
    n_samples = int(prep.get("n_samples_clean", universal_results["assignments_df"].shape[0]))
    n_genes = int(prep.get("n_genes_clean", universal_results["norm_expr_df"].shape[0]))
    n_hvg = len(universal_results.get("hvg_genes", []))
    selected_k = int(universal_results.get("selected_k", 2))
    best_sil = float(universal_results.get("best_silhouette", 0.0))
    var_exp = universal_results.get("var_explained", [0.0, 0.0])
    pc1_pct = float(var_exp[0]) * 100.0 if len(var_exp) > 0 else 0.0
    pc2_pct = float(var_exp[1]) * 100.0 if len(var_exp) > 1 else 0.0

    lines: List[str] = [
        "==============================================================================",
        "TEAM AXIS — 300-DPI PUBLICATION FIGURE PACK (LEGENDS & METHODS)",
        "==============================================================================",
        f"Generated (UTC):  {ts_utc}",
        f"Cohort:           {cohort_label}",
        f"Data Provenance:  {'SYNTHETIC HGNC BENCHMARK (Workflow Evaluation Only)' if is_synth else 'User-Provided / Public Research Cohort'}",
        f"Samples (N):      {n_samples} | Genes Retained: {n_genes:,} | HVGs: {n_hvg:,}",
        f"Discovered K:     {selected_k} | Mean Silhouette Score: {best_sil:.4f}",
        f"Normalization:    {prep.get('normalization_applied', 'Verified log2 scale')}",
        f"Figures Bundled:  {len(included_figures)} / 7",
        "",
        "------------------------------------------------------------------------------",
        "AUTO-DRAFTED MANUSCRIPT FIGURE LEGENDS",
        "------------------------------------------------------------------------------",
        "",
    ]

    for fname, caption in included_figures:
        lines.append(f"[{fname}]")
        lines.extend(textwrap.wrap(caption, width=78))
        lines.append("")

    methods_summary = (
        f"Expression preprocessing, variance-based HVG selection (n = {n_hvg:,}), "
        f"gene-wise Z-score standardization, principal component analysis (PC1 = {pc1_pct:.1f}%, "
        f"PC2 = {pc2_pct:.1f}%), and K-Means clustering (n_init = 20, seed = 42) across "
        "K = 2..5 were executed in AXIS Universal. Cluster-vs-rest differential expression "
        "was assessed via vectorized Welch's t-tests with Benjamini-Hochberg FDR correction."
    )
    lines.extend(
        [
            "------------------------------------------------------------------------------",
            "REPRODUCIBLE METHODS SUMMARY",
            "------------------------------------------------------------------------------",
            "",
            *textwrap.wrap(methods_summary, width=78),
            "",
        ]
    )

    if pathways_state and pathways_state.get("results"):
        lines.append(
            f"- Pathway Enrichment: Enrichr REST API ({', '.join(pathways_state.get('libraries', []))}), "
            f"cluster={pathways_state.get('cluster')}, direction={pathways_state.get('direction')}."
        )
    if drugs_state and isinstance(drugs_state.get("df"), pd.DataFrame) and not drugs_state["df"].empty:
        lines.append(
            f"- Drug Repurposing: Enrichr LINCS L1000 signature-reversal screen "
            f"(mode={drugs_state.get('mode_label', drugs_state.get('mode'))}, deduplicated={drugs_state.get('deduplicated')})."
        )
    if ppi_state and isinstance(ppi_state.get("edges_df"), pd.DataFrame) and not ppi_state["edges_df"].empty:
        lines.append(
            f"- PPI Network: STRING-db Homo sapiens (taxon 9606), minimum combined score ≥ {float(ppi_state.get('confidence', 0.4)):.3f}."
        )
    if biomarker_state and biomarker_state.get("recommended_k"):
        lines.append(
            f"- Biomarker Panel: Leak-free {biomarker_state.get('effective_splits', 5)}-fold Stratified CV "
            f"(StandardScaler → SelectKBest(f_classif) → LogisticRegression), recommended k = {biomarker_state.get('recommended_k')}."
        )
    if confounding_state and confounding_state.get("status") == "ok":
        lines.append(
            f"- Confounding Audit: OLS lineage residual regression ({confounding_state.get('tissue_preset')}), "
            f"mean R² = {float(confounding_state.get('mean_r2_explained', 0.0)) * 100.0:.1f}%, "
            f"verdict = {confounding_state.get('verdict')}."
        )

    lines.extend(
        [
            "",
            "------------------------------------------------------------------------------",
            "RESEARCH USE ONLY (RUO) DISCLAIMER & CITATION",
            "------------------------------------------------------------------------------",
            "All figures, tables, subtype labels, biomarker panels, and compound rankings",
            "are strictly computational Research Use Only (RUO) outputs intended for",
            "preclinical research and translational assay development — not for clinical",
            "diagnosis, prognosis, or therapeutic decision-making.",
            "",
            "Citation: Sharma, K. (2026). AXIS: Cross-Platform Blood Transcriptomic",
            "Stratification, External Clinical Anchoring, and Subtype-Matched Drug",
            "Repurposing in Sporadic Amyotrophic Lateral Sclerosis. Zenodo.",
            "https://doi.org/10.5281/zenodo.25750263",
            "",
            "Author: Keshav Sharma | Team AXIS | ORCID: 0009-0009-8578-5444",
            "Contact: ks9460296@gmail.com | https://github.com/ks9460296-cpu/AXIS-Precision-ALS",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public ZIP Builder
# ---------------------------------------------------------------------------


def build_publication_figure_pack_zip(
    universal_results: dict,
    pathways_state: Optional[dict] = None,
    drugs_state: Optional[dict] = None,
    ppi_state: Optional[dict] = None,
    biomarker_state: Optional[dict] = None,
    confounding_state: Optional[dict] = None,
) -> Tuple[bytes, List[str]]:
    """
    Build an in-memory ZIP containing 300-DPI white-background PNG figures,
    source CSV tables, and auto-drafted manuscript Figure Legends.

    Returns:
        (zip_bytes, included_files_list)
    """
    if not universal_results or "pca_df" not in universal_results or "assignments_df" not in universal_results:
        raise ValueError("AXIS Universal subtyping results are required to build the figure pack.")

    cohort_label = str(universal_results.get("cohort_label", "AXIS Universal Cohort"))
    n_samples = int(universal_results["assignments_df"].shape[0])
    selected_k = int(universal_results.get("selected_k", 2))
    best_sil = float(universal_results.get("best_silhouette", 0.0))
    var_exp = universal_results.get("var_explained", [0.0, 0.0])
    pc1_pct = float(var_exp[0]) * 100.0 if len(var_exp) > 0 else 0.0
    pc2_pct = float(var_exp[1]) * 100.0 if len(var_exp) > 1 else 0.0

    included_files: List[str] = []
    included_figures: List[Tuple[str, str]] = []

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 01 — PCA & Silhouette (Always included)
        f1_path = "figures/01_PCA_and_Silhouette_Subtyping_300dpi.png"
        zf.writestr(f1_path, _render_fig01_pca_silhouette(universal_results))
        included_files.append(f1_path)
        included_figures.append(
            (
                f1_path,
                f"Figure 1. Unsupervised molecular subtyping of {cohort_label} (N = {n_samples}). "
                f"(A) Principal component analysis separating K = {selected_k} clusters along PC1 ({pc1_pct:.1f}% variance) "
                f"and PC2 ({pc2_pct:.1f}% variance). (B) Mean Silhouette score optimization curve across K = 2–5 "
                f"(selected K = {selected_k}, silhouette = {best_sil:.3f}).",
            )
        )

        # 02 — Cluster Marker Volcano (Always included)
        f2_path = "figures/02_Cluster_Marker_Volcano_300dpi.png"
        zf.writestr(f2_path, _render_fig02_marker_volcano(universal_results))
        included_files.append(f2_path)
        primary_cluster = "Cluster_1" if "Cluster_1" in universal_results.get("markers_by_cluster", {}) else "Cluster_1"
        included_figures.append(
            (
                f2_path,
                f"Figure 2. Differential expression volcano plot for {primary_cluster} versus remaining samples "
                "computed using vectorized Welch's t-tests with Benjamini-Hochberg FDR adjustment "
                "(thresholds: |log2FC| ≥ 0.50, Adj. p < 0.05). Top significant marker genes are annotated.",
            )
        )

        # Core source CSV tables
        t1_path = "tables/subtype_assignments.csv"
        zf.writestr(t1_path, universal_results["assignments_df"].to_csv(index=False).encode("utf-8"))
        included_files.append(t1_path)

        t2_path = "tables/cluster_marker_genes.csv"
        all_markers_df = universal_results.get("all_markers_df", pd.DataFrame())
        zf.writestr(t2_path, all_markers_df.to_csv(index=False).encode("utf-8"))
        included_files.append(t2_path)

        # 03 — Enrichr Pathways (Optional)
        if pathways_state:
            try:
                pw_out = _render_fig03_enrichr_pathways(pathways_state)
                if pw_out is not None:
                    pw_png, pw_df = pw_out
                    f3_path = "figures/03_Enrichr_Pathways_300dpi.png"
                    t3_path = "tables/enrichr_pathways.csv"
                    zf.writestr(f3_path, pw_png)
                    zf.writestr(t3_path, pw_df.to_csv(index=False).encode("utf-8"))
                    included_files.extend([f3_path, t3_path])
                    included_figures.append(
                        (
                            f3_path,
                            f"Figure 3. Live Enrichr pathway enrichment for {pathways_state.get('cluster', 'Cluster')} "
                            f"({pathways_state.get('direction', 'Upregulated')} marker genes). Bars display Combined Score "
                            "annotated with Benjamini-Hochberg adjusted p-values (cyan: FDR < 0.05; slate: exploratory).",
                        )
                    )
            except Exception:
                pass

        # 04 — LINCS L1000 Drugs (Optional)
        if drugs_state:
            try:
                dr_out = _render_fig04_l1000_drugs(drugs_state)
                if dr_out is not None:
                    dr_png, dr_df = dr_out
                    f4_path = "figures/04_LINCS_L1000_Drug_Reversal_300dpi.png"
                    t4_path = "tables/lincs_l1000_drugs.csv"
                    zf.writestr(f4_path, dr_png)
                    zf.writestr(t4_path, dr_df.to_csv(index=False).encode("utf-8"))
                    included_files.extend([f4_path, t4_path])
                    included_figures.append(
                        (
                            f4_path,
                            f"Figure 4. Top LINCS L1000 signature-reversal drug candidates for "
                            f"{drugs_state.get('cluster', 'Cluster')} ranked by Enrichr Combined Score "
                            "(cyan: FDR < 0.05; amber: exploratory trend). Strictly RUO preclinical hypotheses.",
                        )
                    )
            except Exception:
                pass

        # 05 — STRING-db PPI Network (Optional; reuses universal_ppi.export_ppi_png_300dpi)
        if ppi_state:
            try:
                ppi_out = _render_fig05_ppi_network(ppi_state)
                if ppi_out is not None:
                    ppi_png, ppi_edges = ppi_out
                    f5_path = "figures/05_STRINGdb_PPI_Network_300dpi.png"
                    t5_path = "tables/stringdb_ppi_edges.csv"
                    zf.writestr(f5_path, ppi_png)
                    zf.writestr(t5_path, ppi_edges.to_csv(index=False).encode("utf-8"))
                    included_files.extend([f5_path, t5_path])
                    included_figures.append(
                        (
                            f5_path,
                            f"Figure 5. STRING-db human protein-protein interaction network for "
                            f"{ppi_state.get('cluster', 'Cluster')} markers (confidence ≥ "
                            f"{float(ppi_state.get('confidence', 0.4)):.3f}; "
                            f"{len(ppi_edges)} verified edges). Node size reflects degree; amber nodes denote anchor targets.",
                        )
                    )
            except Exception:
                pass

        # 06 — Biomarker Panel Benchmark (Optional)
        if biomarker_state:
            try:
                bp_out = _render_fig06_biomarker_panel(biomarker_state)
                if bp_out is not None:
                    bp_png, bp_df = bp_out
                    f6_path = "figures/06_Biomarker_Panel_Benchmark_300dpi.png"
                    t6_path = "tables/biomarker_panel.csv"
                    zf.writestr(f6_path, bp_png)
                    zf.writestr(t6_path, bp_df.to_csv(index=False).encode("utf-8"))
                    included_files.extend([f6_path, t6_path])
                    included_figures.append(
                        (
                            f6_path,
                            f"Figure 6. Zero-leakage biomarker panel benchmarking via "
                            f"{biomarker_state.get('effective_splits', 5)}-fold Stratified CV. "
                            f"(A) Mean CV ROC-AUC ± SD across candidate panel sizes (recommended k = "
                            f"{biomarker_state.get('recommended_k')}). (B) Top biomarker weights and cross-fold selection stability.",
                        )
                    )
            except Exception:
                pass

        # 07 — Cell-Type Confounding Audit (Optional)
        if confounding_state:
            try:
                cf_out = _render_fig07_confounding_audit(confounding_state)
                if cf_out is not None:
                    cf_png, cf_df = cf_out
                    f7_path = "figures/07_CellType_Confounding_Audit_300dpi.png"
                    t7_path = "tables/confounding_lineage_stats.csv"
                    zf.writestr(f7_path, cf_png)
                    zf.writestr(t7_path, cf_df.to_csv(index=False).encode("utf-8"))
                    included_files.extend([f7_path, t7_path])
                    included_figures.append(
                        (
                            f7_path,
                            f"Figure 7. Bulk cell-type confounding decomposition using the "
                            f"{confounding_state.get('tissue_preset', '')} lineage preset "
                            f"(mean OLS R² = {float(confounding_state.get('mean_r2_explained', 0.0)) * 100.0:.1f}%). "
                            "(A) Stratified CV ROC-AUC comparing cell composition alone, cell-type-adjusted residuals, "
                            f"and the full unadjusted panel. Verdict: {confounding_state.get('verdict', '')}. "
                            "(B) Canonical lineage enrichment across discovered subtypes.",
                        )
                    )
            except Exception:
                pass

        # Auto-drafted legends & methods
        legends_path = "FIGURE_LEGENDS_AND_METHODS.txt"
        legends_txt = _build_legends_text(
            universal_results=universal_results,
            included_figures=included_figures,
            pathways_state=pathways_state,
            drugs_state=drugs_state,
            ppi_state=ppi_state,
            biomarker_state=biomarker_state,
            confounding_state=confounding_state,
        )
        zf.writestr(legends_path, legends_txt.encode("utf-8"))
        included_files.append(legends_path)

    zip_buf.seek(0)
    return zip_buf.getvalue(), included_files


# ---------------------------------------------------------------------------
# Streamlit UI Section
# ---------------------------------------------------------------------------


def _module_ready_flags(
    universal_results: Optional[dict],
    pw: Optional[dict],
    dr: Optional[dict],
    ppi: Optional[dict],
    bp: Optional[dict],
    cf: Optional[dict],
) -> List[Tuple[str, bool, str]]:
    sub_ready = bool(universal_results and "pca_df" in universal_results and "assignments_df" in universal_results)
    pw_ready = bool(pw and _extract_primary_pathway_df(pw)[1].empty is False)
    dr_ready = bool(dr and isinstance(dr.get("df"), pd.DataFrame) and not dr["df"].empty)
    ppi_ready = bool(ppi and isinstance(ppi.get("edges_df"), pd.DataFrame) and not ppi["edges_df"].empty)
    bp_ready = bool(bp and isinstance(bp.get("benchmark_df"), pd.DataFrame) and not bp["benchmark_df"].empty)
    cf_ready = bool(cf and cf.get("status") == "ok" and isinstance(cf.get("cv_summary_df"), pd.DataFrame) and not cf["cv_summary_df"].empty)

    return [
        ("01 • PCA & Silhouette Subtyping (300 DPI)", sub_ready, "Included automatically"),
        ("02 • Cluster Marker Volcano Plot (300 DPI)", sub_ready, "Included automatically"),
        ("03 • Enrichr Pathway Enrichment (300 DPI)", pw_ready, "Run Live Pathway sub-tab"),
        ("04 • LINCS L1000 Drug Reversal (300 DPI)", dr_ready, "Run Live Drug sub-tab"),
        ("05 • STRING-db PPI Network (300 DPI)", ppi_ready, "Run Live PPI sub-tab"),
        ("06 • Biomarker Panel Benchmark (300 DPI)", bp_ready, "Run Biomarker Panel sub-tab"),
        ("07 • Cell-Type Confounding Audit (300 DPI)", cf_ready, "Run Confounding Audit sub-tab"),
    ]


def render_figure_pack_exporter_section(universal_results: Optional[dict] = None) -> None:
    """Render the 1-Click 300-DPI Publication Figure Pack Exporter card in AXIS Universal."""
    results = universal_results if universal_results is not None else st.session_state.get("universal_results")
    if not results or "pca_df" not in results:
        st.info("Run AXIS Universal subtyping above to unlock the 300-DPI Publication Figure Pack exporter.")
        return

    pw_state = st.session_state.get("universal_pathways")
    dr_state = st.session_state.get("universal_drugs")
    ppi_state = st.session_state.get("universal_ppi")
    bp_state = st.session_state.get("universal_biomarker_panel")
    cf_state = st.session_state.get("universal_confounding")

    checklist = _module_ready_flags(results, pw_state, dr_state, ppi_state, bp_state, cf_state)
    ready_count = sum(1 for _, ok, _ in checklist if ok)

    rows_html = "".join(
        (
            f'<div style="display:flex; justify-content:space-between; align-items:center; padding:6px 10px; '
            f'border-radius:8px; margin-bottom:5px; '
            f'background:{"rgba(0,212,255,0.09)" if ok else "rgba(15,23,42,0.55)"}; '
            f'border:1px solid {"rgba(0,212,255,0.30)" if ok else "rgba(148,163,184,0.18)"};">'
            f'<span style="font-size:0.84rem; color:{"#F8FAFC" if ok else "#94A3B8"};">'
            f'{"✅" if ok else "⏳"} {label}</span>'
            f'<span style="font-size:0.74rem; font-weight:600; color:{"#7CE8FF" if ok else "#64748B"};">'
            f'{"READY" if ok else hint}</span></div>'
        )
        for label, ok, hint in checklist
    )

    st.markdown(
        f"""
        <div class="axis-card" style="border-left:4px solid #00D4FF; padding:16px 20px; margin-bottom:12px;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
                <div>
                    <h4 style="margin:0; color:#F8FAFC;">📦 300-DPI Publication Figure Pack Exporter (ZIP)</h4>
                    <p style="margin:3px 0 0 0; color:#94A3B8; font-size:0.85rem;">
                        Bundles white-background journal PNGs, source CSV tables, and auto-drafted manuscript Figure Legends + Methods.
                        Strictly Research Use Only (RUO).
                    </p>
                </div>
                <span style="font-size:0.78rem; font-weight:800; padding:5px 12px; border-radius:999px;
                             background:rgba(0,212,255,0.14); border:1px solid rgba(0,212,255,0.42); color:#7CE8FF;">
                    {ready_count} / 7 FIGURES READY
                </span>
            </div>
            {rows_html}
            <div style="font-size:0.76rem; color:#94A3B8; margin-top:6px;">
                Also includes: <code>tables/subtype_assignments.csv</code>, <code>tables/cluster_marker_genes.csv</code>,
                module CSVs, and <code>FIGURE_LEGENDS_AND_METHODS.txt</code>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gen_col, dl_col = st.columns([1.25, 1.25])
    with gen_col:
        gen_btn = st.button(
            "📦 Generate 300-DPI Publication Pack (ZIP)",
            type="primary",
            width="stretch",
            key="universal_figpack_gen_btn",
        )

    pack_sig = (
        str(results.get("cohort_label", "")),
        ready_count,
        int(results["assignments_df"].shape[0]),
        int(results.get("selected_k", 2)),
    )

    if gen_btn:
        with st.spinner(f"Rendering {ready_count} publication-grade 300-DPI figure(s) & packaging ZIP..."):
            try:
                zip_bytes, included_files = build_publication_figure_pack_zip(
                    universal_results=results,
                    pathways_state=pw_state,
                    drugs_state=dr_state,
                    ppi_state=ppi_state,
                    biomarker_state=bp_state,
                    confounding_state=cf_state,
                )
                st.session_state["universal_figpack_zip"] = {
                    "bytes": zip_bytes,
                    "files": included_files,
                    "sig": pack_sig,
                }
            except Exception as exc:
                st.error(f"Could not generate publication figure pack: {exc}")
                return

    saved_zip = st.session_state.get("universal_figpack_zip")
    with dl_col:
        if saved_zip and saved_zip.get("sig") == pack_sig and saved_zip.get("bytes"):
            safe_cohort = "".join(c if c.isalnum() else "_" for c in str(results.get("cohort_label", "AXIS")))[:36].strip("_")
            st.download_button(
                "⬇️ Download Publication Figure Pack (.zip)",
                data=saved_zip["bytes"],
                file_name=f"AXIS_300DPI_Figure_Pack_{safe_cohort or 'Cohort'}.zip",
                mime="application/zip",
                width="stretch",
                key="universal_figpack_dl_btn",
            )
        else:
            st.caption("Click **Generate 300-DPI Publication Pack (ZIP)** to render and unlock the download button.")

    if saved_zip and saved_zip.get("sig") == pack_sig:
        size_kb = len(saved_zip["bytes"]) / 1024.0
        with st.expander(f"Archive Contents ({len(saved_zip['files'])} files • {size_kb:.1f} KB)", expanded=False):
            st.code("\n".join(saved_zip["files"]), language="text")
