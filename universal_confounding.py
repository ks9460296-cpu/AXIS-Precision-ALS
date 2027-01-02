"""
Team AXIS — Automated Cell-Type Confounding Checker for AXIS Universal
Generalizes peer-review OLS residual decomposition across 3 canonical tissue presets
(Whole Blood / PBMC, Solid Tumor Microenvironment, CNS / Brain Tissue) to verify
whether discovered molecular subtypes reflect independent intracellular biology
or bulk cell-type composition shifts.

Styled to match AXIS's dark navy (#060B16) and electric cyan (#00D4FF) Biotech SaaS theme.
Strictly Research Use Only (RUO) — Clinical-Trial Stratification & Drug Discovery.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
import streamlit as st

TISSUE_LINEAGE_PRESETS: Dict[str, Dict[str, List[str]]] = {
    "Whole Blood / PBMC": {
        "Neutrophils": ["CSF3R", "FCGR3B", "CXCR2", "S100A8", "S100A9"],
        "Lymphocytes": ["CD3D", "CD3E", "CD19", "MS4A1", "NKG7"],
        "Monocytes": ["CD14", "LYZ", "VCAN", "FCN1"],
        "Erythroid/RBC": ["HBA1", "HBA2", "HBB", "ALAS2", "GYPA"],
    },
    "Solid Tumor Microenvironment": {
        "T-Cells": ["CD3D", "CD3E", "CD8A"],
        "B-Cells": ["CD19", "MS4A1", "CD79A"],
        "Myeloid/Macrophages": ["CD68", "CD163", "CSF1R", "LYZ"],
        "Fibroblasts/CAF": ["COL1A1", "COL1A2", "FAP", "ACTA2"],
        "Endothelial": ["PECAM1", "VWF", "CDH5"],
        "Epithelial": ["EPCAM", "KRT8", "KRT18"],
    },
    "CNS / Brain Tissue": {
        "Neurons": ["RBFOX3", "SYT1", "SNAP25", "MAP2"],
        "Astrocytes": ["GFAP", "AQP4", "ALDH1L1", "SLC1A2"],
        "Microglia": ["CX3CR1", "P2RY12", "TMEM119", "AIF1"],
        "Oligodendrocytes": ["MBP", "PLP1", "MOG", "OLIG2"],
    },
}

CYAN = "#00D4FF"
SKY = "#38BDF8"
AMBER = "#F59E0B"
VIOLET = "#A78BFA"
EMERALD = "#34D399"
SLATE = "#64748B"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"

CLUSTER_PALETTE: List[str] = [CYAN, AMBER, VIOLET, EMERALD, SKY]


def _normalize_gene_matrix(expr_df: pd.DataFrame) -> pd.DataFrame:
    df = expr_df.copy()
    df.index = pd.Index([str(g).strip().upper() for g in df.index], name="Gene")
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.index.duplicated().any():
        df = df.groupby(level=0, sort=False).mean()
    return df.fillna(0.0)


def _zscore_rows(mat: np.ndarray) -> np.ndarray:
    mean = np.mean(mat, axis=1, keepdims=True)
    std = np.std(mat, axis=1, ddof=0, keepdims=True)
    std = np.where(std < 1e-12, 1.0, std)
    return np.nan_to_num((mat - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)


def _fit_ols_residuals(
    X_lineage_tr: np.ndarray,
    Y_panel_tr: np.ndarray,
    X_lineage_va: Optional[np.ndarray] = None,
    Y_panel_va: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    Regress each panel gene column in Y_panel against X_lineage + intercept via OLS.
    Returns (resid_tr, resid_va, r2_per_gene_tr).
    """
    n_tr = X_lineage_tr.shape[0]
    D_tr = np.column_stack([np.ones(n_tr, dtype=np.float64), X_lineage_tr])
    coef, _, _, _ = np.linalg.lstsq(D_tr, Y_panel_tr, rcond=None)
    pred_tr = D_tr @ coef
    resid_tr = Y_panel_tr - pred_tr

    ss_res = np.sum(resid_tr ** 2, axis=0)
    y_mean = np.mean(Y_panel_tr, axis=0, keepdims=True)
    ss_tot = np.sum((Y_panel_tr - y_mean) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 1e-12, 1.0 - (ss_res / ss_tot), 0.0)
    r2 = np.clip(np.nan_to_num(r2, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    resid_va = None
    if X_lineage_va is not None and Y_panel_va is not None:
        D_va = np.column_stack([np.ones(X_lineage_va.shape[0], dtype=np.float64), X_lineage_va])
        resid_va = Y_panel_va - (D_va @ coef)
    return resid_tr, resid_va, r2


def _eval_auc_fold(y_va: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    if len(np.unique(y_va)) < n_classes:
        return float("nan")
    if n_classes == 2:
        return float(roc_auc_score(y_va, probs[:, 1]))
    return float(roc_auc_score(y_va, probs, multi_class="ovr", average="macro"))


def _verdict_from_residual_auc(res_auc: float) -> str:
    if res_auc >= 0.70:
        return "Independent Intracellular Signal Verified"
    if res_auc >= 0.60:
        return "Moderate Residual Signal"
    return "Primarily Composition-Driven"


def run_celltype_confounding_check(
    expr_df: pd.DataFrame,
    cluster_labels: Sequence,
    panel_genes: Sequence[str],
    tissue_preset: str = "Whole Blood / PBMC",
    n_splits: int = 5,
) -> dict:
    """
    Run OLS cell-type confounding decomposition across canonical lineage markers.

    Compares 3 Stratified K-Fold CV Logistic Regression models:
      1. Cell-Type Composition Alone
      2. Cell-Type-Adjusted Residuals Alone (OLS residualized inside each fold)
      3. Full Unadjusted Panel
    """
    if expr_df is None or expr_df.empty:
        return {
            "status": "error",
            "message": "Expression matrix is empty.",
            "tissue_preset": tissue_preset,
            "detected_lineages": [],
            "skipped_lineages": [],
            "lineage_stats_df": pd.DataFrame(),
            "verdict": "Unavailable",
        }

    preset_map = TISSUE_LINEAGE_PRESETS.get(tissue_preset, TISSUE_LINEAGE_PRESETS["Whole Blood / PBMC"])
    norm_mat = _normalize_gene_matrix(expr_df)
    labels_raw = np.asarray(list(cluster_labels), dtype=object)
    if norm_mat.shape[1] != len(labels_raw):
        raise ValueError(
            f"Sample mismatch: expression matrix has {norm_mat.shape[1]} samples, "
            f"cluster_labels has {len(labels_raw)}."
        )

    # 1. Compute per-sample Z-scored lineage index for every lineage with >= 1 matched gene
    lineage_scores: Dict[str, np.ndarray] = {}
    lineage_matched_genes: Dict[str, List[str]] = {}
    skipped_lineages: List[str] = []

    available_genes = set(norm_mat.index.tolist())
    for lineage, markers in preset_map.items():
        matched = [m.strip().upper() for m in markers if m.strip().upper() in available_genes]
        if matched:
            sub = norm_mat.loc[matched].to_numpy(dtype=np.float64)
            z_sub = _zscore_rows(sub)
            lineage_scores[lineage] = np.mean(z_sub, axis=0)
            lineage_matched_genes[lineage] = matched
        else:
            skipped_lineages.append(lineage)

    detected_lineages = list(lineage_scores.keys())
    if len(detected_lineages) < 2:
        return {
            "status": "insufficient_markers",
            "message": (
                f"Only {len(detected_lineages)} lineage(s) detected for **{tissue_preset}** "
                f"(need ≥ 2 for confounding decomposition). Try switching the Tissue Preset "
                f"or verify gene identifiers are HGNC symbols."
            ),
            "tissue_preset": tissue_preset,
            "detected_lineages": detected_lineages,
            "skipped_lineages": skipped_lineages,
            "lineage_stats_df": pd.DataFrame(
                columns=["Lineage", "Matched_Markers", "Matched_Genes", "Test", "Statistic", "P_value"]
            ),
            "mean_r2_explained": 0.0,
            "cv_results": {},
            "cv_summary_df": pd.DataFrame(),
            "verdict": "Insufficient Lineage Markers",
        }

    lineage_scores_df = pd.DataFrame(lineage_scores, index=norm_mat.columns.astype(str))
    lineage_scores_df.index.name = "Sample_ID"

    # Match panel genes cleanly
    seen_p = set()
    matched_panel: List[str] = []
    for g in panel_genes:
        gs = str(g).strip().upper()
        if gs in available_genes and gs not in seen_p:
            seen_p.add(gs)
            matched_panel.append(gs)

    if len(matched_panel) < 2:
        return {
            "status": "insufficient_panel",
            "message": (
                f"Only {len(matched_panel)} panel gene(s) matched expression matrix "
                f"(need ≥ 2 to evaluate confounding decomposition)."
            ),
            "tissue_preset": tissue_preset,
            "detected_lineages": detected_lineages,
            "skipped_lineages": skipped_lineages,
            "lineage_scores_df": lineage_scores_df,
            "lineage_stats_df": pd.DataFrame(),
            "verdict": "Insufficient Panel Genes",
        }

    # 2. Lineage enrichment test across discovered clusters
    le = LabelEncoder()
    y = le.fit_transform(labels_raw.astype(str))
    classes = [str(c) for c in le.classes_]
    n_classes = len(classes)

    if n_classes < 2:
        raise ValueError("At least 2 clusters are required for cell-type confounding audit.")

    stat_rows: List[dict] = []
    for lin in detected_lineages:
        vals = lineage_scores_df[lin].to_numpy(dtype=np.float64)
        groups = [vals[y == cid] for cid in range(n_classes)]
        try:
            if n_classes == 2:
                stat_res = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
                test_name = "Mann-Whitney U"
            else:
                stat_res = stats.kruskal(*groups)
                test_name = "Kruskal-Wallis"
            stat_val = float(np.nan_to_num(stat_res.statistic, nan=0.0))
            pval = float(np.clip(np.nan_to_num(stat_res.pvalue, nan=1.0), 1e-300, 1.0))
        except Exception:
            test_name = "Mann-Whitney U" if n_classes == 2 else "Kruskal-Wallis"
            stat_val, pval = 0.0, 1.0
        stat_rows.append(
            {
                "Lineage": lin,
                "Matched_Markers": len(lineage_matched_genes[lin]),
                "Matched_Genes": ", ".join(lineage_matched_genes[lin]),
                "Test": test_name,
                "Statistic": round(stat_val, 3),
                "P_value": pval,
            }
        )

    lineage_stats_df = pd.DataFrame(stat_rows).sort_values("P_value", ascending=True).reset_index(drop=True)

    # 3. Full-cohort OLS residual decomposition (for reporting R² and residual inspection)
    X_lin = lineage_scores_df.to_numpy(dtype=np.float64)
    Y_pan = norm_mat.loc[matched_panel].to_numpy(dtype=np.float64).T  # n_samples x n_panel
    resid_full, _, r2_full = _fit_ols_residuals(X_lin, Y_pan)
    mean_r2 = float(np.mean(r2_full))
    gene_r2_df = (
        pd.DataFrame(
            {
                "Gene": matched_panel,
                "R2_Explained_By_CellTypes": np.round(r2_full, 4),
                "Residual_Variance_Frac": np.round(1.0 - r2_full, 4),
            }
        )
        .sort_values("R2_Explained_By_CellTypes", ascending=False)
        .reset_index(drop=True)
    )
    residuals_df = pd.DataFrame(resid_full.T, index=matched_panel, columns=norm_mat.columns.astype(str))
    residuals_df.index.name = "Gene"

    # 4. Leak-free Stratified K-Fold CV ROC-AUC comparison across 3 models
    min_class_count = int(np.bincount(y).min())
    effective_splits = min(int(n_splits), min_class_count)
    if effective_splits < 2:
        raise ValueError(f"Each cluster must have at least 2 samples for CV confounding audit (found {min_class_count}).")

    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)
    aucs_cell: List[float] = []
    aucs_resid: List[float] = []
    aucs_full: List[float] = []

    for tr_idx, va_idx in skf.split(Y_pan, y):
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Model 1: Cell-Type Composition Alone
        sc_c = StandardScaler()
        Xc_tr = sc_c.fit_transform(X_lin[tr_idx])
        Xc_va = sc_c.transform(X_lin[va_idx])
        clf_c = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(Xc_tr, y_tr)
        aucs_cell.append(_eval_auc_fold(y_va, clf_c.predict_proba(Xc_va), n_classes))

        # Model 2: Cell-Type-Adjusted Residuals Alone (OLS strictly fitted on training fold)
        R_tr, R_va, _ = _fit_ols_residuals(X_lin[tr_idx], Y_pan[tr_idx], X_lin[va_idx], Y_pan[va_idx])
        sc_r = StandardScaler()
        Xr_tr = sc_r.fit_transform(R_tr)
        Xr_va = sc_r.transform(R_va)
        clf_r = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(Xr_tr, y_tr)
        aucs_resid.append(_eval_auc_fold(y_va, clf_r.predict_proba(Xr_va), n_classes))

        # Model 3: Full Unadjusted Panel
        sc_f = StandardScaler()
        Xf_tr = sc_f.fit_transform(Y_pan[tr_idx])
        Xf_va = sc_f.transform(Y_pan[va_idx])
        clf_f = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(Xf_tr, y_tr)
        aucs_full.append(_eval_auc_fold(y_va, clf_f.predict_proba(Xf_va), n_classes))

    def _stats_dict(arr: List[float]) -> dict:
        clean = np.asarray([v for v in arr if np.isfinite(v)], dtype=np.float64)
        return {
            "mean": float(np.mean(clean)) if clean.size else 0.0,
            "std": float(np.std(clean, ddof=0)) if clean.size else 0.0,
            "fold_aucs": [round(float(v), 4) for v in clean.tolist()],
        }

    cv_results = {
        "Cell-Type Composition Alone": _stats_dict(aucs_cell),
        "Cell-Type-Adjusted Residuals Alone": _stats_dict(aucs_resid),
        "Full Unadjusted Panel": _stats_dict(aucs_full),
    }
    cv_summary_df = pd.DataFrame(
        [
            {
                "Model": model_name,
                "CV_AUC_Mean": round(vals["mean"], 4),
                "CV_AUC_Std": round(vals["std"], 4),
                "CV_Splits": effective_splits,
            }
            for model_name, vals in cv_results.items()
        ]
    )

    verdict = _verdict_from_residual_auc(cv_results["Cell-Type-Adjusted Residuals Alone"]["mean"])

    return {
        "status": "ok",
        "message": "",
        "tissue_preset": tissue_preset,
        "detected_lineages": detected_lineages,
        "skipped_lineages": skipped_lineages,
        "lineage_scores_df": lineage_scores_df,
        "lineage_stats_df": lineage_stats_df,
        "gene_r2_df": gene_r2_df,
        "residuals_df": residuals_df,
        "mean_r2_explained": round(mean_r2, 4),
        "cv_results": cv_results,
        "cv_summary_df": cv_summary_df,
        "effective_splits": int(effective_splits),
        "panel_genes_used": matched_panel,
        "cluster_labels": labels_raw.astype(str).tolist(),
        "classes": classes,
        "verdict": verdict,
    }


def _build_decomposition_bar_fig(cv_summary_df: pd.DataFrame, n_splits: int) -> go.Figure:
    colors = [AMBER, CYAN, SKY]
    short_labels = [
        "Cell-Type\nComposition",
        "Cell-Adjusted\nResiduals",
        "Full Unadjusted\nPanel",
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=short_labels,
            y=cv_summary_df["CV_AUC_Mean"],
            error_y=dict(
                type="data",
                array=cv_summary_df["CV_AUC_Std"],
                visible=True,
                color="#E2E8F0",
                thickness=1.6,
                width=6,
            ),
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.22)", width=0.8)),
            text=[f"{m:.3f}" for m in cv_summary_df["CV_AUC_Mean"]],
            textposition="outside",
            textfont=dict(size=11.5, color="#F8FAFC"),
            customdata=np.column_stack([cv_summary_df["Model"].values, cv_summary_df["CV_AUC_Std"].values]),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Mean CV ROC-AUC: %{y:.4f} ± %{customdata[1]:.4f}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.add_hline(
        y=0.50,
        line_dash="dash",
        line_color="rgba(248,113,113,0.75)",
        line_width=1.2,
        annotation_text="Random Chance (0.50)",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color="#FCA5A5"),
    )
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"Confounding Decomposition ({n_splits}-Fold CV ROC-AUC)",
            font=dict(size=14, color="#F8FAFC"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=410,
        margin=dict(l=48, r=24, t=56, b=52),
    )
    fig.update_xaxes(gridcolor="rgba(0,0,0,0)")
    fig.update_yaxes(title_text="Mean CV ROC-AUC", range=[0.0, 1.12], gridcolor=GRID_COLOR)
    return fig


def _build_lineage_enrichment_fig(
    lineage_scores_df: pd.DataFrame,
    cluster_labels: Sequence[str],
    classes: Sequence[str],
) -> go.Figure:
    fig = go.Figure()
    labels_arr = np.asarray(list(cluster_labels), dtype=str)
    for idx, cls_name in enumerate(classes):
        mask = labels_arr == cls_name
        color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
        xs = []
        ys = []
        for lin in lineage_scores_df.columns:
            vals = lineage_scores_df.loc[mask, lin].values
            xs.extend([lin] * len(vals))
            ys.extend(vals.tolist())
        fig.add_trace(
            go.Box(
                x=xs,
                y=ys,
                name=f"{cls_name} (n={int(mask.sum())})",
                marker=dict(color=color, size=4.5, opacity=0.75),
                line=dict(color=color, width=1.6),
                boxmean=True,
                hovertemplate="<b>%{x}</b><br>" + f"{cls_name}<br>Z-Score Index: %{{y:.2f}}<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text="Lineage Signature Enrichment Across Subtypes",
            font=dict(size=14, color="#F8FAFC"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=410,
        boxmode="group",
        margin=dict(l=48, r=20, t=56, b=52),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(6,11,22,0.5)",
            bordercolor="rgba(56,189,248,0.22)",
            borderwidth=1,
            font=dict(size=10),
        ),
    )
    fig.update_xaxes(title_text="Canonical Cell Lineage", gridcolor="rgba(0,0,0,0)")
    fig.update_yaxes(title_text="Mean Z-Score Lineage Index", gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.35)")
    return fig


def _resolve_panel_genes(universal_results: dict) -> Tuple[List[str], str]:
    """Use Day 12's extracted panel if available, else top 20 cluster markers from Day 8."""
    bp = st.session_state.get("universal_biomarker_panel")
    if bp and bp.get("panels_by_k") and bp.get("recommended_k") in bp["panels_by_k"]:
        rec_k = int(bp["recommended_k"])
        genes = bp["panels_by_k"][rec_k]["Gene"].astype(str).tolist()
        if len(genes) >= 2:
            return genes, f"Day 12 Biomarker Panel (k = {rec_k})"

    markers_by_cluster = universal_results.get("markers_by_cluster", {})
    collected: List[str] = []
    seen = set()
    for _, mdf in markers_by_cluster.items():
        if mdf is None or mdf.empty:
            continue
        for g in mdf["Gene"].head(20).astype(str).tolist():
            gu = g.strip().upper()
            if gu and gu not in seen:
                seen.add(gu)
                collected.append(gu)
            if len(collected) >= 20:
                break
        if len(collected) >= 20:
            break
    return collected, f"Top {len(collected)} Cluster Marker Genes (Day 8)"


def render_universal_confounding_section(universal_results: Optional[dict] = None) -> None:
    """Render Automated Cell-Type Confounding Checker UI inside AXIS Universal."""
    results = universal_results if universal_results is not None else st.session_state.get("universal_results")
    if not results or "norm_expr_df" not in results or "assignments_df" not in results:
        st.info("Run AXIS Universal subtyping above to unlock automated cell-type confounding checks.")
        return

    norm_expr_df: pd.DataFrame = results["norm_expr_df"]
    assignments_df: pd.DataFrame = results["assignments_df"]
    cohort_label = results.get("cohort_label", "AXIS Universal Cohort")
    panel_genes, panel_source = _resolve_panel_genes(results)

    st.caption(
        "Tests whether discovered molecular subtypes reflect **independent intracellular biology** "
        "or bulk cell-type proportion shifts using OLS residual decomposition (generalizing AXIS's "
        "peer-review `10_celltype_confounding_check.py`). Strictly Research Use Only (RUO)."
    )

    preset_options = list(TISSUE_LINEAGE_PRESETS.keys())
    rec_preset = str(results.get("recommended_tissue_preset", preset_options[0]))
    default_preset_idx = preset_options.index(rec_preset) if rec_preset in preset_options else 0

    c_preset, c_btn = st.columns([1.4, 1.8])
    with c_preset:
        preset_name = st.selectbox(
            "Tissue Lineage Preset",
            options=preset_options,
            index=default_preset_idx,
            key="universal_conf_preset",
        )
    with c_btn:
        st.markdown("<div style='height: 1.55rem;'></div>", unsafe_allow_html=True)
        run_btn = st.button(
            "🧬 Run Cell-Type Confounding Audit",
            type="primary",
            width="stretch",
            key="universal_conf_run_btn",
        )

    st.caption(f"Audit panel source: **{panel_source}** ({len(panel_genes)} candidate genes).")

    if run_btn:
        with st.spinner(f"Running OLS cell-type confounding audit ({preset_name})..."):
            try:
                conf_res = run_celltype_confounding_check(
                    expr_df=norm_expr_df,
                    cluster_labels=assignments_df["Cluster"].tolist(),
                    panel_genes=panel_genes,
                    tissue_preset=preset_name,
                    n_splits=5,
                )
                conf_res["panel_source_note"] = panel_source
                conf_res["cohort_label"] = cohort_label
                st.session_state["universal_confounding"] = conf_res
            except ValueError as exc:
                st.warning(str(exc))
                return
            except Exception as exc:
                st.error(f"Cell-type confounding audit error: {exc}")
                return

    saved = st.session_state.get("universal_confounding")
    if not saved:
        st.info(
            "Select a tissue preset and click **🧬 Run Cell-Type Confounding Audit** "
            "(never auto-fired on page load to keep startup fast)."
        )
        return

    if saved.get("status") != "ok":
        st.warning(saved.get("message", "Could not run cell-type confounding audit."))
        if saved.get("skipped_lineages"):
            st.caption("Skipped lineages (no matched markers): " + ", ".join(saved["skipped_lineages"]))
        return

    cv_res = saved["cv_results"]
    cell_auc = cv_res["Cell-Type Composition Alone"]
    resid_auc = cv_res["Cell-Type-Adjusted Residuals Alone"]
    mean_r2_pct = float(saved["mean_r2_explained"]) * 100.0
    verdict = saved["verdict"]

    # 4-card KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mean R² Explained by Cell Types", f"{mean_r2_pct:.1f}%", f"{len(saved['panel_genes_used'])} panel genes")
    k2.metric("Cell Counts Alone AUC", f"{cell_auc['mean']:.4f}", f"± {cell_auc['std']:.4f}")
    k3.metric("Cell-Adjusted Residuals AUC", f"{resid_auc['mean']:.4f}", f"± {resid_auc['std']:.4f}")
    k4.metric("Confounding Verdict", verdict.split(" ")[0], verdict)

    if saved.get("skipped_lineages"):
        st.caption(
            f"Detected **{len(saved['detected_lineages'])}** lineages ({', '.join(saved['detected_lineages'])}) • "
            f"Skipped (no markers present): {', '.join(saved['skipped_lineages'])}"
        )
    else:
        st.caption(f"Detected all **{len(saved['detected_lineages'])}** canonical lineages for **{saved['tissue_preset']}**.")

    # 2 side-by-side Plotly dark charts
    ch_l, ch_r = st.columns([1.0, 1.2])
    with ch_l:
        st.plotly_chart(
            _build_decomposition_bar_fig(saved["cv_summary_df"], saved["effective_splits"]),
            use_container_width=True,
        )
    with ch_r:
        st.plotly_chart(
            _build_lineage_enrichment_fig(
                saved["lineage_scores_df"],
                saved["cluster_labels"],
                saved["classes"],
            ),
            use_container_width=True,
        )

    st.markdown("##### Canonical Lineage Enrichment Statistics")
    st.dataframe(
        saved["lineage_stats_df"].style.format(
            {
                "Statistic": "{:.2f}",
                "P_value": "{:.3e}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Per-Gene Variance Explained by Cell-Type Composition (OLS R²)", expanded=False):
        st.dataframe(
            saved["gene_r2_df"].style.format(
                {
                    "R2_Explained_By_CellTypes": "{:.4f}",
                    "Residual_Variance_Frac": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # Combined tidy CSV export (decomposition summary + lineage stats)
    export_summary = saved["lineage_stats_df"].copy()
    export_summary.insert(0, "Tissue_Preset", saved["tissue_preset"])
    export_summary["Mean_R2_Explained_By_CellTypes"] = saved["mean_r2_explained"]
    export_summary["Cell_Alone_AUC"] = round(cell_auc["mean"], 4)
    export_summary["Residual_AUC"] = round(resid_auc["mean"], 4)
    export_summary["Verdict"] = verdict

    st.download_button(
        "📥 Export Confounding Audit (CSV)",
        data=export_summary.to_csv(index=False).encode("utf-8"),
        file_name="axis_universal_confounding_audit.csv",
        mime="text/csv",
        width="stretch",
        key="universal_conf_dl_csv",
    )
