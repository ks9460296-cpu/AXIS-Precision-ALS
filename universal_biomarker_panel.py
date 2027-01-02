"""
Team AXIS — Automated Zero-Leakage Biomarker Panel Extractor for AXIS Universal
Benchmarks compact k = 5, 10, 20, 30, 50-gene stratification panels via strict
leak-free Stratified K-Fold Cross-Validation (StandardScaler -> SelectKBest(f_classif)
-> LogisticRegression fitted strictly inside each training fold) for both binary (K=2)
and multiclass (K>=3) discovered subtypes, and exports portable JSON model weights
(zero pickle version drift).

Styled to match AXIS's dark navy (#060B16) and electric cyan (#00D4FF) Biotech SaaS theme.
Strictly Research Use Only (RUO) — Clinical-Trial Stratification & Drug Discovery.
"""

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
import streamlit as st

CYAN = "#00D4FF"
SKY = "#38BDF8"
AMBER = "#F59E0B"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"


def _compute_safe_fscores(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute finite ANOVA F-scores across genes, replacing NaN/Inf safely with 0."""
    fvals, _ = f_classif(X, y)
    return np.nan_to_num(fvals, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_fold_auc(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    """Compute binary or macro OvR multiclass ROC-AUC safely."""
    unique_val = np.unique(y_true)
    if len(unique_val) < n_classes:
        # Degenerate fold safety fallback
        return float("nan")
    if n_classes == 2:
        return float(roc_auc_score(y_true, probs[:, 1]))
    return float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))


def _serialize_portable_model(
    k: int,
    effective_splits: int,
    n_samples: int,
    classes: Sequence[str],
    selected_genes: Sequence[str],
    scaler: StandardScaler,
    clf: LogisticRegression,
    auc_mean: float,
    auc_std: float,
    acc_mean: float,
    acc_std: float,
    mean_stability: float,
) -> dict:
    """Serialize frozen scaler + LogisticRegression weights into a JSON-safe portable dict."""
    scale_clean = np.where(np.asarray(scaler.scale_, dtype=np.float64) < 1e-12, 1.0, scaler.scale_)
    return {
        "model_format": "axis_universal_portable_logreg_v1",
        "ruo_notice": "Strictly Research Use Only (RUO). Not for clinical diagnosis or consumer use.",
        "panel_size": int(k),
        "cv_splits": int(effective_splits),
        "n_samples": int(n_samples),
        "n_classes": int(len(classes)),
        "feature_names": [str(g) for g in selected_genes],
        "classes": [str(c) for c in classes],
        "scaler_mean": [round(float(v), 8) for v in np.nan_to_num(scaler.mean_, nan=0.0)],
        "scaler_scale": [round(float(v), 8) for v in np.nan_to_num(scale_clean, nan=1.0)],
        "coef": [
            [round(float(w), 8) for w in np.nan_to_num(row, nan=0.0)]
            for row in np.atleast_2d(clf.coef_)
        ],
        "intercept": [round(float(b), 8) for b in np.nan_to_num(np.atleast_1d(clf.intercept_), nan=0.0)],
        "cv_auc_mean": round(float(np.nan_to_num(auc_mean, nan=0.0)), 6),
        "cv_auc_std": round(float(np.nan_to_num(auc_std, nan=0.0)), 6),
        "cv_acc_mean": round(float(np.nan_to_num(acc_mean, nan=0.0)), 6),
        "cv_acc_std": round(float(np.nan_to_num(acc_std, nan=0.0)), 6),
        "mean_fold_stability_pct": round(float(np.nan_to_num(mean_stability, nan=0.0)), 2),
    }


def benchmark_zero_leakage_panels(
    expr_df: pd.DataFrame,
    cluster_labels: Sequence,
    k_grid: Sequence[int] = (5, 10, 20, 30, 50),
    n_splits: int = 5,
) -> dict:
    """
    Benchmark compact gene panels using strict zero-leakage Stratified K-Fold CV.

    Inside every fold: StandardScaler -> SelectKBest(f_classif, k=k) -> LogisticRegression
    are fitted exclusively on the training partition.

    Returns dict with keys:
      benchmark_df, recommended_k, panels_by_k, portable_models_by_k,
      effective_splits, n_classes, classes.
    """
    if expr_df is None or expr_df.empty:
        raise ValueError("Expression matrix is empty; run AXIS Universal subtyping first.")

    labels_raw = np.asarray(list(cluster_labels), dtype=object)
    if expr_df.shape[1] != len(labels_raw):
        raise ValueError(
            f"Sample count mismatch: expression matrix has {expr_df.shape[1]} columns, "
            f"but cluster_labels has {len(labels_raw)} entries."
        )

    le = LabelEncoder()
    y = le.fit_transform(labels_raw.astype(str))
    classes = [str(c) for c in le.classes_]
    n_classes = len(classes)
    if n_classes < 2:
        raise ValueError("At least 2 distinct subtypes are required to benchmark a classifier panel.")

    class_counts = np.bincount(y)
    min_class_count = int(class_counts.min())
    if min_class_count < 3:
        raise ValueError(
            f"Every cluster must contain at least 3 samples for Stratified K-Fold CV "
            f"(smallest cluster has {min_class_count}). Try reducing K or using a larger cohort."
        )

    effective_splits = min(int(n_splits), min_class_count)
    if effective_splits < 2:
        raise ValueError("Cannot run Stratified K-Fold CV with fewer than 2 splits.")

    # Convert to samples x genes float64 matrix and remove strictly constant genes
    mat = expr_df.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    stds = np.std(mat, axis=1)
    valid_mask = stds > 1e-12
    if int(valid_mask.sum()) < 2:
        raise ValueError("Expression matrix has fewer than 2 variable genes after filtering.")

    gene_names = expr_df.index.astype(str).to_numpy()[valid_mask]
    X = mat[valid_mask, :].T  # shape: n_samples x n_genes
    n_samples, n_genes = X.shape

    clean_k_grid = sorted({int(np.clip(int(k), 1, n_genes)) for k in k_grid if int(k) >= 1})
    if not clean_k_grid:
        clean_k_grid = [min(5, n_genes)]

    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=42)
    splits = list(skf.split(X, y))

    # Pre-fit fold scalers & ANOVA F-scores strictly on each training fold (zero leakage + fast reuse across k)
    fold_cache = []
    for train_idx, val_idx in splits:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_va = scaler.transform(X[val_idx])
        y_tr = y[train_idx]
        y_va = y[val_idx]
        f_tr = _compute_safe_fscores(X_tr, y_tr)
        fold_cache.append((X_tr, X_va, y_tr, y_va, f_tr))

    # Full-cohort scaled matrix & tie-break F-scores strictly for final frozen consensus model export
    scaler_full_all = StandardScaler()
    X_full_scaled = scaler_full_all.fit_transform(X)
    f_full = _compute_safe_fscores(X_full_scaled, y)

    bench_rows: List[dict] = []
    panels_by_k: Dict[int, pd.DataFrame] = {}
    portable_models_by_k: Dict[int, dict] = {}

    for k in clean_k_grid:
        fold_aucs: List[float] = []
        fold_accs: List[float] = []
        selection_counts = np.zeros(n_genes, dtype=np.float64)

        for X_tr, X_va, y_tr, y_va, _ in fold_cache:
            selector = SelectKBest(score_func=f_classif, k=k)
            X_tr_sel = selector.fit_transform(X_tr, y_tr)
            X_va_sel = selector.transform(X_va)
            sel_mask = selector.get_support()
            selection_counts[sel_mask] += 1.0

            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            clf.fit(X_tr_sel, y_tr)
            probs = clf.predict_proba(X_va_sel)
            preds = clf.predict(X_va_sel)

            fold_aucs.append(_compute_fold_auc(y_va, probs, n_classes))
            fold_accs.append(float(accuracy_score(y_va, preds)))

        auc_arr = np.asarray([v for v in fold_aucs if np.isfinite(v)], dtype=np.float64)
        auc_mean = float(np.mean(auc_arr)) if auc_arr.size else 0.0
        auc_std = float(np.std(auc_arr, ddof=0)) if auc_arr.size else 0.0
        acc_mean = float(np.mean(fold_accs))
        acc_std = float(np.std(fold_accs, ddof=0))

        stability_pct = (selection_counts / effective_splits) * 100.0

        # Select final consensus k genes ranked by fold stability, then full-cohort F-score
        order = np.lexsort((-f_full, -stability_pct))
        top_idx = order[:k]
        selected_genes = gene_names[top_idx].tolist()
        selected_stab = stability_pct[top_idx]

        # Fit final frozen portable StandardScaler + LogisticRegression on the k consensus genes
        scaler_final = StandardScaler()
        X_sel_scaled = scaler_final.fit_transform(X[:, top_idx])
        clf_final = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf_final.fit(X_sel_scaled, y)

        if n_classes == 2:
            abs_weights = np.abs(clf_final.coef_[0])
        else:
            abs_weights = np.mean(np.abs(clf_final.coef_), axis=0)

        panel_df = pd.DataFrame(
            {
                "Gene": selected_genes,
                "Abs_Weight": np.round(abs_weights.astype(np.float64), 5),
                "Fold_Stability_Pct": np.round(selected_stab.astype(np.float64), 1),
            }
        )
        panel_df = panel_df.sort_values(
            by=["Abs_Weight", "Fold_Stability_Pct", "Gene"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
        panel_df.insert(0, "Rank", np.arange(1, len(panel_df) + 1))

        # Re-order portable model feature vectors to match panel_df Rank order for clarity
        rank_map = {g: i for i, g in enumerate(selected_genes)}
        ranked_local_idx = [rank_map[g] for g in panel_df["Gene"].tolist()]
        ranked_global_idx = top_idx[ranked_local_idx]
        scaler_ranked = StandardScaler()
        X_ranked_scaled = scaler_ranked.fit_transform(X[:, ranked_global_idx])
        clf_ranked = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf_ranked.fit(X_ranked_scaled, y)

        mean_stab = float(panel_df["Fold_Stability_Pct"].mean())
        panels_by_k[k] = panel_df
        portable_models_by_k[k] = _serialize_portable_model(
            k=k,
            effective_splits=effective_splits,
            n_samples=n_samples,
            classes=classes,
            selected_genes=panel_df["Gene"].tolist(),
            scaler=scaler_ranked,
            clf=clf_ranked,
            auc_mean=auc_mean,
            auc_std=auc_std,
            acc_mean=acc_mean,
            acc_std=acc_std,
            mean_stability=mean_stab,
        )

        bench_rows.append(
            {
                "Panel_Size_k": int(k),
                "CV_AUC_Mean": round(auc_mean, 4),
                "CV_AUC_Std": round(auc_std, 4),
                "CV_Accuracy_Mean": round(acc_mean, 4),
                "CV_Accuracy_Std": round(acc_std, 4),
                "Mean_Fold_Stability_Pct": round(mean_stab, 1),
            }
        )

    benchmark_df = pd.DataFrame(bench_rows)
    max_auc = float(benchmark_df["CV_AUC_Mean"].max())
    candidates = benchmark_df[benchmark_df["CV_AUC_Mean"] >= (max_auc - 0.01)]
    recommended_k = int(candidates["Panel_Size_k"].min())
    benchmark_df["Recommended"] = benchmark_df["Panel_Size_k"] == recommended_k

    return {
        "benchmark_df": benchmark_df,
        "recommended_k": recommended_k,
        "panels_by_k": panels_by_k,
        "portable_models_by_k": portable_models_by_k,
        "effective_splits": int(effective_splits),
        "n_classes": int(n_classes),
        "classes": classes,
    }


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 410) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=14, color="#F8FAFC"), x=0.01, xanchor="left"),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=height,
        margin=dict(l=48, r=28, t=56, b=48),
        legend=dict(
            bgcolor="rgba(6,11,22,0.58)",
            bordercolor="rgba(56,189,248,0.24)",
            borderwidth=1,
            font=dict(size=10.5),
        ),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)")
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)")
    return fig


def _build_elbow_fig(benchmark_df: pd.DataFrame, recommended_k: int, n_splits: int) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=benchmark_df["Panel_Size_k"],
            y=benchmark_df["CV_AUC_Mean"],
            error_y=dict(
                type="data",
                array=benchmark_df["CV_AUC_Std"],
                visible=True,
                color="rgba(56,189,248,0.65)",
                thickness=1.4,
            ),
            mode="lines+markers",
            name=f"{n_splits}-Fold CV ROC-AUC (±1 SD)",
            line=dict(color=SKY, width=2.6),
            marker=dict(color="#1E3A5F", size=10, line=dict(color=CYAN, width=1.6)),
            hovertemplate=(
                "Panel Size k = %{x}<br>"
                "Mean CV AUC = %{y:.4f}<br>"
                "±1 SD = %{error_y.array:.4f}<extra></extra>"
            ),
        )
    )

    rec_row = benchmark_df[benchmark_df["Panel_Size_k"] == recommended_k].iloc[0]
    fig.add_trace(
        go.Scatter(
            x=[recommended_k],
            y=[float(rec_row["CV_AUC_Mean"])],
            mode="markers+text",
            name=f"Recommended k = {recommended_k}",
            marker=dict(
                symbol="star",
                color=AMBER,
                size=18,
                line=dict(color="#FFFFFF", width=1.2),
            ),
            text=[f"k={recommended_k} ({float(rec_row['CV_AUC_Mean']):.3f})"],
            textposition="bottom center",
            textfont=dict(size=11, color=AMBER),
            hovertemplate=(
                f"<b>Recommended k = {recommended_k}</b><br>"
                f"CV AUC = {float(rec_row['CV_AUC_Mean']):.4f} ± {float(rec_row['CV_AUC_Std']):.4f}<br>"
                f"CV Accuracy = {float(rec_row['CV_Accuracy_Mean']):.4f}<extra></extra>"
            ),
        )
    )

    y_low = max(0.0, float((benchmark_df["CV_AUC_Mean"] - benchmark_df["CV_AUC_Std"]).min()) - 0.08)
    y_high = min(1.04, float((benchmark_df["CV_AUC_Mean"] + benchmark_df["CV_AUC_Std"]).max()) + 0.06)
    fig.update_xaxes(
        title_text="Panel Size (Number of Genes, k)",
        tickmode="array",
        tickvals=benchmark_df["Panel_Size_k"].tolist(),
    )
    fig.update_yaxes(title_text="Mean CV ROC-AUC", range=[y_low, y_high])
    return _apply_dark_layout(fig, f"Panel Size (k) vs. {n_splits}-Fold CV ROC-AUC Elbow", height=410)


def _build_stability_bar_fig(panel_df: pd.DataFrame, selected_k: int) -> go.Figure:
    plot_df = panel_df.head(25).copy().iloc[::-1].reset_index(drop=True)
    colors = [CYAN if float(s) >= 80.0 else SKY for s in plot_df["Fold_Stability_Pct"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=plot_df["Abs_Weight"],
            y=plot_df["Gene"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.18)", width=0.6)),
            text=[f"{float(s):.0f}% stab." for s in plot_df["Fold_Stability_Pct"]],
            textposition="outside",
            textfont=dict(size=9.5, color="#CBD5E1"),
            customdata=np.column_stack([plot_df["Rank"].values, plot_df["Fold_Stability_Pct"].values]),
            hovertemplate=(
                "<b>%{y}</b> (Rank #%{customdata[0]})<br>"
                "|Model Weight|: %{x:.4f}<br>"
                "Fold Stability: %{customdata[1]:.1f}%<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.add_trace(go.Bar(x=[None], y=[None], orientation="h", marker=dict(color=CYAN), name="Stability ≥ 80%", showlegend=True))
    fig.add_trace(go.Bar(x=[None], y=[None], orientation="h", marker=dict(color=SKY), name="Stability < 80%", showlegend=True))

    x_max = float(plot_df["Abs_Weight"].max()) if not plot_df.empty else 1.0
    title_suffix = " (Top 25 Shown)" if len(panel_df) > 25 else ""
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"k = {selected_k} Biomarker Weight & Fold Stability{title_suffix}",
            font=dict(size=14, color="#F8FAFC"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=max(410, 22 * len(plot_df) + 115),
        margin=dict(l=18, r=70, t=58, b=46),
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
            font=dict(size=10),
        ),
    )
    fig.update_xaxes(
        title_text="Absolute Logistic Regression Weight",
        range=[0, max(x_max * 1.24, 0.1)],
        gridcolor=GRID_COLOR,
        zerolinecolor="rgba(148,163,184,0.28)",
    )
    fig.update_yaxes(automargin=True, gridcolor="rgba(0,0,0,0)")
    return fig


def render_universal_biomarker_section(universal_results: Optional[dict] = None) -> None:
    """Render Automated Zero-Leakage Biomarker Panel Extractor UI inside AXIS Universal."""
    results = universal_results if universal_results is not None else st.session_state.get("universal_results")
    if not results or "norm_expr_df" not in results or "assignments_df" not in results:
        st.info("Run AXIS Universal subtyping above to unlock zero-leakage biomarker panel extraction.")
        return

    norm_expr_df: pd.DataFrame = results["norm_expr_df"]
    assignments_df: pd.DataFrame = results["assignments_df"]
    cohort_label = results.get("cohort_label", "AXIS Universal Cohort")

    st.caption(
        "Benchmarks compact `k = 5, 10, 20, 30, 50`-gene diagnostic/stratification panels via strict "
        "**zero-leakage Stratified K-Fold CV** (`StandardScaler → SelectKBest(f_classif) → LogisticRegression` "
        "fitted inside each training fold only). Exports portable JSON weights with zero pickle drift. Strictly RUO."
    )

    c_folds, c_btn = st.columns([1.0, 2.2])
    with c_folds:
        n_splits = st.radio(
            "Cross-Validation Folds",
            options=[3, 5],
            index=1,
            horizontal=True,
            key="universal_bp_cv_folds",
        )
    with c_btn:
        st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
        run_btn = st.button(
            "🎯 Extract Zero-Leakage Biomarker Panel",
            type="primary",
            width="stretch",
            key="universal_bp_run_btn",
        )

    if run_btn:
        with st.spinner(f"Running leak-free {n_splits}-Fold CV panel benchmark on `{cohort_label}`..."):
            try:
                bp_res = benchmark_zero_leakage_panels(
                    expr_df=norm_expr_df,
                    cluster_labels=assignments_df["Cluster"].tolist(),
                    k_grid=(5, 10, 20, 30, 50),
                    n_splits=int(n_splits),
                )
                bp_res["cohort_label"] = cohort_label
                st.session_state["universal_biomarker_panel"] = bp_res
            except ValueError as exc:
                st.warning(str(exc))
                return
            except Exception as exc:
                st.error(f"Biomarker panel benchmark failed: {exc}")
                return

    saved = st.session_state.get("universal_biomarker_panel")
    if not saved:
        st.info(
            "Click **🎯 Extract Zero-Leakage Biomarker Panel** to benchmark `k = 5–50` gene panels "
            "(never auto-fired on page load to keep startup fast)."
        )
        return

    benchmark_df: pd.DataFrame = saved["benchmark_df"]
    rec_k = int(saved["recommended_k"])
    eff_splits = int(saved["effective_splits"])
    k_options = benchmark_df["Panel_Size_k"].tolist()
    default_idx = k_options.index(rec_k) if rec_k in k_options else 0

    selected_k = st.selectbox(
        "Select Panel Size (k) to Inspect & Export",
        options=k_options,
        index=default_idx,
        format_func=lambda k: f"k = {k} genes" + ("  ★ Recommended" if k == rec_k else ""),
        key="universal_bp_select_k",
    )

    sel_bench = benchmark_df[benchmark_df["Panel_Size_k"] == selected_k].iloc[0]
    panel_df: pd.DataFrame = saved["panels_by_k"][selected_k]
    portable_model: dict = saved["portable_models_by_k"][selected_k]

    # 4-card KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recommended Panel Size (k)", f"k = {rec_k}", f"Viewing k = {selected_k}")
    k2.metric(
        f"{eff_splits}-Fold CV ROC-AUC",
        f"{float(sel_bench['CV_AUC_Mean']):.4f}",
        f"± {float(sel_bench['CV_AUC_Std']):.4f}",
    )
    k3.metric(
        f"{eff_splits}-Fold CV Accuracy",
        f"{float(sel_bench['CV_Accuracy_Mean']):.1%}",
        f"± {float(sel_bench['CV_Accuracy_Std']):.1%}",
    )
    k4.metric(
        "Mean Gene Fold Stability (%)",
        f"{float(sel_bench['Mean_Fold_Stability_Pct']):.1f}%",
        f"{len(saved['classes'])} classes",
    )

    # 2 side-by-side Plotly dark charts
    ch_l, ch_r = st.columns([1.0, 1.15])
    with ch_l:
        st.plotly_chart(
            _build_elbow_fig(benchmark_df, rec_k, eff_splits),
            use_container_width=True,
        )
    with ch_r:
        st.plotly_chart(
            _build_stability_bar_fig(panel_df, selected_k),
            use_container_width=True,
        )

    st.markdown(f"##### Consensus {selected_k}-Gene Biomarker Panel Table")
    st.dataframe(
        panel_df.style.format(
            {
                "Abs_Weight": "{:.4f}",
                "Fold_Stability_Pct": "{:.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    # 1-click CSV & Portable JSON exports
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "📥 Export Biomarker Panel (CSV)",
            data=panel_df.to_csv(index=False).encode("utf-8"),
            file_name=f"axis_universal_biomarker_panel_k{selected_k}.csv",
            mime="text/csv",
            width="stretch",
            key="universal_bp_dl_csv",
        )
    with dl2:
        json_bytes = json.dumps(portable_model, indent=2).encode("utf-8")
        st.download_button(
            "📥 Export Portable Frozen Model (JSON)",
            data=json_bytes,
            file_name=f"axis_universal_portable_model_k{selected_k}.json",
            mime="application/json",
            width="stretch",
            key="universal_bp_dl_json",
        )

    st.caption(
        "Strictly **Research Use Only (RUO)**. Portable JSON model weights run via pure NumPy with zero "
        "`scikit-learn` pickle drift across Python/library versions."
    )
