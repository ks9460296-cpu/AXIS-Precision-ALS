"""
Team AXIS — AXIS Universal: Disease-Agnostic RNA-seq / Microarray Subtyping Engine
Automated normalization, HVG selection, PCA dimensionality reduction, Silhouette-guided
K-Means clustering, and vectorized Welch's t-test differential marker discovery.

Styled to match AXIS's dark navy (#060B16) and electric cyan (#00D4FF) Biotech SaaS theme.
Strictly Research Use Only (RUO) — Clinical-Trial Stratification & Drug Discovery.
"""

import gzip
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
try:
    import plotly.graph_objects as go
except ImportError:  # pragma: no cover - optional for headless FastAPI/Docker deployments
    go = None
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
try:
    import streamlit as st
except ImportError:  # pragma: no cover - optional for headless FastAPI/Docker deployments
    st = None


def _cache_data(**kwargs):
    if st is not None:
        return st.cache_data(**kwargs)
    return lambda fn: fn

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "als_ideathon_outputs")
DEMO_GZ_PATH = os.path.join(BASE_DIR, "GSE234297_gene_raw_counts.txt.gz")

CYAN = "#00D4FF"
AMBER = "#F59E0B"
SKY = "#38BDF8"
VIOLET = "#A78BFA"
EMERALD = "#34D399"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"

CLUSTER_PALETTE: List[str] = [CYAN, AMBER, VIOLET, EMERALD, SKY]

_SAMPLE_ID_RE = re.compile(
    r"^(GSM\d+|TCGA[-_]|SRR\d+|ERR\d+|DRR\d+|CASE\d*|CTRL\d*|CONTROL\d*|SAMPLE[-_]?\d*|"
    r"SUBJ[-_]?\d*|PAT[-_]?\d*|PT[-_]?\d*|ALS[-_]?\d*|HC[-_]?\d*|DONOR[-_]?\d*|S\d+)$",
    re.IGNORECASE,
)
_GENE_ID_RE = re.compile(
    r"^(ENSG\d+(\.\d+)?|ENSMUSG\d+(\.\d+)?|ILMN_\d+|A_\d+_P\d+|\d{2,7}_[a-z_]*at|[A-Z][A-Z0-9-]{1,12})$"
)


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Vectorized Benjamini-Hochberg FDR adjustment returning values in [0, 1]."""
    p = np.asarray(pvals, dtype=np.float64)
    p = np.where(np.isfinite(p), p, 1.0)
    p = np.clip(p, 0.0, 1.0)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adj_ranked = ranked * n / np.arange(1, n + 1, dtype=np.float64)
    adj_ranked = np.minimum.accumulate(adj_ranked[::-1])[::-1]
    adj_ranked = np.clip(adj_ranked, 0.0, 1.0)
    adj = np.empty_like(p)
    adj[order] = adj_ranked
    return adj


def _looks_like_sample_ids(labels: pd.Index) -> float:
    """Return fraction of labels matching common bioinformatics sample ID patterns."""
    if len(labels) == 0:
        return 0.0
    sample_str = [str(x).strip() for x in labels[: min(len(labels), 200)]]
    hits = sum(1 for x in sample_str if _SAMPLE_ID_RE.match(x))
    return hits / len(sample_str)


def _looks_like_gene_ids(labels: pd.Index) -> float:
    """Return fraction of labels matching HGNC, Ensembl, or microarray probe patterns."""
    if len(labels) == 0:
        return 0.0
    sample_str = [str(x).strip() for x in labels[: min(len(labels), 200)]]
    hits = sum(1 for x in sample_str if _GENE_ID_RE.match(x) and not _SAMPLE_ID_RE.match(x))
    return hits / len(sample_str)


def _detect_raw_counts(values: np.ndarray) -> Tuple[bool, float, float]:
    """
    Detect raw/expected RNA-seq count matrices vs. already log-normalized arrays.

    Returns (is_raw_counts, max_val, integer_fraction).
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False, 0.0, 0.0
    min_val = float(np.min(finite))
    max_val = float(np.max(finite))
    if min_val < 0.0 or max_val <= 100.0:
        return False, max_val, 0.0
    # Sample up to 200k values deterministically for speed on huge matrices
    if finite.size > 200_000:
        stride = max(1, finite.size // 200_000)
        sample_vals = finite[::stride]
    else:
        sample_vals = finite
    int_frac = float(np.mean(np.isclose(sample_vals, np.round(sample_vals), atol=1e-6)))
    # Catch strict integer counts AND RSEM-style expected counts (e.g., GSE234297 max > 1e6, int_frac ~0.89)
    is_raw = bool(int_frac >= 0.80 or max_val > 1000.0)
    return is_raw, max_val, int_frac


def prepare_universal_matrix(
    df: pd.DataFrame,
    transpose: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """
    Standardize any uploaded RNA-seq or microarray expression matrix into genes x samples.

    Steps:
      1. Promote first identifier column to index if default RangeIndex is detected.
      2. Strip whitespace from row/column labels.
      3. Apply manual transpose toggle OR auto-detect transposed matrices
         (rows < cols, index resembles sample IDs, columns resemble gene symbols).
      4. Coerce entries to numeric, drop all-NaN rows/cols and constant-zero rows.
      5. Collapse duplicate gene names via mean aggregation.
      6. Auto-detect raw counts (non-negative, max > 100) and apply log2(CPM + 1).
    """
    if df is None or df.empty:
        return pd.DataFrame(), {
            "transposed": False,
            "orientation_note": "Empty input matrix.",
            "raw_counts_normalized": False,
            "normalization_applied": "None",
            "duplicates_collapsed": 0,
            "dropped_empty_or_zero_genes": 0,
            "n_genes_raw": 0,
            "n_genes_clean": 0,
            "n_samples_clean": 0,
            "max_input_value": 0.0,
            "integer_fraction": 0.0,
        }

    work = df.copy()

    # Promote first non-numeric column to index if user passed header=0 without index_col=0
    if isinstance(work.index, pd.RangeIndex) and work.shape[1] >= 2:
        first_col = work.columns[0]
        if work[first_col].dtype == object or str(first_col).strip().lower() in {
            "gene",
            "gene_symbol",
            "symbol",
            "entrezgeneid",
            "entrez_id",
            "ensembl_id",
            "probe",
            "probe_id",
            "id",
            "feature",
            "unnamed: 0",
        }:
            work = work.set_index(first_col)

    work.index = pd.Index([str(x).strip() for x in work.index], name="Gene")
    work.columns = pd.Index([str(x).strip() for x in work.columns])

    n_genes_raw_input = int(work.shape[0])
    transposed = False
    orientation_note = "Standard orientation (genes × samples)"

    if transpose:
        work = work.T
        work.index.name = "Gene"
        transposed = True
        orientation_note = "Manual transpose applied (samples × genes → genes × samples)"
    else:
        row_sample_score = _looks_like_sample_ids(work.index)
        col_sample_score = _looks_like_sample_ids(work.columns)
        col_gene_score = _looks_like_gene_ids(work.columns)
        row_gene_score = _looks_like_gene_ids(work.index)
        wide_transpose = work.shape[0] < work.shape[1] and (
            (row_sample_score >= 0.45 and row_sample_score > col_sample_score)
            or (col_gene_score >= 0.55 and row_gene_score < 0.30 and col_sample_score < 0.30)
        )
        strong_id_transpose = (
            row_sample_score >= 0.65
            and col_gene_score >= 0.65
            and row_gene_score < 0.25
            and col_sample_score < 0.25
        )
        if wide_transpose or strong_id_transpose:
            work = work.T
            work.index.name = "Gene"
            transposed = True
            orientation_note = "Auto-transposed (detected sample IDs on rows and genes on columns)"

    # Drop columns with blank/unnamed duplicate metadata or all-NaN after numeric coercion
    work = work.apply(pd.to_numeric, errors="coerce")
    work = work.dropna(axis=1, how="all")

    # Strip empty / NaN string gene IDs
    invalid_gene_mask = pd.Series(
        [g in {"", "nan", "NaN", "None", "NA", "null"} for g in work.index],
        index=work.index,
    )
    if invalid_gene_mask.any():
        work = work.loc[~invalid_gene_mask]

    n_before_drop = int(work.shape[0])
    work = work.dropna(axis=0, how="all")

    # Drop constant-zero rows (all finite values == 0)
    vals_for_zero = work.to_numpy(dtype=np.float64, copy=False)
    finite_mask = np.isfinite(vals_for_zero)
    has_nonzero = np.any(np.where(finite_mask, vals_for_zero != 0.0, False), axis=1)
    work = work.iloc[has_nonzero]
    dropped_genes = n_before_drop - int(work.shape[0])

    # Collapse duplicate gene identifiers by mean
    dup_count = int(work.index.duplicated().sum())
    if dup_count > 0:
        work = work.groupby(level=0, sort=False).mean()

    # Fill remaining isolated NaNs with gene median (fallback 0.0)
    if work.isna().any().any():
        row_med = work.median(axis=1).fillna(0.0)
        work = work.T.fillna(row_med).T

    # Auto-detect raw counts and apply log2(CPM + 1)
    vals = work.to_numpy(dtype=np.float64, copy=False)
    is_raw, max_val, int_frac = _detect_raw_counts(vals)
    if is_raw:
        lib_sizes = work.sum(axis=0).replace(0.0, np.nan)
        cpm = work.div(lib_sizes, axis=1) * 1e6
        cpm = cpm.fillna(0.0).clip(lower=0.0)
        norm_df = np.log2(cpm + 1.0)
        norm_label = "log2(CPM + 1) auto-applied (raw counts detected)"
    else:
        norm_df = work.copy()
        norm_label = "Pre-normalized scale retained (no raw-count transform needed)"

    norm_df.index.name = "Gene"
    prep_info = {
        "transposed": transposed,
        "orientation_note": orientation_note,
        "raw_counts_normalized": is_raw,
        "normalization_applied": norm_label,
        "duplicates_collapsed": dup_count,
        "dropped_empty_or_zero_genes": dropped_genes,
        "n_genes_raw": n_genes_raw_input,
        "n_genes_clean": int(norm_df.shape[0]),
        "n_samples_clean": int(norm_df.shape[1]),
        "max_input_value": round(max_val, 2),
        "integer_fraction": round(int_frac, 4),
    }
    return norm_df, prep_info


def _compute_cluster_markers_welch(
    norm_expr_df: pd.DataFrame,
    labels: np.ndarray,
    cluster_names: List[str],
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Vectorized cluster-vs-rest Welch's t-test with BH FDR across all expressed genes."""
    genes = norm_expr_df.index.to_numpy(dtype=object)
    X = norm_expr_df.to_numpy(dtype=np.float64, copy=False)

    markers_by_cluster: Dict[str, pd.DataFrame] = {}
    all_frames: List[pd.DataFrame] = []

    for cid, cname in enumerate(cluster_names):
        in_mask = labels == cid
        out_mask = ~in_mask
        n_in = int(in_mask.sum())
        n_out = int(out_mask.sum())
        if n_in < 2 or n_out < 2:
            empty = pd.DataFrame(
                columns=[
                    "Gene",
                    "Cluster",
                    "Log2FC",
                    "Mean_Cluster",
                    "Mean_Rest",
                    "T_Stat",
                    "P-value",
                    "Adj. P-value",
                    "Direction",
                ]
            )
            markers_by_cluster[cname] = empty
            continue

        g_in = X[:, in_mask]
        g_out = X[:, out_mask]

        mean_in = np.mean(g_in, axis=1)
        mean_out = np.mean(g_out, axis=1)
        log2fc = mean_in - mean_out

        # Compute variances to safely skip constant genes with zero t-test noise
        var_in = np.var(g_in, axis=1, ddof=1)
        var_out = np.var(g_out, axis=1, ddof=1)
        zero_var = (var_in == 0.0) & (var_out == 0.0)

        t_stat = np.zeros(X.shape[0], dtype=np.float64)
        pvals = np.ones(X.shape[0], dtype=np.float64)

        active = ~zero_var
        if np.any(active):
            res = stats.ttest_ind(
                g_in[active],
                g_out[active],
                axis=1,
                equal_var=False,
                nan_policy="omit",
            )
            t_act = np.asarray(res.statistic, dtype=np.float64)
            p_act = np.asarray(res.pvalue, dtype=np.float64)
            t_stat[active] = np.nan_to_num(t_act, nan=0.0, posinf=0.0, neginf=0.0)
            pvals[active] = np.clip(
                np.nan_to_num(p_act, nan=1.0, posinf=1.0, neginf=1e-300),
                1e-300,
                1.0,
            )

        # If both groups are strictly constant with distinct means, assign tiny finite p-value
        const_diff = zero_var & (np.abs(log2fc) > 1e-12)
        if np.any(const_diff):
            t_stat[const_diff] = np.sign(log2fc[const_diff]) * 1e3
            pvals[const_diff] = 1e-300

        fdr = _benjamini_hochberg(pvals)
        direction = np.where(log2fc >= 0.0, "Upregulated", "Downregulated")

        mdf = pd.DataFrame(
            {
                "Gene": genes,
                "Cluster": cname,
                "Log2FC": log2fc,
                "Mean_Cluster": mean_in,
                "Mean_Rest": mean_out,
                "T_Stat": t_stat,
                "P-value": pvals,
                "Adj. P-value": fdr,
                "Direction": direction,
            }
        )
        mdf = mdf.sort_values(
            by=["Adj. P-value", "Log2FC"],
            ascending=[True, False],
            key=lambda s: np.abs(s) if s.name == "Log2FC" else s,
        ).reset_index(drop=True)
        markers_by_cluster[cname] = mdf
        all_frames.append(mdf)

    all_markers_df = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    return markers_by_cluster, all_markers_df


def run_universal_subtyping(
    expr_df: pd.DataFrame,
    n_hvg: int = 2000,
    k_mode: str = "auto",
    fixed_k: int = 2,
    prep_info: Optional[dict] = None,
) -> dict:
    """
    Run disease-agnostic transcriptomic subtyping:
      - Auto-prepares raw counts / duplicates if prep_info is not provided.
      - Selects top min(n_hvg, n_genes) highly variable genes (by variance).
      - Applies gene-wise Z-scoring and PCA (n_components = min(10, n_samples - 1, n_features)).
      - Evaluates K-Means (n_init=20, random_state=42) for k = 2..min(5, n_samples - 1)
        via silhouette score; picks optimal k when k_mode == 'auto' or clamps fixed_k.
      - Runs vectorized Welch's t-test + BH FDR cluster-vs-rest marker gene discovery.
    """
    if prep_info is None:
        norm_expr_df, prep_info = prepare_universal_matrix(expr_df, transpose=False)
    else:
        norm_expr_df = expr_df.copy()

    n_genes, n_samples = norm_expr_df.shape
    if n_samples < 4:
        raise ValueError(f"AXIS Universal requires at least 4 samples (found {n_samples}).")
    if n_genes < 3:
        raise ValueError(f"AXIS Universal requires at least 3 expressed genes (found {n_genes}).")

    # Highly variable gene selection by variance across samples
    gene_vars = norm_expr_df.var(axis=1, ddof=1).fillna(0.0)
    nonzero_vars = gene_vars[gene_vars > 0.0]
    if len(nonzero_vars) < 2:
        raise ValueError("Expression matrix has fewer than 2 variable genes after filtering.")

    k_hvg = min(int(n_hvg), len(nonzero_vars))
    hvg_genes = nonzero_vars.nlargest(k_hvg).index.tolist()
    hvg_mat = norm_expr_df.loc[hvg_genes].to_numpy(dtype=np.float64, copy=True)

    # Gene-wise Z-score standardization across samples
    row_mean = np.mean(hvg_mat, axis=1, keepdims=True)
    row_std = np.std(hvg_mat, axis=1, ddof=0, keepdims=True)
    row_std = np.where(row_std < 1e-12, 1.0, row_std)
    z_samples = ((hvg_mat - row_mean) / row_std).T  # shape: n_samples x k_hvg
    z_samples = np.nan_to_num(z_samples, nan=0.0, posinf=0.0, neginf=0.0)

    # PCA dimensionality reduction
    n_pcs = min(10, n_samples - 1, z_samples.shape[1])
    pca = PCA(n_components=n_pcs, random_state=42)
    pca_coords = pca.fit_transform(z_samples)
    var_explained = pca.explained_variance_ratio_.astype(float).tolist()

    # Evaluate Silhouette scores across k = 2..min(5, n_samples - 1) on top informative PCs
    # (retains up to 10 PCs in pca_df while avoiding noise dilution from tail PCs in bulk RNA-seq)
    cluster_dims = min(5, n_pcs)
    cluster_coords = pca_coords[:, :cluster_dims]
    max_k = min(5, n_samples - 1)
    silhouette_scores: Dict[int, float] = {}
    labels_by_k: Dict[int, np.ndarray] = {}
    for k in range(2, max_k + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        raw_labels = km.fit_predict(cluster_coords)
        if len(np.unique(raw_labels)) < 2:
            sil = -1.0
        else:
            sil = float(silhouette_score(cluster_coords, raw_labels))
        silhouette_scores[k] = sil
        labels_by_k[k] = raw_labels

    if str(k_mode).lower().startswith("auto"):
        selected_k = max(silhouette_scores, key=lambda k: silhouette_scores[k])
    else:
        selected_k = int(np.clip(int(fixed_k), 2, max_k))

    chosen_raw_labels = labels_by_k[selected_k]
    best_silhouette = float(silhouette_scores[selected_k])

    # Re-index cluster IDs deterministically by descending cluster size (ties broken by mean PC1)
    cluster_order = sorted(
        range(selected_k),
        key=lambda cid: (
            -int(np.sum(chosen_raw_labels == cid)),
            float(np.mean(pca_coords[chosen_raw_labels == cid, 0])),
        ),
    )
    remap = {old: new for new, old in enumerate(cluster_order)}
    ordered_labels = np.array([remap[int(lbl)] for lbl in chosen_raw_labels], dtype=int)
    cluster_names = [f"Cluster_{i + 1}" for i in range(selected_k)]
    cluster_str = [cluster_names[i] for i in ordered_labels]

    pc_cols = [f"PC{i + 1}" for i in range(n_pcs)]
    pca_df = pd.DataFrame(pca_coords, columns=pc_cols)
    pca_df.insert(0, "Cluster", cluster_str)
    pca_df.insert(0, "Sample_ID", norm_expr_df.columns.astype(str).tolist())

    assignments_df = pca_df[["Sample_ID", "Cluster", "PC1", "PC2"]].copy()

    markers_by_cluster, all_markers_df = _compute_cluster_markers_welch(
        norm_expr_df=norm_expr_df,
        labels=ordered_labels,
        cluster_names=cluster_names,
    )

    return {
        "assignments_df": assignments_df,
        "pca_df": pca_df,
        "var_explained": var_explained,
        "silhouette_scores": silhouette_scores,
        "selected_k": selected_k,
        "best_silhouette": best_silhouette,
        "markers_by_cluster": markers_by_cluster,
        "all_markers_df": all_markers_df,
        "norm_expr_df": norm_expr_df,
        "hvg_genes": hvg_genes,
        "prep_info": prep_info,
    }


@_cache_data(show_spinner=False)
def _load_offline_entrez_to_symbol() -> Dict[str, str]:
    """Build offline Entrez->HGNC map from tracked AXIS CSV outputs for readable demo markers."""
    mapping: Dict[str, str] = {}
    try:
        from qc_normalizer import ENTREZ_TO_HGNC
        for k, v in ENTREZ_TO_HGNC.items():
            mapping[str(k).strip()] = str(v).strip()
    except Exception:
        pass

    for fname, eid_col, sym_col in [
        ("consensus_biomarker_panel_k20.csv", "Entrez_ID", "Gene_Symbol"),
        ("nb_glm_ALS-SG_DEGs_vs_Control.csv", "EntrezGeneID", "Symbol"),
        ("nb_glm_ALS-Ox_DEGs_vs_Control.csv", "EntrezGeneID", "Symbol"),
    ]:
        fpath = os.path.join(OUT_DIR, fname)
        if not os.path.exists(fpath):
            continue
        try:
            sub = pd.read_csv(fpath, usecols=[eid_col, sym_col])
            for eid, sym in zip(sub[eid_col], sub[sym_col]):
                es = str(eid).strip()
                ss = str(sym).strip()
                if es and ss and ss.lower() not in {"nan", "none"}:
                    mapping.setdefault(es, ss)
        except Exception:
            continue
    return mapping


@_cache_data(show_spinner=False)
def load_gse234297_demo_matrix() -> pd.DataFrame:
    """Load GSE234297 sALS raw counts (N=96 cases) with offline Entrez->HGNC symbol labels."""
    if not os.path.exists(DEMO_GZ_PATH):
        return pd.DataFrame()
    with gzip.open(DEMO_GZ_PATH, "rt") as f:
        df = pd.read_csv(f, sep="\t", index_col=0)
    case_cols = [c for c in df.columns if "case" in str(c).lower() or "als" in str(c).lower()]
    if case_cols:
        df = df[case_cols]
    eid_map = _load_offline_entrez_to_symbol()
    df.index = pd.Index(
        [eid_map.get(str(idx).strip(), str(idx).strip()) for idx in df.index],
        name="Gene",
    )
    return df


def _apply_dark_plotly_theme(fig: Any, title: str, height: int = 420) -> Any:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=14, color="#F8FAFC"), x=0.01, xanchor="left"),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=height,
        margin=dict(l=52, r=24, t=54, b=48),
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


def _build_pca_fig(pca_df: pd.DataFrame, var_explained: List[float]) -> Any:
    pc1_pct = var_explained[0] * 100.0 if len(var_explained) > 0 else 0.0
    pc2_pct = var_explained[1] * 100.0 if len(var_explained) > 1 else 0.0
    fig = go.Figure()

    clusters = sorted(pca_df["Cluster"].unique().tolist(), key=lambda s: int(s.split("_")[-1]))
    for idx, cname in enumerate(clusters):
        sub = pca_df[pca_df["Cluster"] == cname]
        color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=sub["PC1"],
                y=sub["PC2"],
                mode="markers",
                name=f"{cname} (n={len(sub)})",
                marker=dict(
                    color=color,
                    size=9.5,
                    opacity=0.90,
                    line=dict(color="rgba(255,255,255,0.45)", width=0.8),
                ),
                customdata=np.column_stack([sub["Sample_ID"].values, sub["Cluster"].values]),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Subtype: %{customdata[1]}<br>"
                    "PC1: %{x:.2f}<br>"
                    "PC2: %{y:.2f}<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(title_text=f"PC1 ({pc1_pct:.1f}% variance)")
    fig.update_yaxes(title_text=f"PC2 ({pc2_pct:.1f}% variance)")
    return _apply_dark_plotly_theme(fig, "PCA Subtype Scatter (PC1 vs. PC2)", height=420)


def _build_silhouette_fig(silhouette_scores: Dict[int, float], selected_k: int) -> Any:
    ks = sorted(silhouette_scores.keys())
    scores = [silhouette_scores[k] for k in ks]
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=ks,
            y=scores,
            mode="lines+markers",
            name="Silhouette Score",
            line=dict(color=SKY, width=2.5),
            marker=dict(color="#1E3A5F", size=10, line=dict(color=CYAN, width=1.6)),
            hovertemplate="K = %{x}<br>Silhouette = %{y:.4f}<extra></extra>",
        )
    )

    sel_score = silhouette_scores[selected_k]
    fig.add_trace(
        go.Scatter(
            x=[selected_k],
            y=[sel_score],
            mode="markers+text",
            name=f"Selected K = {selected_k}",
            marker=dict(color=CYAN, size=16, line=dict(color="#F8FAFC", width=2.0)),
            text=[f"K={selected_k} ({sel_score:.3f})"],
            textposition="top center",
            textfont=dict(size=11, color=CYAN),
            hovertemplate="<b>Selected K = %{x}</b><br>Silhouette = %{y:.4f}<extra></extra>",
        )
    )

    y_min = min(0.0, min(scores) - 0.08)
    y_max = min(1.05, max(scores) + 0.14)
    fig.update_xaxes(title_text="Number of Clusters (K)", tickmode="array", tickvals=ks)
    fig.update_yaxes(title_text="Mean Silhouette Score", range=[y_min, y_max])
    return _apply_dark_plotly_theme(fig, "Silhouette Score vs. K (Cluster Optimization)", height=420)


def render_universal_subtyping_tab() -> None:
    """Render the AXIS Universal disease-agnostic RNA-seq/microarray subtyping tab."""
    st.markdown(
        """
        <div class="axis-card" style="border-left: 3px solid #00D4FF; margin-bottom: 0.9rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div>
                    <h4 style="margin:0; color:#F8FAFC;">AXIS Universal — Disease-Agnostic Transcriptomic Subtyping Engine</h4>
                    <p style="margin:4px 0 0 0; color:#94A3B8; font-size:0.88rem;">
                        Upload any bulk RNA-seq raw count, TPM/FPKM, or microarray matrix (oncology, Alzheimer's, Parkinson's,
                        autoimmune, or general GEO cohorts) to discover de novo molecular subtypes and Welch/FDR marker genes.
                    </p>
                </div>
                <span style="font-size:0.72rem; letter-spacing:0.06em; padding:4px 10px; border-radius:999px;
                             background:rgba(0,212,255,0.12); border:1px solid rgba(0,212,255,0.38); color:#7CE8FF; font-weight:600;">
                    RESEARCH USE ONLY
                </span>
            </div>
        </div>
        <div class="axis-privacy-badge">
            🔒 <b>Zero-Retention Ephemeral Processing:</b> Uploaded disease cohorts are normalized and clustered strictly in RAM — never written to disk, logged, or persisted across sessions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    source_mode = st.radio(
        "Cohort Data Source",
        [
            "Upload CSV/TSV",
            "Fetch from NCBI GEO (GSE...)",
            "Built-In Demo Cohort",
        ],
        horizontal=True,
        index=0,
        key="universal_source_radio",
    )

    uploaded = None
    load_demo = False
    transpose_flag = False

    if source_mode == "Upload CSV/TSV":
        col_up, col_opt = st.columns([2.2, 1.0])
        with col_up:
            uploaded = st.file_uploader(
                "Upload Expression Matrix (CSV or TSV)",
                type=["csv", "tsv", "txt"],
                key="universal_matrix_upload",
                help="Accepts raw integer/expected counts or log-normalized matrices. Auto-detects delimiter and orientation.",
            )
        with col_opt:
            st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
            transpose_flag = st.checkbox(
                "Transpose matrix (samples × genes → genes × samples)",
                value=False,
                key="universal_transpose_toggle",
            )
    elif source_mode == "Fetch from NCBI GEO (GSE...)":
        from geo_fetcher import render_geo_fetcher_panel

        render_geo_fetcher_panel()
        transpose_flag = st.checkbox(
            "Transpose fetched matrix (samples × genes → genes × samples)",
            value=False,
            key="universal_transpose_toggle",
        )
    else:
        from demo_case_studies import DEMO_COHORT_OPTIONS

        demo_keys = list(DEMO_COHORT_OPTIONS.keys())
        demo_labels = [str(DEMO_COHORT_OPTIONS[k]["picker_label"]) for k in demo_keys]
        d_col1, d_col2 = st.columns([2.1, 1.1])
        with d_col1:
            selected_demo_label = st.selectbox(
                "Select Built-In Demo Cohort",
                options=demo_labels,
                index=0,
                key="universal_demo_picker",
            )
            selected_demo_key = demo_keys[demo_labels.index(selected_demo_label)]
        with d_col2:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            load_demo = st.button(
                "Load Demo Cohort",
                key="universal_load_demo_btn",
                width="stretch",
                type="primary",
            )
        st.caption(str(DEMO_COHORT_OPTIONS[selected_demo_key]["caption"]))

    c_hvg, c_kmode, c_kfixed = st.columns([1.8, 1.2, 1.0])
    with c_hvg:
        n_hvg = st.slider(
            "Highly Variable Genes (HVG) for PCA & Clustering",
            min_value=250,
            max_value=5000,
            value=2000,
            step=250,
            key="universal_hvg_slider",
        )
    with c_kmode:
        k_choice = st.radio(
            "Cluster Selection Mode",
            ["Auto (Silhouette)", "Manual K"],
            horizontal=True,
            key="universal_kmode_radio",
        )
    with c_kfixed:
        fixed_k = st.selectbox(
            "Manual K",
            options=[2, 3, 4, 5],
            index=0,
            disabled=(k_choice == "Auto (Silhouette)"),
            key="universal_fixed_k_select",
        )

    DOWNSTREAM_KEYS = (
        "universal_pathways",
        "universal_drugs",
        "universal_ppi",
        "universal_biomarker_panel",
        "universal_confounding",
        "universal_figpack_zip",
    )
    DOWNSTREAM_WIDGET_KEYS = (
        "universal_conf_preset",
        "universal_ppi_anchors",
    )

    def _clear_downstream_state(reset_widgets: bool = False) -> None:
        for _k in DOWNSTREAM_KEYS:
            st.session_state.pop(_k, None)
        if reset_widgets:
            for _wk in DOWNSTREAM_WIDGET_KEYS:
                st.session_state.pop(_wk, None)

    # Track active dataset source in session state so switching controls updates cleanly
    if load_demo:
        from demo_case_studies import DEMO_COHORT_OPTIONS

        demo_meta = DEMO_COHORT_OPTIONS[selected_demo_key]
        prev_demo_key = st.session_state.get("universal_demo_key")
        if st.session_state.get("universal_source") != "demo" or prev_demo_key != selected_demo_key:
            _clear_downstream_state(reset_widgets=True)
        st.session_state["universal_source"] = "demo"
        st.session_state["universal_demo_key"] = selected_demo_key
        st.session_state["universal_source_label"] = str(demo_meta["source_label"])
        st.session_state["universal_is_synthetic"] = bool(demo_meta["is_synthetic"])
        st.session_state["universal_recommended_tissue_preset"] = str(demo_meta["recommended_tissue_preset"])
        st.session_state["universal_recommended_ppi_anchors"] = str(demo_meta["recommended_ppi_anchors"])
        st.session_state.pop("universal_uploaded_bytes", None)
    elif uploaded is not None:
        raw_bytes = uploaded.getvalue()
        prev_bytes = st.session_state.get("universal_uploaded_bytes")
        if (
            st.session_state.get("universal_source") != "upload"
            or st.session_state.get("universal_uploaded_name") != uploaded.name
            or prev_bytes != raw_bytes
        ):
            _clear_downstream_state(reset_widgets=True)
        st.session_state["universal_source"] = "upload"
        st.session_state["universal_source_label"] = uploaded.name
        st.session_state["universal_uploaded_bytes"] = raw_bytes
        st.session_state["universal_uploaded_name"] = uploaded.name
        st.session_state["universal_is_synthetic"] = False
        st.session_state["universal_recommended_tissue_preset"] = "Whole Blood / PBMC"
        st.session_state["universal_recommended_ppi_anchors"] = ""
        st.session_state.pop("universal_demo_key", None)

    source = st.session_state.get("universal_source")
    if not source:
        st.info(
            "Select a data source above — upload a CSV/TSV matrix, fetch a public `GSE...` cohort from NCBI GEO, "
            "or switch to **Built-In Demo Cohort** to run automated molecular subtyping."
        )
        return

    # Load raw DataFrame according to active source
    is_synthetic = False
    recommended_tissue_preset = "Whole Blood / PBMC"
    recommended_ppi_anchors = ""

    if source == "demo":
        active_demo_key = st.session_state.get("universal_demo_key", "als_gse234297")
        if active_demo_key == "oncology_tumor":
            from demo_case_studies import build_oncology_tumor_benchmark

            raw_df, dmeta = build_oncology_tumor_benchmark()
            cohort_label = str(dmeta["label"])
            is_synthetic = bool(dmeta["is_synthetic"])
            recommended_tissue_preset = str(dmeta["recommended_tissue_preset"])
            recommended_ppi_anchors = str(dmeta["recommended_ppi_anchors"])
        elif active_demo_key == "alzheimers_cns":
            from demo_case_studies import build_alzheimers_cns_benchmark

            raw_df, dmeta = build_alzheimers_cns_benchmark()
            cohort_label = str(dmeta["label"])
            is_synthetic = bool(dmeta["is_synthetic"])
            recommended_tissue_preset = str(dmeta["recommended_tissue_preset"])
            recommended_ppi_anchors = str(dmeta["recommended_ppi_anchors"])
        else:
            raw_df = load_gse234297_demo_matrix()
            if raw_df.empty:
                st.error("Demo cohort `GSE234297_gene_raw_counts.txt.gz` not found in the repository.")
                return
            cohort_label = st.session_state.get("universal_source_label", "GSE234297 Demo Cohort")
            is_synthetic = False
            recommended_tissue_preset = "Whole Blood / PBMC"
            recommended_ppi_anchors = ""
    elif source == "geo":
        raw_df = st.session_state.get("universal_geo_matrix", pd.DataFrame())
        if raw_df is None or raw_df.empty:
            st.warning("No GEO expression matrix loaded yet. Fetch a cohort and click **Load Matrix into AXIS Universal**.")
            return
        cohort_label = st.session_state.get("universal_source_label", "NCBI GEO Cohort")
    else:
        raw_bytes = st.session_state.get("universal_uploaded_bytes")
        fname = st.session_state.get("universal_uploaded_name", "uploaded_cohort.csv")
        if not raw_bytes:
            return
        try:
            import io
            sep = "\t" if fname.lower().endswith(".tsv") else None
            raw_df = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, engine="python", index_col=0)
        except Exception as exc:
            st.error(f"Could not parse uploaded matrix `{fname}`: {exc}")
            return
        cohort_label = fname

    k_mode_str = "auto" if k_choice == "Auto (Silhouette)" else "manual"
    is_pro = bool(st.session_state.get("axis_pro_unlocked", False)) if st is not None else True
    tier_info = None
    with st.spinner(f"Running AXIS Universal subtyping on {cohort_label}..."):
        try:
            norm_df, prep_info = prepare_universal_matrix(raw_df, transpose=transpose_flag)
            from auth_gate import apply_sample_tier_limit, render_tier_limit_banner

            norm_df, tier_info = apply_sample_tier_limit(
                norm_df,
                is_pro=is_pro,
                is_demo=(source == "demo"),
            )
            prep_info["n_samples_clean"] = int(norm_df.shape[1])
            results = run_universal_subtyping(
                norm_df,
                n_hvg=n_hvg,
                k_mode=k_mode_str,
                fixed_k=fixed_k,
                prep_info=prep_info,
            )
        except ValueError as exc:
            st.warning(str(exc))
            return
        except Exception as exc:
            st.error(f"AXIS Universal pipeline error: {exc}")
            return

    if tier_info and tier_info.get("truncated"):
        render_tier_limit_banner(tier_info)

    # Persist structured results and clear downstream outputs whenever cohort or clustering changes
    results["cohort_label"] = cohort_label
    results["is_synthetic"] = is_synthetic
    results["recommended_tissue_preset"] = recommended_tissue_preset
    results["recommended_ppi_anchors"] = recommended_ppi_anchors

    new_sig = (
        source,
        cohort_label,
        int(norm_df.shape[0]),
        int(norm_df.shape[1]),
        int(results["selected_k"]),
        tuple(results["assignments_df"]["Cluster"].astype(str).tolist()),
    )
    prev_sig = st.session_state.get("universal_results_signature")
    if prev_sig != new_sig:
        cohort_changed = (prev_sig is None) or (prev_sig[:2] != new_sig[:2])
        _clear_downstream_state(reset_widgets=cohort_changed)
        st.session_state["universal_results_signature"] = new_sig
    st.session_state["universal_results"] = results

    if is_synthetic:
        st.markdown(
            """
            <div style="padding:10px 14px; border-radius:10px; margin-bottom:0.85rem;
                        background:rgba(245,158,11,0.12); border:1px solid rgba(245,158,11,0.45);
                        border-left:4px solid #F59E0B; color:#FDE68A; font-size:0.86rem; line-height:1.45;">
                ℹ️ <b>Synthetic HGNC Benchmark for Workflow Evaluation</b> — upload your own CSV or fetch a live
                <code>GSE</code> accession above for real cohort analysis.
                Recommended Tissue Preset: <code>{preset}</code> &nbsp;•&nbsp;
                Recommended PPI Anchors: <code>{anchors}</code>
            </div>
            """.format(preset=recommended_tissue_preset, anchors=recommended_ppi_anchors),
            unsafe_allow_html=True,
        )

    # 4-card KPI row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Samples Analyzed (N)", f"{prep_info['n_samples_clean']}")
    k2.metric("HVGs Used", f"{len(results['hvg_genes']):,}")
    k3.metric(
        "Discovered Subtypes (K)",
        f"{results['selected_k']}",
        "Silhouette Auto" if k_mode_str == "auto" else "Manual K",
    )
    k4.metric("Silhouette Score", f"{results['best_silhouette']:.3f}")

    # Compact normalization & QC summary strip
    st.caption(
        f"**Active Cohort:** `{cohort_label}` &nbsp;•&nbsp; "
        f"**Genes Retained:** {prep_info['n_genes_clean']:,} "
        f"(dropped {prep_info['dropped_empty_or_zero_genes']:,} empty/zero, "
        f"collapsed {prep_info['duplicates_collapsed']:,} duplicates) &nbsp;•&nbsp; "
        f"**Orientation:** {prep_info['orientation_note']} &nbsp;•&nbsp; "
        f"**Scale:** {prep_info['normalization_applied']}"
    )

    # 2 side-by-side Plotly dark charts
    ch_left, ch_right = st.columns([1.25, 1.0])
    with ch_left:
        st.plotly_chart(
            _build_pca_fig(results["pca_df"], results["var_explained"]),
            use_container_width=True,
        )
    with ch_right:
        st.plotly_chart(
            _build_silhouette_fig(results["silhouette_scores"], results["selected_k"]),
            use_container_width=True,
        )

    # Cluster Marker Genes Explorer
    st.markdown("#### Cluster Marker Genes Explorer (Welch's t-test, BH FDR)")
    cluster_names = list(results["markers_by_cluster"].keys())
    m_sel_col, m_dir_col, m_top_col = st.columns([1.1, 1.2, 0.9])
    with m_sel_col:
        selected_cluster = st.selectbox(
            "Inspect Cluster",
            options=cluster_names,
            key="universal_marker_cluster_select",
        )
    with m_dir_col:
        dir_filter = st.radio(
            "Direction Filter",
            ["Top Up & Down", "Upregulated Only", "Downregulated Only"],
            horizontal=True,
            key="universal_marker_dir_radio",
        )
    with m_top_col:
        top_n = st.selectbox("Rows Shown", [25, 50, 100, 250], index=0, key="universal_marker_topn")

    cdf = results["markers_by_cluster"].get(selected_cluster, pd.DataFrame())
    if not cdf.empty:
        if dir_filter == "Upregulated Only":
            disp_df = cdf[cdf["Log2FC"] > 0].head(top_n)
        elif dir_filter == "Downregulated Only":
            disp_df = cdf[cdf["Log2FC"] < 0].head(top_n)
        else:
            half = max(1, top_n // 2)
            up_df = cdf[cdf["Log2FC"] > 0].head(half)
            dn_df = cdf[cdf["Log2FC"] < 0].head(top_n - len(up_df))
            disp_df = pd.concat([up_df, dn_df], ignore_index=True)

        show_cols = ["Gene", "Log2FC", "P-value", "Adj. P-value", "Direction"]
        st.dataframe(
            disp_df[show_cols].style.format(
                {
                    "Log2FC": "{:+.3f}",
                    "P-value": "{:.3e}",
                    "Adj. P-value": "{:.3e}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info(f"Not enough samples in {selected_cluster} (need ≥ 2 in cluster and rest) for Welch's t-test.")

    # 1-click downloads
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "📥 Download Subtype Assignments (CSV)",
            data=results["assignments_df"].to_csv(index=False).encode("utf-8"),
            file_name="axis_universal_subtype_assignments.csv",
            mime="text/csv",
            width="stretch",
            key="universal_dl_assignments",
        )
    with dl2:
        export_markers = (
            results["all_markers_df"][["Cluster", "Gene", "Log2FC", "P-value", "Adj. P-value", "Direction"]]
            if not results["all_markers_df"].empty
            else pd.DataFrame(columns=["Cluster", "Gene", "Log2FC", "P-value", "Adj. P-value", "Direction"])
        )
        st.download_button(
            "📥 Download Cluster Marker Genes (CSV)",
            data=export_markers.to_csv(index=False).encode("utf-8"),
            file_name="axis_universal_cluster_markers.csv",
            mime="text/csv",
            width="stretch",
            key="universal_dl_markers",
        )

    st.divider()
    pw_subtab, drug_subtab, ppi_subtab, bp_subtab, conf_subtab, figpack_subtab = st.tabs(
        [
            "🔬 Live Pathway Enrichment (Enrichr)",
            "💊 Live Drug Repurposing (LINCS L1000)",
            "🕸️ Live PPI Network (STRING-db)",
            "🎯 Biomarker Panel Extractor",
            "🧪 Cell-Type Confounding Audit",
            "📦 300-DPI Figure Pack (ZIP)",
        ]
    )
    with pw_subtab:
        from universal_pathways import render_universal_pathway_section

        render_universal_pathway_section(results)
    with drug_subtab:
        from universal_drug_repurposing import render_universal_drug_section

        render_universal_drug_section(results)
    with ppi_subtab:
        from universal_ppi import render_universal_ppi_section

        render_universal_ppi_section(results)
    with bp_subtab:
        from universal_biomarker_panel import render_universal_biomarker_section

        render_universal_biomarker_section(results)
    with conf_subtab:
        from universal_confounding import render_universal_confounding_section

        render_universal_confounding_section(results)
    with figpack_subtab:
        from figure_pack_exporter import render_figure_pack_exporter_section

        render_figure_pack_exporter_section(results)

    st.caption(
        "Results are stored in active session memory (`universal_results`, `universal_pathways`, `universal_drugs`, "
        "`universal_ppi`, `universal_biomarker_panel`, `universal_confounding`, & `universal_figpack_zip`). Strictly Research Use Only (RUO)."
    )
