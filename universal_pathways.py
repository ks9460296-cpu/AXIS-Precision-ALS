"""
Team AXIS — Live Enrichr Pathway Enrichment Module for AXIS Universal
Queries Ma'ayan Lab Enrichr REST API (GO_Biological_Process_2023, KEGG_2021_Human,
Reactome_2022) for any discovered cluster's marker genes with caching, retry logic,
dark-theme Plotly visualizations, and CSV export.

Styled to match AXIS's dark navy (#060B16) and electric cyan (#00D4FF) Biotech SaaS theme.
Strictly Research Use Only (RUO) — Clinical-Trial Stratification & Drug Discovery.
"""

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ENRICHR_ADD_URL = "https://maayanlab.cloud/Enrichr/addList"
ENRICHR_ENRICH_URL = "https://maayanlab.cloud/Enrichr/enrich"

DEFAULT_LIBRARIES: Tuple[str, ...] = (
    "GO_Biological_Process_2023",
    "KEGG_2021_Human",
    "Reactome_2022",
)

LIBRARY_LABELS: Dict[str, str] = {
    "GO_Biological_Process_2023": "GO Biological Process 2023",
    "KEGG_2021_Human": "KEGG 2021 Human",
    "Reactome_2022": "Reactome 2022",
}

RESULT_COLUMNS: List[str] = [
    "Term",
    "Overlap",
    "P_value",
    "Adj_P_value",
    "Odds_Ratio",
    "Combined_Score",
    "Genes",
    "NegLog10_AdjP",
    "FDR_Significant",
]

CYAN = "#00D4FF"
SLATE_NS = "#64748B"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"


def _empty_enrichment_df() -> pd.DataFrame:
    return pd.DataFrame(columns=RESULT_COLUMNS)


def clean_gene_symbols(gene_list: Sequence[str]) -> List[str]:
    """Uppercase, strip, deduplicate, and exclude purely numeric IDs for Enrichr HGNC input."""
    seen = set()
    cleaned: List[str] = []
    for raw in gene_list:
        sym = str(raw).strip().upper()
        if not sym or sym in {"NAN", "NONE", "NA", "NULL"} or sym.isdigit():
            continue
        if sym not in seen:
            seen.add(sym)
            cleaned.append(sym)
    return sorted(cleaned)


def _parse_enrichr_rows(rows: list, top_n: int = 15) -> pd.DataFrame:
    """Parse Enrichr JSON enrichment rows into a sorted, NaN-safe DataFrame."""
    if not rows:
        return _empty_enrichment_df()

    parsed = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 7:
            continue
        term = str(row[1]).strip()
        try:
            pval = float(row[2])
        except (TypeError, ValueError):
            pval = 1.0
        try:
            odds_ratio = float(row[3])
        except (TypeError, ValueError):
            odds_ratio = 0.0
        try:
            combined_score = float(row[4])
        except (TypeError, ValueError):
            combined_score = 0.0

        raw_genes = row[5]
        if isinstance(raw_genes, (list, tuple)):
            overlap_genes = [str(g).strip() for g in raw_genes if str(g).strip()]
            overlap_val = str(len(overlap_genes))
            genes_str = ", ".join(overlap_genes)
        else:
            genes_str = str(raw_genes).strip()
            overlap_val = str(len([g for g in genes_str.split(",") if g.strip()])) if genes_str else "0"

        try:
            adj_p = float(row[6])
        except (TypeError, ValueError):
            adj_p = 1.0

        pval = float(np.clip(np.nan_to_num(pval, nan=1.0, posinf=1.0, neginf=1e-300), 1e-300, 1.0))
        adj_p = float(np.clip(np.nan_to_num(adj_p, nan=1.0, posinf=1.0, neginf=1e-300), 1e-300, 1.0))
        odds_ratio = float(np.nan_to_num(odds_ratio, nan=0.0, posinf=0.0, neginf=0.0))
        combined_score = float(np.nan_to_num(combined_score, nan=0.0, posinf=0.0, neginf=0.0))
        neg_log10 = float(-np.log10(np.clip(adj_p, 1e-300, 1.0)))

        parsed.append(
            {
                "Term": term,
                "Overlap": overlap_val,
                "P_value": pval,
                "Adj_P_value": adj_p,
                "Odds_Ratio": odds_ratio,
                "Combined_Score": combined_score,
                "Genes": genes_str,
                "NegLog10_AdjP": neg_log10,
                "FDR_Significant": bool(adj_p < 0.05),
            }
        )

    if not parsed:
        return _empty_enrichment_df()

    df = pd.DataFrame(parsed, columns=RESULT_COLUMNS)
    df = (
        df.sort_values(by=["Adj_P_value", "Combined_Score"], ascending=[True, False])
        .head(max(1, int(top_n)))
        .reset_index(drop=True)
    )
    return df


def _fetch_enrichr_impl(
    genes_key: Tuple[str, ...],
    libraries: Tuple[str, ...],
    top_n: int = 15,
    timeout: int = 15,
    max_retries: int = 2,
    retry_delay: float = 0.75,
) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    """POST gene list to Enrichr addList and GET requested libraries with retry logic."""
    results: Dict[str, pd.DataFrame] = {lib: _empty_enrichment_df() for lib in libraries}
    warnings: List[str] = []

    if not genes_key:
        warnings.append("No valid HGNC gene symbols available to submit to Enrichr.")
        return results, warnings

    payload = {
        "list": (None, "\n".join(genes_key)),
        "description": (None, "AXIS Universal RUO"),
    }

    user_list_id: Optional[str] = None
    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(ENRICHR_ADD_URL, files=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            if "userListId" not in data:
                raise ValueError(f"Enrichr addList response missing 'userListId': {data}")
            user_list_id = str(data["userListId"])
            break
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(retry_delay * (attempt + 1))

    if user_list_id is None:
        warnings.append(
            f"Could not reach Enrichr addList API ({type(last_err).__name__}: {last_err}). "
            "Please check network connectivity and retry."
        )
        return results, warnings

    for lib in libraries:
        lib_err: Optional[Exception] = None
        rows: list = []
        for attempt in range(max_retries + 1):
            try:
                r = requests.get(
                    ENRICHR_ENRICH_URL,
                    params={"userListId": user_list_id, "backgroundType": lib},
                    timeout=timeout,
                )
                r.raise_for_status()
                body = r.json()
                rows = body.get(lib, []) if isinstance(body, dict) else []
                lib_err = None
                break
            except Exception as exc:
                lib_err = exc
                if attempt < max_retries:
                    time.sleep(retry_delay * (attempt + 1))

        if lib_err is not None:
            warnings.append(
                f"Enrichr query failed for {LIBRARY_LABELS.get(lib, lib)} "
                f"({type(lib_err).__name__}: {lib_err})."
            )
            results[lib] = _empty_enrichment_df()
        else:
            results[lib] = _parse_enrichr_rows(rows, top_n=top_n)

    return results, warnings


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_enrichr_query(
    genes_key: Tuple[str, ...],
    libraries: Tuple[str, ...],
    top_n: int = 15,
) -> Tuple[Dict[str, pd.DataFrame], List[str]]:
    """Cache Enrichr responses for 1 hour keyed on sorted unique gene tuple & libraries."""
    return _fetch_enrichr_impl(genes_key=genes_key, libraries=libraries, top_n=top_n)


def query_enrichr_pathways(
    gene_list: Sequence[str],
    libraries: Sequence[str] = DEFAULT_LIBRARIES,
    top_n: int = 15,
    use_cache: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Query Enrichr REST API for pathway enrichment across selected libraries.

    Returns dict mapping library name -> DataFrame with columns:
      Term, Overlap, P_value, Adj_P_value, Odds_Ratio, Combined_Score,
      Genes, NegLog10_AdjP, FDR_Significant.

    Gracefully returns empty DataFrames on network errors/timeouts instead of crashing.
    """
    genes_key = tuple(clean_gene_symbols(gene_list))
    libs_key = tuple(str(lib).strip() for lib in libraries if str(lib).strip())
    if not libs_key:
        return {}
    if use_cache:
        results, _ = _cached_enrichr_query(genes_key, libs_key, int(top_n))
    else:
        results, _ = _fetch_enrichr_impl(genes_key, libs_key, int(top_n))
    return results


def _shorten_term(term: str, max_len: int = 58) -> str:
    t = str(term).strip()
    return t if len(t) <= max_len else t[: max_len - 1].rstrip() + "…"


def _build_pathway_bar_fig(
    df: pd.DataFrame,
    library_name: str,
    metric: str = "Combined Score",
    max_bars: int = 12,
) -> go.Figure:
    """Build interactive dark-theme horizontal bar chart of top enriched pathways."""
    plot_df = df.head(max_bars).copy()
    plot_df = plot_df.iloc[::-1].reset_index(drop=True)  # highest at top

    val_col = "Combined_Score" if metric == "Combined Score" else "NegLog10_AdjP"
    x_title = "Enrichr Combined Score" if metric == "Combined Score" else "-log10 (Adj. P-value)"
    colors = [CYAN if sig else SLATE_NS for sig in plot_df["FDR_Significant"]]
    labels = [_shorten_term(t) for t in plot_df["Term"]]

    hover_text = [
        (
            f"<b>{row['Term']}</b><br>"
            f"Overlap: {row['Overlap']} genes<br>"
            f"P-value: {row['P_value']:.3e}<br>"
            f"Adj. P-value: {row['Adj_P_value']:.3e}<br>"
            f"Combined Score: {row['Combined_Score']:.2f}<br>"
            f"Genes: {row['Genes'][:140]}{'…' if len(row['Genes']) > 140 else ''}"
        )
        for _, row in plot_df.iterrows()
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=plot_df[val_col],
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255,255,255,0.18)", width=0.6)),
            text=[f"{v:.1f}" for v in plot_df[val_col]],
            textposition="outside",
            textfont=dict(size=10, color="#CBD5E1"),
            customdata=hover_text,
            hovertemplate="%{customdata}<extra></extra>",
            showlegend=False,
        )
    )

    # Legend proxy traces for significance colors
    fig.add_trace(
        go.Bar(
            x=[None],
            y=[None],
            orientation="h",
            marker=dict(color=CYAN),
            name="FDR < 0.05",
            showlegend=True,
        )
    )
    fig.add_trace(
        go.Bar(
            x=[None],
            y=[None],
            orientation="h",
            marker=dict(color=SLATE_NS),
            name="Exploratory (FDR ≥ 0.05)",
            showlegend=True,
        )
    )

    pretty_lib = LIBRARY_LABELS.get(library_name, library_name)
    x_max = float(plot_df[val_col].max()) if not plot_df.empty else 1.0
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"Top {len(plot_df)} Enriched Pathways — {pretty_lib}",
            font=dict(size=14, color="#F8FAFC"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=max(360, 34 * len(plot_df) + 115),
        margin=dict(l=22, r=54, t=58, b=48),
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
        title_text=x_title,
        range=[0, max(x_max * 1.18, 1.0)],
        gridcolor=GRID_COLOR,
        zerolinecolor="rgba(148,163,184,0.28)",
    )
    fig.update_yaxes(automargin=True, gridcolor="rgba(0,0,0,0)")
    return fig


def render_universal_pathway_section(universal_results: Optional[dict] = None) -> None:
    """Render live Enrichr pathway enrichment UI inside AXIS Universal."""
    results = universal_results if universal_results is not None else st.session_state.get("universal_results")
    if not results or "markers_by_cluster" not in results:
        st.info("Run AXIS Universal subtyping above to unlock live Enrichr pathway enrichment for discovered clusters.")
        return

    markers_by_cluster = results.get("markers_by_cluster", {})
    cluster_names = list(markers_by_cluster.keys())
    if not cluster_names:
        st.info("No clusters with differential marker genes are available for enrichment.")
        return

    st.caption(
        "Queries Ma'ayan Lab **Enrichr REST API** (`GO_Biological_Process_2023`, `KEGG_2021_Human`, "
        "`Reactome_2022`) on demand using the selected cluster's top HGNC marker genes. "
        "Responses are cached for 1 hour. Strictly Research Use Only (RUO)."
    )

    c1, c2, c3, c4 = st.columns([1.0, 1.05, 1.15, 1.25])
    with c1:
        selected_cluster = st.selectbox(
            "Target Cluster",
            options=cluster_names,
            key="universal_pw_cluster",
        )
    with c2:
        direction = st.radio(
            "Gene Direction",
            ["Upregulated", "Downregulated"],
            horizontal=True,
            key="universal_pw_direction",
        )
    with c3:
        top_k_genes = st.slider(
            "Top-N Marker Genes",
            min_value=30,
            max_value=250,
            value=100,
            step=10,
            key="universal_pw_topn_genes",
        )
    with c4:
        lib_options = {
            "All 3 Libraries": DEFAULT_LIBRARIES,
            "GO Biological Process 2023": ("GO_Biological_Process_2023",),
            "KEGG 2021 Human": ("KEGG_2021_Human",),
            "Reactome 2022": ("Reactome_2022",),
        }
        selected_lib_label = st.selectbox(
            "Pathway Library",
            options=list(lib_options.keys()),
            index=0,
            key="universal_pw_library",
        )

    cdf = markers_by_cluster.get(selected_cluster, pd.DataFrame())
    if cdf.empty:
        st.warning(f"No marker genes available for {selected_cluster}.")
        return

    if direction == "Upregulated":
        dir_df = cdf[cdf["Log2FC"] > 0]
    else:
        dir_df = cdf[cdf["Log2FC"] < 0]

    # Prefer FDR-sorted markers, excluding purely numeric Entrez IDs
    raw_candidates = dir_df["Gene"].tolist()
    valid_hgnc = []
    seen = set()
    for g in raw_candidates:
        s = str(g).strip().upper()
        if not s or s.isdigit() or s in {"NAN", "NONE"} or s in seen:
            continue
        seen.add(s)
        valid_hgnc.append(s)
        if len(valid_hgnc) >= top_k_genes:
            break

    btn_col, info_col = st.columns([1.3, 2.2])
    with btn_col:
        run_btn = st.button(
            "🔬 Run Live Enrichr Pathway Analysis",
            type="primary",
            width="stretch",
            key="universal_pw_run_btn",
            disabled=(len(valid_hgnc) < 5),
        )
    with info_col:
        st.caption(
            f"Prepared **{len(valid_hgnc)}** unique HGNC symbols from `{selected_cluster}` "
            f"({direction.lower()}, sorted by BH Adj. P-value)."
        )

    if run_btn:
        target_libs = lib_options[selected_lib_label]
        genes_key = tuple(sorted(set(valid_hgnc)))
        with st.spinner(f"Querying Enrichr ({selected_lib_label}) for {selected_cluster} ({len(genes_key)} genes)..."):
            pw_results, pw_warnings = _cached_enrichr_query(genes_key, target_libs, 15)

        st.session_state["universal_pathways"] = {
            "cluster": selected_cluster,
            "direction": direction,
            "n_genes_submitted": len(genes_key),
            "libraries": list(target_libs),
            "results": pw_results,
            "warnings": pw_warnings,
            "cohort_label": results.get("cohort_label", "AXIS Universal Cohort"),
        }

    saved = st.session_state.get("universal_pathways")
    if not saved:
        st.info(
            "Click **🔬 Run Live Enrichr Pathway Analysis** to fetch live biological pathway annotations "
            "(never auto-fired on page load to keep startup fast)."
        )
        return

    for warn_msg in saved.get("warnings", []):
        st.warning(warn_msg)

    pw_dict: Dict[str, pd.DataFrame] = saved.get("results", {})
    avail_libs = [lib for lib in saved.get("libraries", []) if lib in pw_dict]
    if not avail_libs:
        return

    # Library selector when multiple libraries were fetched + chart metric toggle
    view_c1, view_c2 = st.columns([1.4, 1.0])
    with view_c1:
        active_lib = st.selectbox(
            "Display Library",
            options=avail_libs,
            format_func=lambda x: LIBRARY_LABELS.get(x, x),
            key="universal_pw_display_lib",
        )
    with view_c2:
        metric_choice = st.radio(
            "Chart Ranking Metric",
            ["Combined Score", "-log10(Adj. P-value)"],
            horizontal=True,
            key="universal_pw_metric_radio",
        )

    active_df = pw_dict.get(active_lib, _empty_enrichment_df())
    if active_df.empty:
        st.warning(f"No enriched terms returned for **{LIBRARY_LABELS.get(active_lib, active_lib)}**.")
        return

    # 3-card KPI strip for the active library
    n_sig = int(active_df["FDR_Significant"].sum())
    top_row = active_df.iloc[0]
    top_term_short = _shorten_term(str(top_row["Term"]), max_len=40)

    k1, k2, k3 = st.columns(3)
    k1.metric("FDR-Significant Pathways (<0.05)", f"{n_sig} / {len(active_df)}")
    k2.metric("Top Pathway", top_term_short)
    k3.metric("Best Adj. P-value", f"{float(top_row['Adj_P_value']):.2e}")

    st.caption(
        f"Showing results for **{saved['cluster']}** ({saved['direction']}, "
        f"{saved['n_genes_submitted']} HGNC genes submitted) • Cohort: `{saved['cohort_label']}`"
    )

    st.plotly_chart(
        _build_pathway_bar_fig(active_df, active_lib, metric=metric_choice, max_bars=12),
        use_container_width=True,
    )

    st.dataframe(
        active_df[
            ["Term", "Overlap", "P_value", "Adj_P_value", "Odds_Ratio", "Combined_Score", "FDR_Significant", "Genes"]
        ].style.format(
            {
                "P_value": "{:.3e}",
                "Adj_P_value": "{:.3e}",
                "Odds_Ratio": "{:.2f}",
                "Combined_Score": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    # Combine all fetched libraries into one tidy CSV for 1-click export
    export_frames = []
    for lib in avail_libs:
        ldf = pw_dict.get(lib, _empty_enrichment_df())
        if not ldf.empty:
            tmp = ldf.copy()
            tmp.insert(0, "Library", lib)
            tmp.insert(0, "Direction", saved["direction"])
            tmp.insert(0, "Cluster", saved["cluster"])
            export_frames.append(tmp)
    export_df = pd.concat(export_frames, ignore_index=True) if export_frames else _empty_enrichment_df()

    st.download_button(
        "📥 Export Pathway Enrichment (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"axis_universal_enrichr_{saved['cluster']}_{saved['direction'].lower()}.csv",
        mime="text/csv",
        width="stretch",
        key="universal_pw_export_csv",
    )
