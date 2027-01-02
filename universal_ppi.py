"""
Team AXIS — Interactive STRING-db Protein-Protein Interaction (PPI) Network Explorer
Queries STRING-db REST API, builds weighted NetworkX graphs with hub/centrality analysis,
renders native dark-theme Plotly interactive networks (zero PyVis iframe issues on
Streamlit Community Cloud), and exports 300-DPI publication-ready PNGs via matplotlib.

Styled to match AXIS's dark navy (#060B16) and electric cyan (#00D4FF) Biotech SaaS theme.
Strictly Research Use Only (RUO) — Clinical-Trial Stratification & Drug Discovery.
"""

import io
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

STRING_API_URL = "https://string-db.org/api/json/network"

EDGE_COLUMNS: List[str] = [
    "Protein_A",
    "Protein_B",
    "Combined_Score",
    "Experimental_Score",
    "Database_Score",
    "Textmining_Score",
]

HUB_COLUMNS: List[str] = [
    "Protein",
    "Role",
    "Is_Anchor",
    "Degree",
    "Weighted_Strength",
    "Betweenness_Centrality",
    "Connected_Partners",
]

CYAN = "#00D4FF"
AMBER = "#F59E0B"
SOFT_BLUE = "#60A5FA"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
FONT_COLOR = "#E2E8F0"


def _empty_edges_df() -> pd.DataFrame:
    return pd.DataFrame(columns=EDGE_COLUMNS)


def _clean_proteins(genes: Sequence[str], max_count: int = 40) -> List[str]:
    seen = set()
    cleaned: List[str] = []
    for raw in genes:
        sym = str(raw).strip().upper()
        if not sym or sym.isdigit() or sym in {"NAN", "NONE", "NA", "NULL"}:
            continue
        if sym not in seen:
            seen.add(sym)
            cleaned.append(sym)
            if len(cleaned) >= max_count:
                break
    return cleaned


def _parse_stringdb_edges(raw_edges: list) -> pd.DataFrame:
    """Parse STRING-db JSON records and deduplicate undirected edges (A, B)."""
    if not raw_edges or not isinstance(raw_edges, list):
        return _empty_edges_df()

    best_by_pair: Dict[Tuple[str, str], dict] = {}
    for e in raw_edges:
        if not isinstance(e, dict):
            continue
        a = str(e.get("preferredName_A") or e.get("stringId_A") or "").strip().upper()
        b = str(e.get("preferredName_B") or e.get("stringId_B") or "").strip().upper()
        if not a or not b or a == b:
            continue

        pair = (a, b) if a < b else (b, a)
        comb = float(np.nan_to_num(float(e.get("score", 0.0) or 0.0), nan=0.0))
        escore = float(np.nan_to_num(float(e.get("escore", 0.0) or 0.0), nan=0.0))
        dscore = float(np.nan_to_num(float(e.get("dscore", 0.0) or 0.0), nan=0.0))
        tscore = float(np.nan_to_num(float(e.get("tscore", 0.0) or 0.0), nan=0.0))

        prev = best_by_pair.get(pair)
        if prev is None or comb > prev["Combined_Score"]:
            best_by_pair[pair] = {
                "Protein_A": pair[0],
                "Protein_B": pair[1],
                "Combined_Score": round(comb, 4),
                "Experimental_Score": round(escore, 4),
                "Database_Score": round(dscore, 4),
                "Textmining_Score": round(tscore, 4),
            }

    if not best_by_pair:
        return _empty_edges_df()

    df = pd.DataFrame(list(best_by_pair.values()), columns=EDGE_COLUMNS)
    return df.sort_values(
        by=["Combined_Score", "Protein_A", "Protein_B"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def _fetch_stringdb_impl(
    genes_key: Tuple[str, ...],
    species: int = 9606,
    min_score: int = 400,
    timeout: int = 15,
    max_retries: int = 2,
    retry_delay: float = 0.75,
) -> Tuple[pd.DataFrame, List[str]]:
    """POST identifiers to STRING-db JSON network endpoint with retry & error handling."""
    warnings: List[str] = []
    if len(genes_key) < 2:
        warnings.append("Please provide at least 2 valid HGNC protein symbols to query STRING-db.")
        return _empty_edges_df(), warnings

    # Accept either 0..1 float confidence or 0..1000 STRING integer score
    score_int = int(round(min_score * 1000)) if float(min_score) <= 1.0 else int(min_score)
    score_int = int(np.clip(score_int, 150, 999))

    payload = {
        "identifiers": "\r".join(list(genes_key)[:40]),
        "species": int(species),
        "required_score": score_int,
        "caller_identity": "AXIS_Precision_RUO",
    }

    last_err: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(STRING_API_URL, data=payload, timeout=timeout)
            resp.raise_for_status()
            raw_edges = resp.json()
            return _parse_stringdb_edges(raw_edges), warnings
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(retry_delay * (attempt + 1))

    warnings.append(
        f"Could not reach STRING-db API ({type(last_err).__name__}: {last_err}). "
        "Please check network connectivity or lower the confidence threshold and retry."
    )
    return _empty_edges_df(), warnings


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_stringdb_query(
    genes_key: Tuple[str, ...],
    species: int = 9606,
    min_score: int = 400,
    timeout: int = 15,
) -> Tuple[pd.DataFrame, List[str]]:
    return _fetch_stringdb_impl(genes_key=genes_key, species=species, min_score=min_score, timeout=timeout)


def query_stringdb_network(
    genes: Sequence[str],
    species: int = 9606,
    min_score: int = 400,
    timeout: int = 15,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Query STRING-db for undirected protein-protein interactions (up to 40 genes).

    Returns DataFrame with columns:
      Protein_A, Protein_B, Combined_Score, Experimental_Score, Database_Score, Textmining_Score.
    Returns empty DataFrame gracefully on timeout/offline errors.
    """
    cleaned = _clean_proteins(genes, max_count=40)
    genes_key = tuple(sorted(cleaned))
    if use_cache:
        df, _ = _cached_stringdb_query(genes_key, int(species), min_score, int(timeout))
    else:
        df, _ = _fetch_stringdb_impl(genes_key, int(species), min_score, int(timeout))
    return df


def build_ppi_graph_and_hubs(
    edges_df: pd.DataFrame,
    anchor_genes: Optional[Sequence[str]] = None,
) -> Tuple[nx.Graph, pd.DataFrame]:
    """
    Build an undirected NetworkX graph with deterministic spring layout and compute
    Degree, Weighted_Strength, and Betweenness_Centrality for every connected protein.
    """
    G = nx.Graph()
    anchor_set = {str(g).strip().upper() for g in (anchor_genes or []) if str(g).strip()}

    if edges_df is None or edges_df.empty:
        return G, pd.DataFrame(columns=HUB_COLUMNS)

    for _, row in edges_df.iterrows():
        a = str(row["Protein_A"]).strip().upper()
        b = str(row["Protein_B"]).strip().upper()
        if not a or not b or a == b:
            continue
        w = float(row.get("Combined_Score", 0.0))
        if G.has_edge(a, b):
            if w > G[a][b]["weight"]:
                G[a][b]["weight"] = w
        else:
            G.add_edge(
                a,
                b,
                weight=w,
                escore=float(row.get("Experimental_Score", 0.0)),
                dscore=float(row.get("Database_Score", 0.0)),
                tscore=float(row.get("Textmining_Score", 0.0)),
            )

    if G.number_of_nodes() == 0:
        return G, pd.DataFrame(columns=HUB_COLUMNS)

    n_nodes = G.number_of_nodes()
    k_spacing = 1.6 / math.sqrt(max(n_nodes, 2))
    pos = nx.spring_layout(G, seed=42, weight="weight", k=k_spacing, iterations=80)
    for node, coords in pos.items():
        G.nodes[node]["pos"] = (float(coords[0]), float(coords[1]))

    deg_dict = dict(G.degree())
    strength_dict = dict(G.degree(weight="weight"))
    # Unweighted betweenness preserves strong-link connectivity (avoiding treating high score as long distance)
    betw_dict = nx.betweenness_centrality(G, normalized=True)

    rows = []
    for node in G.nodes():
        partners = sorted(G.neighbors(node))
        rows.append(
            {
                "Protein": node,
                "Is_Anchor": node in anchor_set,
                "Degree": int(deg_dict.get(node, 0)),
                "Weighted_Strength": round(float(strength_dict.get(node, 0.0)), 4),
                "Betweenness_Centrality": round(float(betw_dict.get(node, 0.0)), 4),
                "Connected_Partners": ", ".join(partners),
            }
        )

    hubs_df = pd.DataFrame(rows).sort_values(
        by=["Degree", "Weighted_Strength", "Betweenness_Centrality", "Protein"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)

    # Identify top hub marker proteins (non-anchor)
    non_anchor_indices = hubs_df.index[~hubs_df["Is_Anchor"]].tolist()
    top_hub_count = min(5, max(1, int(math.ceil(len(non_anchor_indices) * 0.25)))) if non_anchor_indices else 0
    hub_proteins = set(hubs_df.loc[non_anchor_indices[:top_hub_count], "Protein"].tolist())

    def _assign_role(r):
        if r["Is_Anchor"]:
            return "Anchor / Target Protein"
        if r["Protein"] in hub_proteins:
            return "Top Hub Marker"
        return "Cluster Marker"

    hubs_df.insert(1, "Role", hubs_df.apply(_assign_role, axis=1))
    return G, hubs_df[HUB_COLUMNS]


def render_ppi_plotly_figure(
    G: nx.Graph,
    hubs_df: pd.DataFrame,
    anchor_genes: Optional[Sequence[str]] = None,
) -> go.Figure:
    """Render an interactive dark-theme native Plotly PPI network figure."""
    fig = go.Figure()
    if G is None or G.number_of_nodes() == 0 or hubs_df is None or hubs_df.empty:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor=TRANSPARENT,
            plot_bgcolor=NAVY_BG,
            annotations=[
                dict(
                    text="No PPI interactions to display at the selected confidence threshold.",
                    showarrow=False,
                    font=dict(color=FONT_COLOR, size=13),
                )
            ],
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            height=460,
        )
        return fig

    pos = {n: G.nodes[n]["pos"] for n in G.nodes() if "pos" in G.nodes[n]}
    if len(pos) < G.number_of_nodes():
        pos = nx.spring_layout(G, seed=42, weight="weight")

    # Draw edges in 3 confidence tiers so line width & opacity reflect Combined_Score
    edge_tiers = [
        ("Medium (0.40–0.55)", 0.0, 0.55, "rgba(148,163,184,0.28)", 1.1),
        ("High (0.55–0.75)", 0.55, 0.75, "rgba(56,189,248,0.48)", 2.0),
        ("Very High (≥ 0.75)", 0.75, 1.01, "rgba(0,212,255,0.78)", 3.1),
    ]
    for tier_name, lo, hi, color, width in edge_tiers:
        ex: List[Optional[float]] = []
        ey: List[Optional[float]] = []
        for u, v, data in G.edges(data=True):
            w = float(data.get("weight", 0.0))
            if lo <= w < hi:
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                ex.extend([x0, x1, None])
                ey.extend([y0, y1, None])
        if ex:
            fig.add_trace(
                go.Scatter(
                    x=ex,
                    y=ey,
                    mode="lines",
                    line=dict(color=color, width=width),
                    hoverinfo="skip",
                    name=f"Edge: {tier_name}",
                    showlegend=True,
                )
            )

    role_styles = [
        ("Top Hub Marker", CYAN, "rgba(255,255,255,0.85)"),
        ("Anchor / Target Protein", AMBER, "rgba(255,255,255,0.92)"),
        ("Cluster Marker", SOFT_BLUE, "rgba(15,23,42,0.85)"),
    ]
    max_deg = max(int(hubs_df["Degree"].max()), 1)

    for role_name, color, line_col in role_styles:
        sub = hubs_df[hubs_df["Role"] == role_name]
        if sub.empty:
            continue
        nx_vals = [pos[p][0] for p in sub["Protein"]]
        ny_vals = [pos[p][1] for p in sub["Protein"]]
        sizes = [15.0 + 23.0 * (float(d) / max_deg) for d in sub["Degree"]]
        hover = [
            (
                f"<b>{row['Protein']}</b> ({row['Role']})<br>"
                f"Degree: {row['Degree']}<br>"
                f"Weighted Strength: {row['Weighted_Strength']:.3f}<br>"
                f"Betweenness: {row['Betweenness_Centrality']:.3f}<br>"
                f"Connected Partners: {row['Connected_Partners'][:140]}"
                f"{'…' if len(row['Connected_Partners']) > 140 else ''}"
            )
            for _, row in sub.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=nx_vals,
                y=ny_vals,
                mode="markers+text",
                name=f"{role_name} ({len(sub)})",
                text=sub["Protein"].tolist(),
                textposition="top center",
                textfont=dict(
                    size=10.5 if role_name != "Cluster Marker" else 9.5,
                    color="#F8FAFC" if role_name != "Cluster Marker" else "#CBD5E1",
                ),
                marker=dict(
                    color=color,
                    size=sizes,
                    opacity=0.94,
                    line=dict(color=line_col, width=1.6 if role_name != "Cluster Marker" else 1.0),
                ),
                customdata=hover,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"Interactive STRING-db PPI Network ({G.number_of_nodes()} Proteins, {G.number_of_edges()} Edges)",
            font=dict(size=14, color="#F8FAFC"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=540,
        margin=dict(l=16, r=16, t=58, b=16),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        legend=dict(
            bgcolor="rgba(6,11,22,0.72)",
            bordercolor="rgba(56,189,248,0.25)",
            borderwidth=1,
            font=dict(size=10),
        ),
        hovermode="closest",
    )
    return fig


def export_ppi_png_300dpi(
    G: nx.Graph,
    hubs_df: pd.DataFrame,
    title: str = "AXIS Universal — STRING-db PPI Network",
    anchor_genes: Optional[Sequence[str]] = None,
) -> bytes:
    """Render a white-background 300-DPI journal-ready PPI PNG via matplotlib in memory."""
    fig, ax = plt.subplots(figsize=(9.5, 6.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    if G is None or G.number_of_nodes() == 0 or hubs_df is None or hubs_df.empty:
        ax.text(0.5, 0.5, "No STRING-db PPI interactions to display.", ha="center", va="center", fontsize=12, color="#1B365D")
        ax.axis("off")
    else:
        pos = {n: G.nodes[n]["pos"] for n in G.nodes() if "pos" in G.nodes[n]}
        if len(pos) < G.number_of_nodes():
            pos = nx.spring_layout(G, seed=42, weight="weight")

        role_map = dict(zip(hubs_df["Protein"], hubs_df["Role"]))
        deg_map = dict(zip(hubs_df["Protein"], hubs_df["Degree"]))
        max_deg = max(int(hubs_df["Degree"].max()), 1)

        # Draw edges scaled by STRING-db combined score
        for u, v, data in G.edges(data=True):
            w = float(data.get("weight", 0.4))
            lw = 0.6 + 3.0 * max(0.0, (w - 0.35) / 0.65)
            alpha = 0.28 + 0.55 * max(0.0, (w - 0.35) / 0.65)
            edge_col = "#0077B6" if w >= 0.70 else "#94A3B8"
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            ax.plot([x0, x1], [y0, y1], color=edge_col, linewidth=lw, alpha=alpha, zorder=1)

        node_colors = []
        node_sizes = []
        edge_borders = []
        for n in G.nodes():
            role = role_map.get(n, "Cluster Marker")
            if role == "Anchor / Target Protein":
                node_colors.append("#D97706")
                edge_borders.append("#78350F")
            elif role == "Top Hub Marker":
                node_colors.append("#0077B6")
                edge_borders.append("#1B365D")
            else:
                node_colors.append("#60A5FA")
                edge_borders.append("#1E3A8A")
            node_sizes.append(240 + 680 * (float(deg_map.get(n, 1)) / max_deg))

        nx.draw_networkx_nodes(
            G,
            pos,
            ax=ax,
            node_color=node_colors,
            node_size=node_sizes,
            edgecolors=edge_borders,
            linewidths=1.2,
            alpha=0.95,
        )
        # Labels slightly offset above node center
        label_pos = {n: (xy[0], xy[1] + 0.045) for n, xy in pos.items()}
        nx.draw_networkx_labels(
            G,
            label_pos,
            ax=ax,
            font_size=7.6,
            font_weight="bold",
            font_color="#0F172A",
            font_family="DejaVu Sans",
        )

        legend_handles = [
            Line2D([0], [0], marker="o", color="w", label="Top Hub Marker", markerfacecolor="#0077B6", markeredgecolor="#1B365D", markersize=9.5),
            Line2D([0], [0], marker="o", color="w", label="Anchor / Target Protein", markerfacecolor="#D97706", markeredgecolor="#78350F", markersize=9.5),
            Line2D([0], [0], marker="o", color="w", label="Cluster Marker", markerfacecolor="#60A5FA", markeredgecolor="#1E3A8A", markersize=8.5),
            Line2D([0], [0], color="#0077B6", lw=2.2, label="High Confidence (≥0.70)"),
            Line2D([0], [0], color="#94A3B8", lw=1.2, alpha=0.6, label="Medium Confidence (0.40–0.69)"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower left",
            frameon=True,
            facecolor="#F8FAFC",
            edgecolor="#CBD5E1",
            fontsize=7.5,
        )
        ax.set_title(
            f"{title}\n{G.number_of_nodes()} Connected Proteins • {G.number_of_edges()} Verified Edges • STRING-db (RUO)",
            fontsize=11.5,
            fontweight="bold",
            color="#1B365D",
            pad=12,
        )
        ax.axis("off")

    fig.text(
        0.99,
        0.01,
        "Team AXIS • Research Use Only (RUO) • DOI: 10.5281/zenodo.25750263",
        ha="right",
        va="bottom",
        fontsize=6.8,
        color="#64748B",
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def render_universal_ppi_section(universal_results: Optional[dict] = None) -> None:
    """Render live STRING-db PPI Network Explorer inside AXIS Universal."""
    results = universal_results if universal_results is not None else st.session_state.get("universal_results")
    if not results or "markers_by_cluster" not in results:
        st.info("Run AXIS Universal subtyping above to unlock live STRING-db PPI network exploration.")
        return

    markers_by_cluster = results.get("markers_by_cluster", {})
    cluster_names = list(markers_by_cluster.keys())
    if not cluster_names:
        st.info("No clusters with marker genes are available for PPI network analysis.")
        return

    st.caption(
        "Queries **STRING-db REST API** (*Homo sapiens*, taxon `9606`) to uncover physical and functional "
        "hub proteins connecting discovered cluster markers to optional disease or drug-target anchors. "
        "Rendered natively via **Plotly + NetworkX** with 300-DPI journal PNG export. Strictly RUO."
    )

    c1, c2, c3, c4 = st.columns([0.95, 1.05, 1.45, 1.05])
    with c1:
        selected_cluster = st.selectbox(
            "Target Cluster",
            options=cluster_names,
            key="universal_ppi_cluster",
        )
    with c2:
        top_n_markers = st.slider(
            "Top-N Marker Genes",
            min_value=10,
            max_value=35,
            value=20,
            step=1,
            key="universal_ppi_topn",
        )
    with c3:
        rec_anchors = str(results.get("recommended_ppi_anchors", ""))
        anchor_text = st.text_input(
            "Optional Anchor / Target Proteins (comma-separated)",
            value=rec_anchors,
            placeholder="e.g., TP53, EGFR, TARDBP, RELA",
            key="universal_ppi_anchors",
        )
    with c4:
        conf_float = st.slider(
            "Confidence Score",
            min_value=0.400,
            max_value=0.900,
            value=0.400,
            step=0.050,
            format="%.3f",
            key="universal_ppi_conf",
        )

    cdf = markers_by_cluster.get(selected_cluster, pd.DataFrame())
    marker_genes = _clean_proteins(cdf["Gene"].tolist() if not cdf.empty else [], max_count=top_n_markers)
    anchor_genes = _clean_proteins([g for g in anchor_text.split(",") if g.strip()], max_count=15)
    combined_genes = _clean_proteins(list(marker_genes) + list(anchor_genes), max_count=40)
    min_score_int = int(round(conf_float * 1000))

    btn_col, info_col = st.columns([1.35, 2.15])
    with btn_col:
        run_btn = st.button(
            "🕸️ Build Live STRING-db PPI Network",
            type="primary",
            width="stretch",
            key="universal_ppi_run_btn",
            disabled=(len(combined_genes) < 2),
        )
    with info_col:
        anchor_note = f" + **{len(anchor_genes)}** anchor targets" if anchor_genes else ""
        st.caption(
            f"Prepared **{len(marker_genes)}** top markers from `{selected_cluster}`{anchor_note} "
            f"(**{len(combined_genes)}** unique symbols, max 40; min score `{conf_float:.3f}`)."
        )

    if run_btn:
        genes_key = tuple(sorted(combined_genes))
        with st.spinner(f"Querying STRING-db for {len(genes_key)} proteins (score ≥ {conf_float:.3f})..."):
            edges_df, ppi_warnings = _cached_stringdb_query(genes_key, 9606, min_score_int, 15)
            G, hubs_df = build_ppi_graph_and_hubs(edges_df, anchor_genes=anchor_genes)
            png_bytes = (
                export_ppi_png_300dpi(
                    G,
                    hubs_df,
                    title=f"AXIS Universal — {selected_cluster} PPI Network (Score ≥ {conf_float:.3f})",
                    anchor_genes=anchor_genes,
                )
                if not edges_df.empty
                else b""
            )

        st.session_state["universal_ppi"] = {
            "cluster": selected_cluster,
            "confidence": conf_float,
            "min_score": min_score_int,
            "anchor_genes": anchor_genes,
            "query_genes": combined_genes,
            "edges_df": edges_df,
            "hubs_df": hubs_df,
            "graph": G,
            "png_bytes": png_bytes,
            "warnings": ppi_warnings,
            "cohort_label": results.get("cohort_label", "AXIS Universal Cohort"),
        }

    saved = st.session_state.get("universal_ppi")
    if not saved:
        st.info(
            "Click **🕸️ Build Live STRING-db PPI Network** to fetch verified protein-protein interactions "
            "(never auto-fired on page load to keep startup fast)."
        )
        return

    for warn_msg in saved.get("warnings", []):
        st.warning(warn_msg)

    edges_df: pd.DataFrame = saved.get("edges_df", _empty_edges_df())
    hubs_df: pd.DataFrame = saved.get("hubs_df", pd.DataFrame(columns=HUB_COLUMNS))
    G: nx.Graph = saved.get("graph", nx.Graph())

    if edges_df.empty or hubs_df.empty:
        st.warning(
            f"No STRING-db interactions found at confidence ≥ `{saved['confidence']:.3f}`. "
            "Try lowering the Confidence Score slider or increasing Top-N Marker Genes."
        )
        return

    top_hub = hubs_df.iloc[0]
    k1, k2, k3 = st.columns(3)
    k1.metric("Connected Proteins", f"{G.number_of_nodes()}")
    k2.metric("Verified PPI Edges", f"{G.number_of_edges()}")
    k3.metric(
        "Top Hub Protein (Degree)",
        f"{top_hub['Protein']} ({int(top_hub['Degree'])})",
        f"Strength {float(top_hub['Weighted_Strength']):.2f}",
    )

    st.plotly_chart(
        render_ppi_plotly_figure(G, hubs_df, anchor_genes=saved.get("anchor_genes")),
        use_container_width=True,
    )

    t_hubs, t_edges = st.columns([1.05, 1.0])
    with t_hubs:
        st.markdown("##### Top Hub Proteins")
        st.dataframe(
            hubs_df[["Protein", "Role", "Degree", "Weighted_Strength", "Betweenness_Centrality"]].style.format(
                {
                    "Weighted_Strength": "{:.3f}",
                    "Betweenness_Centrality": "{:.3f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    with t_edges:
        st.markdown("##### Verified STRING-db Edge List")
        st.dataframe(
            edges_df.style.format(
                {
                    "Combined_Score": "{:.3f}",
                    "Experimental_Score": "{:.3f}",
                    "Database_Score": "{:.3f}",
                    "Textmining_Score": "{:.3f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    dl1, dl2 = st.columns(2)
    with dl1:
        png_bytes = saved.get("png_bytes") or b""
        if not png_bytes:
            png_bytes = export_ppi_png_300dpi(
                G,
                hubs_df,
                title=f"AXIS Universal — {saved['cluster']} PPI Network",
                anchor_genes=saved.get("anchor_genes"),
            )
        st.download_button(
            "📥 Export 300-DPI Network (PNG)",
            data=png_bytes,
            file_name=f"axis_universal_ppi_{saved['cluster']}_300dpi.png",
            mime="image/png",
            width="stretch",
            key="universal_ppi_dl_png",
        )
    with dl2:
        st.download_button(
            "📥 Export PPI Edge Table (CSV)",
            data=edges_df.to_csv(index=False).encode("utf-8"),
            file_name=f"axis_universal_ppi_edges_{saved['cluster']}.csv",
            mime="text/csv",
            width="stretch",
            key="universal_ppi_dl_csv",
        )
