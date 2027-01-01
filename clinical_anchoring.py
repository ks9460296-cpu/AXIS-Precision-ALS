"""
Team AXIS — Interactive Clinical Anchoring & Kaplan-Meier Survival Explorer
Pure NumPy/SciPy statistical engines + dark navy (#060B16) / electric cyan (#00D4FF)
Plotly visualizations. Showcases the pooled N = 397 Dutch ALS cohort by default and
supports custom clinical_metadata.csv uploads merged on Sample_ID.

Strictly Research Use Only (RUO).
"""

import io
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POOLED_N397_CSV = os.path.join(BASE_DIR, "als_ideathon_outputs", "pooled_n397_als_clinical_validation.csv")

CYAN = "#00D4FF"
AMBER = "#F59E0B"
NAVY_ACCENT = "#1E40AF"
SLATE_LIGHT = "#94A3B8"
NAVY_BG = "rgba(10,18,34,0.6)"
TRANSPARENT = "rgba(0,0,0,0)"
GRID_COLOR = "rgba(148,163,184,0.16)"
FONT_COLOR = "#E2E8F0"

SUBTYPE_COLORS: Dict[str, str] = {
    "ALS-SG": CYAN,
    "ALS-Ox": AMBER,
}
CAT_PALETTE = [NAVY_ACCENT, "#38BDF8", "#0D9488", "#F59E0B", "#A78BFA", "#F472B6"]


def _std_subtype(val) -> str:
    s = str(val).strip()
    sl = s.lower()
    if "sg" in sl or "subtype-1" in sl or s == "1":
        return "ALS-SG"
    if "ox" in sl or "subtype-2" in sl or s == "0":
        return "ALS-Ox"
    return s


def _coerce_binary_event(series: pd.Series, invert: bool = False) -> pd.Series:
    """Coerce event/status column to numeric binary {0, 1}."""
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().mean() >= 0.8:
        ev = (num.round() > 0).astype(float)
        ev[num.isna()] = np.nan
    else:
        raw = series.astype(str).str.strip().str.lower()
        ev_map = raw.isin(["1", "dead", "deceased", "death", "event", "yes", "true"])
        valid_mask = raw.isin(
            ["1", "0", "dead", "deceased", "death", "event", "yes", "true", "alive", "censored", "no", "false"]
        )
        ev = pd.Series(np.where(valid_mask, ev_map.astype(float), np.nan), index=series.index)
    if invert:
        ev = np.where(np.isnan(ev), np.nan, 1.0 - ev)
        ev = pd.Series(ev, index=series.index)
    return ev


def run_categorical_anchoring(df: pd.DataFrame, group_col: str, cat_col: str) -> dict:
    """
    Test association between predicted subtype group and a categorical clinical variable.
    Uses Chi-Square, automatically switching to Fisher's Exact for 2x2 tables when any
    expected cell count < 5. Always computes Odds Ratio for 2x2 tables.
    """
    sub = df[[group_col, cat_col]].dropna().copy()
    sub[group_col] = sub[group_col].astype(str).str.strip()
    sub[cat_col] = sub[cat_col].astype(str).str.strip()
    if sub.empty:
        raise ValueError(f"No complete observations for categorical test ({cat_col}).")

    ct = pd.crosstab(sub[group_col], sub[cat_col])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise ValueError(f"Need at least 2 groups and 2 categories for '{cat_col}' (got shape {ct.shape}).")

    chi2, p_chi2, dof, expected = stats.chi2_contingency(ct.values)
    odds_ratio: Optional[float] = None
    fisher_p: Optional[float] = None
    test_name = "Chi-Square"
    stat_val = float(chi2)
    p_val = float(p_chi2)

    if ct.shape == (2, 2):
        or_raw, f_p = stats.fisher_exact(ct.values)
        odds_ratio = float(or_raw) if np.isfinite(or_raw) else None
        fisher_p = float(f_p)
        if np.any(expected < 5.0):
            test_name = "Fisher's Exact"
            stat_val = float(or_raw) if np.isfinite(or_raw) else float(chi2)
            p_val = float(f_p)

    pct_table = ct.div(ct.sum(axis=1), axis=0) * 100.0
    return {
        "test_name": test_name,
        "statistic": stat_val,
        "chi2": float(chi2),
        "dof": int(dof),
        "p_value": float(np.clip(p_val, 0.0, 1.0)),
        "odds_ratio": odds_ratio,
        "fisher_p": fisher_p,
        "contingency_table": ct,
        "pct_table": pct_table,
        "n_total": int(len(sub)),
    }


def run_continuous_anchoring(df: pd.DataFrame, group_col: str, num_col: str) -> dict:
    """
    Compare a continuous clinical endpoint across predicted subtypes.
    Uses Mann-Whitney U for 2 groups or Kruskal-Wallis for >2 groups.
    """
    sub = df[[group_col, num_col]].copy()
    sub[group_col] = sub[group_col].astype(str).str.strip()
    sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce")
    sub = sub.dropna()
    if sub.empty:
        raise ValueError(f"No valid numeric observations for '{num_col}'.")

    groups = sorted(sub[group_col].unique().tolist())
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 groups for '{num_col}' (found {groups}).")

    arrays = [sub.loc[sub[group_col] == g, num_col].values for g in groups]
    if any(len(a) < 1 for a in arrays):
        raise ValueError(f"Empty group detected for '{num_col}'.")

    if len(groups) == 2:
        stat_raw, p_raw = stats.mannwhitneyu(arrays[0], arrays[1], alternative="two-sided")
        test_name = "Mann-Whitney U"
    else:
        stat_raw, p_raw = stats.kruskal(*arrays)
        test_name = "Kruskal-Wallis"

    group_stats = {}
    for g, arr in zip(groups, arrays):
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        group_stats[g] = {
            "n": int(len(arr)),
            "median": float(med),
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(q3 - q1),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        }

    return {
        "test_name": test_name,
        "statistic": float(stat_raw),
        "p_value": float(np.clip(p_raw, 0.0, 1.0)),
        "groups": groups,
        "group_stats": group_stats,
        "n_total": int(len(sub)),
    }


def compute_km_and_logrank(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    event_col: str,
    invert_event: bool = False,
) -> dict:
    """
    Compute exact Kaplan-Meier step curves per group and Mantel-Haenszel Log-Rank test
    using pure NumPy + SciPy.
    """
    sub = pd.DataFrame({
        "group": df[group_col].astype(str).str.strip(),
        "time": pd.to_numeric(df[time_col], errors="coerce"),
        "event": _coerce_binary_event(df[event_col], invert=invert_event),
    }).dropna()
    sub = sub[sub["time"] >= 0.0]

    if sub.empty:
        raise ValueError("No complete survival observations found for selected time/event columns.")

    groups = sorted(sub["group"].unique().tolist())
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 groups for survival Log-Rank test (found {groups}).")

    curves = {}
    for g in groups:
        gd = sub[sub["group"] == g]
        t = gd["time"].values.astype(np.float64)
        e = (gd["event"].values > 0.5).astype(int)
        order = np.argsort(t)
        t, e = t[order], e[order]
        uniq_t = np.unique(t[e == 1])

        surv = 1.0
        xs, ys = [0.0], [1.0]
        for ti in uniq_t:
            at_risk = np.sum(t >= ti)
            died = np.sum((t == ti) & (e == 1))
            if at_risk > 0:
                surv *= (1.0 - died / at_risk)
            xs.append(float(ti))
            ys.append(float(surv))

        max_t = float(np.max(t)) if len(t) > 0 else 0.0
        if max_t > xs[-1]:
            xs.append(max_t)
            ys.append(float(surv))

        med_surv: Optional[float] = None
        for xv, yv in zip(xs, ys):
            if yv <= 0.5:
                med_surv = float(xv)
                break

        curves[g] = {
            "times": np.array(xs, dtype=np.float64),
            "survival_prob": np.array(ys, dtype=np.float64),
            "n": int(len(t)),
            "events": int(np.sum(e)),
            "median_survival": med_surv,
        }

    # Exact Mantel-Haenszel Log-Rank test (2-group hypergeometric or K-group generalization)
    all_event_times = np.unique(sub.loc[sub["event"] > 0.5, "time"].values)
    k = len(groups)
    g_times = [sub.loc[sub["group"] == g, "time"].values for g in groups]
    g_events = [(sub.loc[sub["group"] == g, "event"].values > 0.5).astype(int) for g in groups]

    if k == 2:
        t1, e1 = g_times[0], g_events[0]
        t2, e2 = g_times[1], g_events[1]
        o1 = e1_exp = var = 0.0
        for ti in all_event_times:
            n1 = np.sum(t1 >= ti)
            n2 = np.sum(t2 >= ti)
            d1 = np.sum((t1 == ti) & (e1 == 1))
            d2 = np.sum((t2 == ti) & (e2 == 1))
            n = n1 + n2
            d = d1 + d2
            if n > 1 and d > 0:
                o1 += d1
                e1_exp += d * (n1 / n)
                var += (n1 * n2 * d * (n - d)) / (n * n * (n - 1))
        chi2_lr = float(((o1 - e1_exp) ** 2) / var) if var > 0 else 0.0
        dof = 1
    else:
        obs = np.zeros(k, dtype=np.float64)
        exp = np.zeros(k, dtype=np.float64)
        cov = np.zeros((k, k), dtype=np.float64)
        for ti in all_event_times:
            ns = np.array([np.sum(gt >= ti) for gt in g_times], dtype=np.float64)
            ds = np.array([np.sum((gt == ti) & (ge == 1)) for gt, ge in zip(g_times, g_events)], dtype=np.float64)
            n = ns.sum()
            d = ds.sum()
            if n > 1 and d > 0:
                obs += ds
                exp += d * (ns / n)
                factor = d * (n - d) / (n * n * (n - 1))
                for i in range(k):
                    for j in range(k):
                        if i == j:
                            cov[i, j] += ns[i] * (n - ns[i]) * factor
                        else:
                            cov[i, j] -= ns[i] * ns[j] * factor
        diff = (obs - exp)[:-1]
        cov_red = cov[:-1, :-1]
        chi2_lr = float(diff @ np.linalg.pinv(cov_red) @ diff) if cov_red.size else 0.0
        dof = k - 1

    p_lr = float(np.clip(1.0 - stats.chi2.cdf(max(chi2_lr, 0.0), df=dof), 0.0, 1.0))
    return {
        "curves": curves,
        "chi2": chi2_lr,
        "dof": dof,
        "p_value": p_lr,
        "n_total": int(len(sub)),
        "total_events": int(np.sum(sub["event"] > 0.5)),
    }


def _apply_dark_theme(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=13.5, color="#F8FAFC"), x=0.01, xanchor="left"),
        paper_bgcolor=TRANSPARENT,
        plot_bgcolor=NAVY_BG,
        font=dict(color=FONT_COLOR, size=11),
        height=height,
        margin=dict(l=48, r=22, t=54, b=48),
        legend=dict(
            bgcolor="rgba(6,11,22,0.55)",
            bordercolor="rgba(56,189,248,0.22)",
            borderwidth=1,
            font=dict(size=10),
        ),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)")
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.28)")
    return fig


def build_categorical_fig(res: dict, cat_col: str) -> go.Figure:
    ct = res["contingency_table"]
    pct = res["pct_table"]
    groups = ct.index.tolist()
    categories = ct.columns.tolist()

    fig = go.Figure()
    for i, cat in enumerate(categories):
        color = CAT_PALETTE[i % len(CAT_PALETTE)]
        y_pct = [float(pct.loc[g, cat]) for g in groups]
        counts = [int(ct.loc[g, cat]) for g in groups]
        labels = [f"{p:.1f}%<br>(n={n})" if p >= 12 else "" for p, n in zip(y_pct, counts)]
        hover = [
            f"<b>{g}</b> — {cat}<br>{p:.1f}% ({n} of {int(ct.loc[g].sum())})<extra></extra>"
            for g, p, n in zip(groups, y_pct, counts)
        ]
        fig.add_trace(
            go.Bar(
                name=str(cat),
                x=groups,
                y=y_pct,
                marker_color=color,
                text=labels,
                textposition="inside",
                textfont=dict(size=10, color="#F8FAFC"),
                hovertemplate=hover,
            )
        )

    stat_note = (
        f"χ² = {res['chi2']:.2f}, p = {res['p_value']:.2e}"
        if res["test_name"] == "Chi-Square"
        else f"Fisher's Exact p = {res['p_value']:.2e}"
    )
    fig.update_layout(barmode="stack", yaxis_range=[0, 114])
    fig.add_annotation(
        x=0.5,
        y=1.06,
        xref="paper",
        yref="paper",
        text=f"<b>{stat_note}</b>",
        showarrow=False,
        font=dict(size=10.5, color="#BAE6FD"),
    )
    fig.update_yaxes(title_text="Percentage (%)")
    return _apply_dark_theme(fig, f"Categorical Anchoring: {cat_col} (N={res['n_total']})", height=390)


def build_continuous_fig(df: pd.DataFrame, group_col: str, num_col: str, res: dict) -> go.Figure:
    sub = df[[group_col, num_col]].copy()
    sub[group_col] = sub[group_col].astype(str).str.strip()
    sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce")
    sub = sub.dropna()

    fig = go.Figure()
    for i, g in enumerate(res["groups"]):
        vals = sub.loc[sub[group_col] == g, num_col].values
        color = SUBTYPE_COLORS.get(g, CAT_PALETTE[i % len(CAT_PALETTE)])
        gs = res["group_stats"][g]
        fig.add_trace(
            go.Violin(
                x=[g] * len(vals),
                y=vals,
                name=f"{g} (med={gs['median']:.2f}, n={gs['n']})",
                box_visible=True,
                meanline_visible=True,
                line_color=color,
                fillcolor=color,
                opacity=0.38,
                points="outliers",
                marker=dict(size=4.5, color=color, opacity=0.8),
                hovertemplate=f"<b>{g}</b><br>{num_col}: %{{y:.2f}}<extra></extra>",
            )
        )

    fig.add_annotation(
        x=0.5,
        y=1.06,
        xref="paper",
        yref="paper",
        text=f"<b>{res['test_name']}: p = {res['p_value']:.4f}</b>",
        showarrow=False,
        font=dict(size=10.5, color="#BAE6FD"),
    )
    fig.update_yaxes(title_text=num_col)
    return _apply_dark_theme(fig, f"Continuous Distribution: {num_col} (N={res['n_total']})", height=390)


def build_km_fig(km_res: dict, time_label: str) -> go.Figure:
    fig = go.Figure()
    for i, (g, curve) in enumerate(km_res["curves"].items()):
        color = SUBTYPE_COLORS.get(g, CAT_PALETTE[i % len(CAT_PALETTE)])
        med_txt = f"{curve['median_survival']:.2f}" if curve["median_survival"] is not None else "NR"
        fig.add_trace(
            go.Scatter(
                x=curve["times"],
                y=curve["survival_prob"],
                mode="lines",
                line=dict(color=color, width=2.6, shape="hv"),
                name=f"{g} (n={curve['n']}, events={curve['events']}, med={med_txt})",
                hovertemplate=(
                    f"<b>{g}</b><br>"
                    f"Time ({time_label}): %{{x:.2f}}<br>"
                    f"Survival Prob: %{{y:.3f}}<extra></extra>"
                ),
            )
        )

    fig.add_hline(y=0.50, line_dash="dot", line_color=SLATE_LIGHT, line_width=1.1)
    null_note = " (null)" if km_res["p_value"] >= 0.05 else ""
    fig.add_annotation(
        x=0.98,
        y=0.56,
        xref="paper",
        yref="paper",
        xanchor="right",
        align="right",
        text=(
            f"<b>Mantel-Haenszel Log-Rank</b><br>"
            f"χ² = {km_res['chi2']:.2f} (df={km_res['dof']})<br>"
            f"<b>p = {km_res['p_value']:.4f}{null_note}</b>"
        ),
        showarrow=False,
        bgcolor="rgba(6,11,22,0.78)",
        bordercolor="rgba(56,189,248,0.35)",
        borderwidth=1,
        borderpad=7,
        font=dict(size=10.5, color="#F8FAFC"),
    )
    fig.update_yaxes(title_text="Survival Probability", range=[-0.02, 1.04])
    fig.update_xaxes(title_text=f"Survival Time ({time_label})")
    return _apply_dark_theme(fig, f"Kaplan-Meier Overall Survival (N={km_res['n_total']}, events={km_res['total_events']})", height=430)


@st.cache_data
def _load_pooled_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _build_metadata_template_csv(predictions_df: Optional[pd.DataFrame]) -> bytes:
    if predictions_df is not None and not predictions_df.empty:
        id_col = next((c for c in predictions_df.columns if c.lower() in {"sample_id", "sample"}), predictions_df.columns[0])
        ids = predictions_df[id_col].astype(str).tolist()[:12]
    else:
        ids = [f"Sample_{i:02d}" for i in range(1, 13)]
    n = len(ids)
    tpl = pd.DataFrame({
        "Sample_ID": ids,
        "site_onset": ["Bulbar" if i % 3 == 0 else "Spinal" for i in range(n)],
        "age_onset": [round(54.0 + 1.9 * i, 1) for i in range(n)],
        "survival_yr": [round(1.1 + 0.35 * i, 2) for i in range(n)],
        "event": [1 if i % 4 != 0 else 0 for i in range(n)],
    })
    return tpl.to_csv(index=False).encode("utf-8")


def render_clinical_anchoring_explorer(
    predictions_df: Optional[pd.DataFrame] = None,
    key_prefix: str = "clin",
) -> None:
    """Render the interactive Clinical Anchoring & Kaplan-Meier Survival Explorer."""
    st.caption(
        "Non-circular external clinical anchoring & survival verification "
        "(pure NumPy/SciPy + Plotly) — strictly Research Use Only (RUO)."
    )

    mode = st.radio(
        "Select Clinical Validation Dataset:",
        [
            "Pooled Dutch Validation Cohort (N = 397: GSE112676 + GSE112680)",
            "Upload Custom Clinical Metadata CSV",
        ],
        horizontal=True,
        key=f"{key_prefix}_mode",
    )

    active_df: Optional[pd.DataFrame] = None
    group_col = "Predicted_Subtype"
    cat_col = None
    num_col = None
    time_col = None
    event_col = None
    invert_event = False
    is_pooled_mode = mode.startswith("Pooled")

    if is_pooled_mode:
        if not os.path.exists(POOLED_N397_CSV):
            st.warning(f"Pooled validation file missing at `{POOLED_N397_CSV}`. Run `12_pooled_survival_gse112676_112680.py`.")
            return
        active_df = _load_pooled_csv(POOLED_N397_CSV).copy()
        active_df["Predicted_Subtype"] = active_df["Predicted_Subtype"].apply(_std_subtype)
        cat_col = "site_onset_std" if "site_onset_std" in active_df.columns else "site_onset"
        num_col = "age_onset"
        time_col = "survival_yr"
        event_col = "event"
        invert_event = False
    else:
        t_col, u_col = st.columns([1.0, 2.0])
        with t_col:
            st.download_button(
                "📥 Download Sample Metadata Template CSV",
                data=_build_metadata_template_csv(predictions_df),
                file_name="AXIS_clinical_metadata_template.csv",
                mime="text/csv",
                key=f"{key_prefix}_tpl_dl",
            )
        with u_col:
            meta_file = st.file_uploader(
                "Upload clinical_metadata.csv (merged on Sample_ID with active cohort predictions, or include Predicted_Subtype)",
                type=["csv"],
                key=f"{key_prefix}_meta_up",
            )
        if meta_file is None:
            st.info("Upload a `clinical_metadata.csv` file (or switch to the Pooled N = 397 Dutch cohort) to run anchoring tests.")
            return

        meta_df = pd.read_csv(io.BytesIO(meta_file.getvalue()))
        meta_id_col = next((c for c in meta_df.columns if c.lower() in {"sample_id", "sample", "id"}), meta_df.columns[0])

        if predictions_df is not None and not predictions_df.empty and "Predicted_Subtype" not in meta_df.columns:
            pred_copy = predictions_df.copy()
            pred_id_col = next((c for c in pred_copy.columns if c.lower() in {"sample_id", "sample", "id"}), pred_copy.columns[0])
            if "Predicted_Subtype" not in pred_copy.columns:
                if "Prob_ALS_SG" in pred_copy.columns:
                    pred_copy["Predicted_Subtype"] = np.where(
                        pd.to_numeric(pred_copy["Prob_ALS_SG"], errors="coerce").fillna(0.5) >= 0.5,
                        "ALS-SG",
                        "ALS-Ox",
                    )
                else:
                    st.error("Active predictions table lacks both `Predicted_Subtype` and `Prob_ALS_SG`.")
                    return
            pred_copy["_join_id"] = pred_copy[pred_id_col].astype(str).str.strip()
            meta_df["_join_id"] = meta_df[meta_id_col].astype(str).str.strip()
            active_df = pred_copy[["_join_id", "Predicted_Subtype"]].merge(meta_df, on="_join_id", how="inner")
            if active_df.empty:
                st.error("No overlapping Sample_ID values matched between active predictions and uploaded metadata CSV.")
                return
            st.success(f"Matched **{len(active_df)}** records on `Sample_ID`.")
        elif any("subtype" in c.lower() for c in meta_df.columns):
            sub_src = next(c for c in meta_df.columns if "subtype" in c.lower())
            active_df = meta_df.copy()
            active_df["Predicted_Subtype"] = active_df[sub_src].apply(_std_subtype)
        else:
            st.error("No active cohort predictions found to merge, and uploaded CSV lacks a `Predicted_Subtype` column.")
            return

        active_df["Predicted_Subtype"] = active_df["Predicted_Subtype"].apply(_std_subtype)
        usable_cols = [c for c in active_df.columns if c not in {"_join_id", "Predicted_Subtype", meta_id_col}]
        c1, c2, c3, c4 = st.columns(4)
        cat_col = c1.selectbox("Categorical Column", ["(None)"] + usable_cols, index=min(1, len(usable_cols)), key=f"{key_prefix}_cat")
        num_col = c2.selectbox("Continuous Column", ["(None)"] + usable_cols, index=min(2, len(usable_cols)), key=f"{key_prefix}_num")
        time_col = c3.selectbox("Survival Time Column", ["(None)"] + usable_cols, index=min(3, len(usable_cols)), key=f"{key_prefix}_time")
        event_col = c4.selectbox("Event / Status Column", ["(None)"] + usable_cols, index=min(4, len(usable_cols)), key=f"{key_prefix}_ev")
        invert_event = st.checkbox("Invert Event Column (check if 0 = event/death, e.g., `censored == 0`)", value=False, key=f"{key_prefix}_inv")
        cat_col = None if cat_col == "(None)" else cat_col
        num_col = None if num_col == "(None)" else num_col
        time_col = None if time_col == "(None)" else time_col
        event_col = None if event_col == "(None)" else event_col

    if active_df is None or active_df.empty:
        return

    # Top subtype counts KPI strip
    n_total = len(active_df)
    vc = active_df[group_col].value_counts()
    n_ox = int(vc.get("ALS-Ox", 0))
    n_sg = int(vc.get("ALS-SG", 0))
    summary_rows: List[dict] = [
        {
            "Endpoint": "Cohort Sample Size (N)",
            "ALS-Ox": f"{n_ox} ({100*n_ox/n_total:.1f}%)" if n_ox else "0",
            "ALS-SG": f"{n_sg} ({100*n_sg/n_total:.1f}%)" if n_sg else "0",
            "Test": "Descriptive",
            "Statistic": f"Total N = {n_total}",
            "P_value": "",
        }
    ]

    # Run statistical engines safely
    cat_res = None
    num_res = None
    km_res = None

    if cat_col:
        try:
            cat_res = run_categorical_anchoring(active_df, group_col, cat_col)
            ox_s = ", ".join(f"{c}: {cat_res['contingency_table'].loc['ALS-Ox', c]}" for c in cat_res["contingency_table"].columns) if "ALS-Ox" in cat_res["contingency_table"].index else "—"
            sg_s = ", ".join(f"{c}: {cat_res['contingency_table'].loc['ALS-SG', c]}" for c in cat_res["contingency_table"].columns) if "ALS-SG" in cat_res["contingency_table"].index else "—"
            stat_txt = f"χ² = {cat_res['chi2']:.2f}" + (f" (OR={cat_res['odds_ratio']:.2f})" if cat_res["odds_ratio"] is not None else "")
            summary_rows.append({
                "Endpoint": f"Categorical: {cat_col}",
                "ALS-Ox": ox_s,
                "ALS-SG": sg_s,
                "Test": cat_res["test_name"],
                "Statistic": stat_txt,
                "P_value": f"{cat_res['p_value']:.4e}",
            })
        except Exception as exc:
            st.warning(f"Categorical test skipped: {exc}")

    if num_col:
        try:
            num_res = run_continuous_anchoring(active_df, group_col, num_col)
            ox_g = num_res["group_stats"].get("ALS-Ox")
            sg_g = num_res["group_stats"].get("ALS-SG")
            summary_rows.append({
                "Endpoint": f"Continuous: {num_col} (med [IQR])",
                "ALS-Ox": f"{ox_g['median']:.2f} [{ox_g['q1']:.2f}-{ox_g['q3']:.2f}] (n={ox_g['n']})" if ox_g else "—",
                "ALS-SG": f"{sg_g['median']:.2f} [{sg_g['q1']:.2f}-{sg_g['q3']:.2f}] (n={sg_g['n']})" if sg_g else "—",
                "Test": num_res["test_name"],
                "Statistic": f"Stat = {num_res['statistic']:.1f}",
                "P_value": f"{num_res['p_value']:.4e}",
            })
        except Exception as exc:
            st.warning(f"Continuous test skipped: {exc}")

    # Mortality Fisher exact test for pooled N=397 (or any binary event column)
    if time_col and event_col:
        try:
            km_res = compute_km_and_logrank(active_df, group_col, time_col, event_col, invert_event=invert_event)
            ox_c = km_res["curves"].get("ALS-Ox")
            sg_c = km_res["curves"].get("ALS-SG")
            # Also add mortality Fisher test row when 2 groups present
            ev_bin = _coerce_binary_event(active_df[event_col], invert=invert_event)
            tmp_m = pd.DataFrame({group_col: active_df[group_col], "_ev": ev_bin}).dropna()
            if tmp_m[group_col].nunique() == 2:
                ct_m = pd.crosstab(tmp_m[group_col], (tmp_m["_ev"] > 0.5).astype(int)).reindex(columns=[1, 0], fill_value=0)
                if ct_m.shape == (2, 2):
                    ordered_idx = ["ALS-Ox", "ALS-SG"] if {"ALS-Ox", "ALS-SG"}.issubset(ct_m.index) else list(ct_m.index)
                    ct_m = ct_m.reindex(index=ordered_idx)
                    or_m, p_m = stats.fisher_exact(ct_m.values)
                    r0, r1 = ordered_idx[0], ordered_idx[1]
                    summary_rows.append({
                        "Endpoint": f"Event / Mortality ({event_col})",
                        "ALS-Ox": f"{int(ct_m.loc[r0, 1])}/{int(ct_m.loc[r0].sum())} ({100*ct_m.loc[r0,1]/ct_m.loc[r0].sum():.1f}%)",
                        "ALS-SG": f"{int(ct_m.loc[r1, 1])}/{int(ct_m.loc[r1].sum())} ({100*ct_m.loc[r1,1]/ct_m.loc[r1].sum():.1f}%)",
                        "Test": "Fisher's Exact",
                        "Statistic": f"OR ({r0} vs {r1}) = {or_m:.4f}",
                        "P_value": f"{p_m:.4e}",
                    })

            summary_rows.append({
                "Endpoint": f"Survival Time, KM med ({time_col})",
                "ALS-Ox": f"{ox_c['median_survival']:.2f}" if (ox_c and ox_c["median_survival"] is not None) else "NR",
                "ALS-SG": f"{sg_c['median_survival']:.2f}" if (sg_c and sg_c["median_survival"] is not None) else "NR",
                "Test": "Mantel-Haenszel Log-Rank",
                "Statistic": f"χ² = {km_res['chi2']:.4f}",
                "P_value": f"{km_res['p_value']:.4e}",
            })
        except Exception as exc:
            st.warning(f"Survival analysis skipped: {exc}")

    # Top row: 2 side-by-side Plotly plots (Categorical + Continuous)
    col_l, col_r = st.columns(2)
    with col_l:
        if cat_res is not None:
            st.plotly_chart(build_categorical_fig(cat_res, cat_col), use_container_width=True, key=f"{key_prefix}_cat_fig")
    with col_r:
        if num_res is not None:
            st.plotly_chart(build_continuous_fig(active_df, group_col, num_col, num_res), use_container_width=True, key=f"{key_prefix}_num_fig")

    # Full-width Interactive Kaplan-Meier Survival Curve
    if km_res is not None:
        st.plotly_chart(build_km_fig(km_res, time_col), use_container_width=True, key=f"{key_prefix}_km_fig")

    # Summary stats table + 1-click CSV export
    summary_df = pd.DataFrame(summary_rows)
    st.markdown("#### Clinical Anchoring Statistical Summary")
    st.dataframe(summary_df, width="stretch")
    st.download_button(
        "📥 Export Clinical Anchoring Stats (CSV)",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="AXIS_Clinical_Anchoring_Stats.csv",
        mime="text/csv",
        key=f"{key_prefix}_stats_dl",
    )
