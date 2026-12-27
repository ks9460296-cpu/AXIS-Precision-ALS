"""
Step 11: DESeq2-style Median-of-Ratios Normalization + Negative Binomial GLM (statsmodels)
& Subtype-Matched LINCS L1000 Drug Repurposing

Inputs:
  - GSE234297_gene_raw_counts.txt.gz (96 sALS + 48 healthy control whole-blood RNA-seq)
  - als_ideathon_outputs/sals_subtype_assignments.csv (ALS-Subtype-1 -> ALS-SG, ALS-Subtype-2 -> ALS-Ox)

Outputs (saved to als_ideathon_outputs/):
  - nb_glm_size_factors.csv
  - nb_glm_ALS-SG_DEGs_vs_Control.csv
  - nb_glm_ALS-Ox_DEGs_vs_Control.csv
  - nb_glm_ALS-SG_up_symbols.txt
  - nb_glm_ALS-Ox_up_symbols.txt
  - nb_glm_ALS-SG_UP_LINCS_L1000_Chem_Pert_down.csv
  - nb_glm_ALS-Ox_UP_LINCS_L1000_Chem_Pert_down.csv
  - nb_glm_TOP_L1000_DRUGS_SUMMARY.csv

Requirements:
  pip install pandas numpy scipy statsmodels requests
"""

import gzip
import os
import time
import warnings
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

RAW_COUNTS_GZ = "GSE234297_gene_raw_counts.txt.gz"
ASSIGNMENTS_CSV = os.path.join("als_ideathon_outputs", "sals_subtype_assignments.csv")
OUT_DIR = "als_ideathon_outputs"

SUBTYPE_MAP = {
    "ALS-Subtype-1": "ALS-SG",
    "ALS-Subtype-2": "ALS-Ox",
}

TOP_N_VAR_GENES = 3500
FDR_THRESHOLD = 0.05
UP_LOG2FC_THRESHOLD = 0.3
TOP_N_UP_GENES = 150
ENRICHR_LIBRARY = "LINCS_L1000_Chem_Pert_down"

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_counts_and_labels():
    """Load raw count matrix and align with subtype assignments and 48 controls."""
    if not os.path.exists(RAW_COUNTS_GZ):
        raise FileNotFoundError(f"Missing raw count file: {RAW_COUNTS_GZ}")
    if not os.path.exists(ASSIGNMENTS_CSV):
        raise FileNotFoundError(f"Missing subtype assignments file: {ASSIGNMENTS_CSV}")

    with gzip.open(RAW_COUNTS_GZ, "rt") as f:
        counts_df = pd.read_csv(f, sep="\t", index_col=0)

    clean_index = pd.Index(counts_df.index.astype(str).str.strip(), name="EntrezGeneID")
    counts_cols = counts_df.columns
    counts_df = counts_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    # Round fractional expected counts (e.g., RSEM) to non-negative integers, matching DESeq2 convention
    counts_mat = np.rint(np.clip(counts_df.values, 0.0, None))
    counts_df = pd.DataFrame(counts_mat, index=clean_index, columns=counts_cols)

    # Deduplicate Entrez IDs if any by summing counts
    if counts_df.index.duplicated().any():
        counts_df = counts_df.groupby(level=0).sum()

    ctrl_cols = [c for c in counts_df.columns if "control" in c.lower() or "ctrl" in c.lower()]
    if len(ctrl_cols) == 0:
        raise ValueError("Could not detect control sample columns.")

    assign_df = pd.read_csv(ASSIGNMENTS_CSV)
    assign_df["Sample"] = assign_df["Sample"].astype(str).str.strip()
    assign_df["Label"] = assign_df["Subtype"].map(SUBTYPE_MAP)
    if assign_df["Label"].isna().any():
        unmapped = assign_df.loc[assign_df["Label"].isna(), "Subtype"].unique().tolist()
        raise ValueError(f"Unexpected subtype labels in {ASSIGNMENTS_CSV}: {unmapped}")

    assigned_samples = [s for s in assign_df["Sample"].tolist() if s in counts_df.columns]
    missing_samples = sorted(set(assign_df["Sample"]) - set(assigned_samples))
    if missing_samples:
        raise ValueError(f"Samples in assignments missing from raw counts: {missing_samples[:10]}")

    assign_df = assign_df[assign_df["Sample"].isin(assigned_samples)].copy()
    ordered_samples = assigned_samples + ctrl_cols
    counts_sub = counts_df[ordered_samples].copy()

    # Low-expression filter matching 01_als_subtyping.py (>=10 counts in >=20% of samples)
    min_samples = int(0.20 * counts_sub.shape[1])
    keep_mask = (counts_sub >= 10).sum(axis=1) >= min_samples
    counts_filt = counts_sub.loc[keep_mask].copy()

    print(f"[INFO] Loaded raw matrix: {counts_df.shape[0]} genes x {counts_df.shape[1]} samples")
    print(f"[INFO] Aligned samples: {len(assigned_samples)} sALS cases + {len(ctrl_cols)} controls")
    for label in ["ALS-SG", "ALS-Ox"]:
        n_sub = (assign_df["Label"] == label).sum()
        print(f"       {label}: n={n_sub}")
    print(f"[INFO] Genes after low-expression filter (>=10 in >={min_samples} samples): {counts_filt.shape[0]}")

    return counts_filt, assign_df, ctrl_cols


def deseq2_median_of_ratios(counts_df: pd.DataFrame):
    """
    Compute DESeq2-style median-of-ratios size factors across all samples.

    Uses genes with strictly positive counts in every sample to construct the
    geometric-mean pseudo-reference (falls back to positive-count geometric mean
    if no genes are strictly positive in all samples).
    """
    mat = counts_df.values.astype(np.float64)
    all_pos = np.all(mat > 0, axis=1)

    if np.sum(all_pos) >= 100:
        log_mat = np.log(mat[all_pos])
        log_geom_mean = log_mat.mean(axis=1, keepdims=True)
        log_ratios = log_mat - log_geom_mean
        log_sf = np.median(log_ratios, axis=0)
        n_ref_genes = int(np.sum(all_pos))
        method = "standard_all_positive"
    else:
        # Poscounts fallback
        log_mat = np.where(mat > 0, np.log(np.where(mat > 0, mat, 1.0)), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            log_geom_mean = np.nanmean(log_mat, axis=1, keepdims=True)
            log_ratios = log_mat - log_geom_mean
            log_sf = np.nanmedian(log_ratios, axis=0)
        n_ref_genes = int(np.sum(np.isfinite(log_geom_mean)))
        method = "poscounts_fallback"

    size_factors = np.exp(log_sf)
    # Normalize geometric mean of size factors to 1 (numerical stability)
    size_factors = size_factors / np.exp(np.mean(np.log(size_factors)))
    sf_series = pd.Series(size_factors, index=counts_df.columns, name="size_factor")
    norm_counts = counts_df.div(sf_series, axis=1)

    print(
        f"[INFO] DESeq2 median-of-ratios ({method}, {n_ref_genes} reference genes): "
        f"size factors min={sf_series.min():.3f}, median={sf_series.median():.3f}, max={sf_series.max():.3f}"
    )
    sf_series.to_csv(os.path.join(OUT_DIR, "nb_glm_size_factors.csv"))
    return norm_counts, sf_series


def estimate_nb_alpha_mom(y: np.ndarray, mu_hat: np.ndarray, df_resid: int) -> float:
    """
    Estimate Negative Binomial dispersion alpha (Var(Y) = mu + alpha * mu^2)
    via residual method-of-moments, clipped to [1e-4, 5.0].
    """
    valid = mu_hat > 1e-6
    if np.sum(valid) <= df_resid or df_resid <= 0:
        return 0.1
    yv = y[valid]
    mv = mu_hat[valid]
    alpha_est = np.sum(((yv - mv) ** 2 - mv) / (mv ** 2)) / df_resid
    if not np.isfinite(alpha_est):
        return 0.1
    return float(np.clip(alpha_est, 1e-4, 5.0))


def run_nb_glm_for_subtype(
    counts_df: pd.DataFrame,
    norm_counts_df: pd.DataFrame,
    size_factors: pd.Series,
    subtype_samples: list,
    ctrl_cols: list,
    subtype_label: str,
    top_n_var: int = TOP_N_VAR_GENES,
) -> pd.DataFrame:
    """Fit per-gene Negative Binomial GLM with log(size_factor) offset for subtype vs. controls."""
    sub_cols = subtype_samples + ctrl_cols
    n_sub = len(subtype_samples)
    n_ctrl = len(ctrl_cols)

    # Select top N most variable genes across subtype + controls on log2(norm_counts + 1)
    log_norm_sub = np.log2(norm_counts_df[sub_cols] + 1.0)
    gene_vars = log_norm_sub.var(axis=1)
    selected_genes = gene_vars.nlargest(top_n_var).index.tolist()

    y_mat = counts_df.loc[selected_genes, sub_cols].values.astype(np.float64)
    norm_mat = norm_counts_df.loc[selected_genes, sub_cols].values.astype(np.float64)
    sf_vec = size_factors.loc[sub_cols].values.astype(np.float64)
    log_sf = np.log(sf_vec)

    group = np.concatenate([np.ones(n_sub), np.zeros(n_ctrl)])
    X = sm.add_constant(group, prepend=True)
    df_resid = len(sub_cols) - X.shape[1]
    ln2 = np.log(2.0)

    print(
        f"\n[INFO] Running NB GLM for {subtype_label} (n={n_sub}) vs. Controls (n={n_ctrl}) "
        f"on top {len(selected_genes)} variable genes..."
    )
    t0 = time.time()

    rows = []
    n_failed = 0
    n_nonconv = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, gene_id in enumerate(selected_genes):
            y = y_mat[idx]
            norm_y = norm_mat[idx]
            base_mean = float(np.mean(norm_y))

            # Initial expected counts from group-specific normalized means * size factors
            mu_sub = max(float(np.mean(norm_y[:n_sub])), 1e-4)
            mu_ctrl = max(float(np.mean(norm_y[n_sub:])), 1e-4)
            mu_init = np.concatenate([np.full(n_sub, mu_sub), np.full(n_ctrl, mu_ctrl)]) * sf_vec

            alpha = estimate_nb_alpha_mom(y, mu_init, df_resid)

            try:
                model = sm.GLM(
                    y,
                    X,
                    family=sm.families.NegativeBinomial(alpha=alpha),
                    offset=log_sf,
                )
                res = model.fit(maxiter=100, tol=1e-8)

                beta = float(res.params[1])
                se = float(res.bse[1])
                z_stat = float(res.tvalues[1])
                pval = float(res.pvalues[1])
                converged = bool(res.converged)

                if not (np.isfinite(beta) and np.isfinite(se) and np.isfinite(pval)):
                    raise ValueError("Non-finite GLM parameter or p-value")

                if not converged:
                    n_nonconv += 1

                rows.append(
                    {
                        "EntrezGeneID": gene_id,
                        "baseMean": base_mean,
                        "log2FC": beta / ln2,
                        "SE_log2FC": se / ln2,
                        "alpha_disp": alpha,
                        "stat": z_stat,
                        "pval": float(np.clip(pval, 0.0, 1.0)),
                        "converged": converged,
                    }
                )
            except Exception:
                n_failed += 1
                rows.append(
                    {
                        "EntrezGeneID": gene_id,
                        "baseMean": base_mean,
                        "log2FC": float(np.log2((mu_sub + 1e-4) / (mu_ctrl + 1e-4))),
                        "SE_log2FC": np.nan,
                        "alpha_disp": alpha,
                        "stat": np.nan,
                        "pval": 1.0,
                        "converged": False,
                    }
                )

    elapsed = time.time() - t0
    deg_df = pd.DataFrame(rows)
    _, fdr, _, _ = multipletests(deg_df["pval"].values, method="fdr_bh")
    deg_df["FDR"] = fdr
    deg_df = deg_df.sort_values(["FDR", "pval"], ascending=[True, True]).reset_index(drop=True)

    n_sig = int((deg_df["FDR"] < FDR_THRESHOLD).sum())
    n_up = int(((deg_df["FDR"] < FDR_THRESHOLD) & (deg_df["log2FC"] > UP_LOG2FC_THRESHOLD)).sum())
    n_down = int(((deg_df["FDR"] < FDR_THRESHOLD) & (deg_df["log2FC"] < -UP_LOG2FC_THRESHOLD)).sum())
    print(
        f"[RESULT] {subtype_label} finished in {elapsed:.1f}s | "
        f"FDR<{FDR_THRESHOLD}: {n_sig} DEGs ({n_up} up w/ log2FC>{UP_LOG2FC_THRESHOLD}, "
        f"{n_down} down w/ log2FC<-{UP_LOG2FC_THRESHOLD}) | "
        f"non-converged={n_nonconv}, failed={n_failed}"
    )
    return deg_df


def map_entrez_to_symbol(entrez_ids: list) -> dict:
    """Batch-convert NCBI Entrez IDs to official HGNC gene symbols via MyGene.info."""
    unique_ids = list(dict.fromkeys(str(x).strip() for x in entrez_ids if str(x).strip()))
    mapping = {}
    batch_size = 500
    for i in range(0, len(unique_ids), batch_size):
        batch = unique_ids[i : i + batch_size]
        for attempt in range(3):
            try:
                resp = requests.post(
                    "https://mygene.info/v3/gene",
                    data={"ids": ",".join(batch), "fields": "symbol", "species": "human"},
                    timeout=30,
                )
                resp.raise_for_status()
                for item in resp.json():
                    q = str(item.get("query", ""))
                    sym = item.get("symbol")
                    if sym:
                        mapping[q] = sym
                break
            except Exception as exc:
                if attempt == 2:
                    raise
                print(f"[WARN] MyGene.info retry {attempt + 1}/3 after error: {exc}")
                time.sleep(1.5 * (attempt + 1))
    return mapping


def query_enrichr(gene_symbols: list, description: str, library: str = ENRICHR_LIBRARY) -> pd.DataFrame:
    """Submit HGNC symbols to Enrichr and return enrichment table for the requested library."""
    add_url = "https://maayanlab.cloud/Enrichr/addList"
    payload = {
        "list": (None, "\n".join(gene_symbols)),
        "description": (None, description),
    }
    user_list_id = None
    for attempt in range(3):
        try:
            resp = requests.post(add_url, files=payload, timeout=30)
            resp.raise_for_status()
            user_list_id = resp.json()["userListId"]
            break
        except Exception as exc:
            if attempt == 2:
                raise
            print(f"[WARN] Enrichr addList retry {attempt + 1}/3 after error: {exc}")
            time.sleep(1.5 * (attempt + 1))

    time.sleep(0.5)
    e_url = f"https://maayanlab.cloud/Enrichr/enrich?userListId={user_list_id}&backgroundType={library}"
    rows = []
    for attempt in range(3):
        try:
            r = requests.get(e_url, timeout=30)
            r.raise_for_status()
            rows = r.json().get(library, [])
            break
        except Exception as exc:
            if attempt == 2:
                raise
            print(f"[WARN] Enrichr enrich retry {attempt + 1}/3 after error: {exc}")
            time.sleep(1.5 * (attempt + 1))

    # Enrichr row format: [rank, term, pval, zscore, combined_score, overlap_genes, adj_pval, ...]
    parsed = [
        {
            "Rank": row[0],
            "Term": row[1],
            "P_value": row[2],
            "Z_score": row[3],
            "Combined_Score": row[4],
            "Overlap_Count": len(row[5]),
            "Overlap_Genes": ", ".join(row[5]),
            "Adj_P_value": row[6],
        }
        for row in rows[:20]
    ]
    return pd.DataFrame(parsed)


def main():
    counts_filt, assign_df, ctrl_cols = load_raw_counts_and_labels()
    norm_counts, size_factors = deseq2_median_of_ratios(counts_filt)

    summary_rows = []
    all_deg_tables = {}

    for subtype_label in ["ALS-SG", "ALS-Ox"]:
        sub_samples = assign_df.loc[assign_df["Label"] == subtype_label, "Sample"].tolist()
        deg_df = run_nb_glm_for_subtype(
            counts_filt,
            norm_counts,
            size_factors,
            sub_samples,
            ctrl_cols,
            subtype_label,
            top_n_var=TOP_N_VAR_GENES,
        )
        all_deg_tables[subtype_label] = deg_df

    # Map all tested Entrez IDs once via MyGene.info so DEG tables include Symbol column too
    all_tested_ids = sorted(
        set().union(*[set(df["EntrezGeneID"].tolist()) for df in all_deg_tables.values()])
    )
    print(f"\n[INFO] Mapping {len(all_tested_ids)} Entrez IDs to HGNC symbols via MyGene.info...")
    entrez_to_symbol = map_entrez_to_symbol(all_tested_ids)
    print(f"[INFO] Mapped {len(entrez_to_symbol)}/{len(all_tested_ids)} Entrez IDs to symbols.")

    for subtype_label in ["ALS-SG", "ALS-Ox"]:
        deg_df = all_deg_tables[subtype_label].copy()
        deg_df.insert(1, "Symbol", deg_df["EntrezGeneID"].map(entrez_to_symbol).fillna(""))

        deg_out = os.path.join(OUT_DIR, f"nb_glm_{subtype_label}_DEGs_vs_Control.csv")
        deg_df.to_csv(deg_out, index=False)
        print(f"\n[INFO] Saved DEG table: {deg_out}")

        # Top 150 up-regulated genes (log2FC > 0.3, FDR < 0.05)
        up_candidates = deg_df[
            (deg_df["FDR"] < FDR_THRESHOLD) & (deg_df["log2FC"] > UP_LOG2FC_THRESHOLD)
        ].nlargest(TOP_N_UP_GENES, "log2FC")

        up_ids = up_candidates["EntrezGeneID"].tolist()
        up_syms = []
        seen_syms = set()
        for gid in up_ids:
            sym = entrez_to_symbol.get(gid)
            if sym and sym not in seen_syms:
                up_syms.append(sym)
                seen_syms.add(sym)

        sym_out = os.path.join(OUT_DIR, f"nb_glm_{subtype_label}_up_symbols.txt")
        with open(sym_out, "w") as f:
            f.write("\n".join(up_syms))

        print(
            f"[INFO] {subtype_label}: selected {len(up_ids)} up-regulated Entrez IDs "
            f"(log2FC>{UP_LOG2FC_THRESHOLD}, FDR<{FDR_THRESHOLD}) -> {len(up_syms)} unique HGNC symbols"
        )
        print(f"       Sample up symbols: {up_syms[:10]}")

        if len(up_syms) < 5:
            print(f"[WARN] Too few mapped up-regulated symbols ({len(up_syms)}) for Enrichr query on {subtype_label}.")
            continue

        print(f"[INFO] Querying Enrichr {ENRICHR_LIBRARY} for {subtype_label}...")
        enrich_df = query_enrichr(up_syms, f"NB_GLM_{subtype_label}_UP", ENRICHR_LIBRARY)
        enrich_out = os.path.join(OUT_DIR, f"nb_glm_{subtype_label}_UP_{ENRICHR_LIBRARY}.csv")
        enrich_df.to_csv(enrich_out, index=False)
        print(f"[INFO] Saved Enrichr results: {enrich_out}")

        print(f"\n=== Top 5 {ENRICHR_LIBRARY} Drugs for {subtype_label} ===")
        if enrich_df.empty:
            print("  (No enrichment terms returned)")
        else:
            for _, r in enrich_df.head(5).iterrows():
                print(
                    f"  {int(r['Rank']):2d}. {r['Term']} | "
                    f"Combined Score = {r['Combined_Score']:.2f} | "
                    f"Adj. P-value = {r['Adj_P_value']:.4e}"
                )
                summary_rows.append(
                    {
                        "Subtype": subtype_label,
                        "Rank": int(r["Rank"]),
                        "Drug_Perturbation": r["Term"],
                        "Combined_Score": float(r["Combined_Score"]),
                        "Adj_P_value": float(r["Adj_P_value"]),
                        "P_value": float(r["P_value"]),
                        "Overlap_Count": int(r["Overlap_Count"]),
                        "Overlap_Genes": r["Overlap_Genes"],
                        "Query_Gene_Count": len(up_syms),
                    }
                )

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_out = os.path.join(OUT_DIR, "nb_glm_TOP_L1000_DRUGS_SUMMARY.csv")
        summary_df.to_csv(summary_out, index=False)
        print(f"\n[DONE] Saved combined summary to {summary_out}")
    else:
        print("\n[WARN] No Enrichr summary rows produced.")


if __name__ == "__main__":
    main()
