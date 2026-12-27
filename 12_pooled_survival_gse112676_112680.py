"""
Step 12: Pooled External Clinical Survival Validation (GSE112676 + GSE112680, N = 397)
- Downloads GSE112676_series_matrix.txt.gz and GPL6947.annot.gz from NCBI GEO if missing.
- Isolates confirmed ALS patients in GSE112676 (N = 233, excluding controls).
- Maps Illumina HumanHT-12 V3 probes (GPL6947) to Entrez IDs, Z-score aligns to
  GSE234297's training scale, and predicts ALS-SG vs. ALS-Ox using
  als_ideathon_outputs/als_consensus_classifier_k20.pkl.
- Pools GSE112676 (N = 233) + GSE112680 (N = 164) into a single N = 397 cohort.
- Using censored == 0 as death (event = 1), computes:
    * Pooled ALS-Ox vs. ALS-SG counts and percentages
    * Chi-Square p-value for Bulbar vs. Spinal site_onset
    * Mann-Whitney p-value for age_onset
    * Fisher's exact p-value & Odds Ratio for mortality (censored == 0)
    * Mantel-Haenszel Kaplan-Meier Log-Rank p-value for survival_yr
- Saves als_ideathon_outputs/pooled_n397_survival_km.png and CSV outputs, and
  prints the complete N = 397 summary table.
"""

import gzip
import os
import pickle
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

OUT_DIR = "als_ideathon_outputs"
GZ_TRAIN = "GSE234297_gene_raw_counts.txt.gz"
MODEL_PKL = os.path.join(OUT_DIR, "als_consensus_classifier_k20.pkl")
GSE112680_CSV = os.path.join(OUT_DIR, "gse112680_164_als_clinical_validation.csv")

GSE112676_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE112nnn/"
    "GSE112676/matrix/GSE112676_series_matrix.txt.gz"
)
GPL6947_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/"
    "GPL6947/annot/GPL6947.annot.gz"
)
LOCAL_MATRIX = "GSE112676_series_matrix.txt.gz"
LOCAL_ANNOT = "GPL6947.annot.gz"

os.makedirs(OUT_DIR, exist_ok=True)


def download_if_missing(url: str, dest: str):
    if os.path.exists(dest):
        print(f"[INFO] Found local file: {dest}")
        return
    print(f"[INFO] Downloading {dest} from NCBI GEO...")
    urllib.request.urlretrieve(url, dest)
    size_mb = os.path.getsize(dest) / (1024 * 1024)
    print(f"[INFO] Saved {dest} ({size_mb:.2f} MB)")


def load_probe_map(annot_gz: str) -> dict:
    """Map probe ID -> primary Entrez Gene ID from NCBI platform .annot.gz file."""
    skip = 0
    with gzip.open(annot_gz, "rt", errors="replace") as f:
        for idx, line in enumerate(f):
            if line.startswith("!platform_table_begin"):
                skip = idx + 1
                break
    annot = pd.read_csv(
        annot_gz,
        compression="gzip",
        sep="\t",
        skiprows=skip,
        comment="!",
        low_memory=False,
    )
    gene_id_col = [c for c in annot.columns if "gene id" in c.lower()][0]
    p2e = {}
    for _, row in annot[["ID", gene_id_col]].dropna().iterrows():
        eid = str(row[gene_id_col]).split("///")[0].strip().split(".")[0]
        if eid.isdigit():
            p2e[str(row["ID"]).strip()] = eid
    print(f"[INFO] Loaded {len(p2e)} probe->Entrez mappings from {annot_gz}")
    return p2e


def parse_geo_series_matrix(matrix_gz: str):
    """Parse expression matrix and every !Sample_characteristics_ch1 key-value field."""
    acc_ids, char_rows, data_start = [], [], 0
    with gzip.open(matrix_gz, "rt", errors="replace") as f:
        for idx, line in enumerate(f):
            clean = line.rstrip("\r\n")
            if clean.startswith("!Sample_geo_accession"):
                acc_ids = [x.strip('"') for x in clean.split("\t")[1:]]
            elif clean.startswith("!Sample_characteristics_ch1"):
                char_rows.append([x.strip('"') for x in clean.split("\t")[1:]])
            elif clean.startswith("!series_matrix_table_begin"):
                data_start = idx + 1
                break

    records = []
    for i, gsm in enumerate(acc_ids):
        rec = {"Sample": gsm}
        for row in char_rows:
            if i < len(row) and ":" in row[i]:
                k, v = row[i].split(":", 1)
                rec[k.strip().lower().replace(" ", "_")] = v.strip()
        records.append(rec)
    meta_df = pd.DataFrame(records).set_index("Sample")

    print(f"[INFO] Parsed {matrix_gz} clinical columns:", list(meta_df.columns))

    expr = pd.read_csv(
        matrix_gz,
        compression="gzip",
        sep="\t",
        skiprows=data_start,
        comment="!",
        index_col=0,
    )
    expr.index = expr.index.astype(str).str.strip('"')
    expr.columns = [str(c).strip('"') for c in expr.columns]
    return expr, meta_df


def load_gse234297_train_stats(gene_cols: list):
    """Compute per-gene mean and std on GSE234297 sALS log2(CPM + 1) training scale."""
    with gzip.open(GZ_TRAIN, "rt") as f:
        df = pd.read_csv(f, sep=None, engine="python", index_col=0)
    case_cols = [c for c in df.columns if "case" in c.lower() or "als" in c.lower()]
    df = df[case_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df.index = df.index.astype(str).str.strip()
    cpm = df.div(df.sum(axis=0), axis=1) * 1e6
    log_cpm = np.log2(cpm + 1.0).reindex(gene_cols, fill_value=0.0)
    return log_cpm.mean(axis=1), log_cpm.std(axis=1) + 1e-8


def normalize_site_onset(val) -> str:
    """Normalize site_onset values to Bulbar / Spinal / Unknown."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in {"b", "bulbar"} or s.startswith("bulb"):
        return "Bulbar"
    if s in {"s", "spinal", "limb"} or s.startswith("spin"):
        return "Spinal"
    return np.nan


def kaplan_meier_and_logrank(t1: np.ndarray, e1: np.ndarray, t2: np.ndarray, e2: np.ndarray):
    """Pure NumPy/SciPy Kaplan-Meier estimator + two-sample Mantel-Haenszel log-rank test."""
    def km_curve(times: np.ndarray, events: np.ndarray):
        order = np.argsort(times)
        times, events = times[order], events[order]
        uniq_t = np.unique(times[events == 1])
        surv = 1.0
        xs, ys = [0.0], [1.0]
        for t in uniq_t:
            at_risk = np.sum(times >= t)
            died = np.sum((times == t) & (events == 1))
            if at_risk > 0:
                surv *= (1.0 - died / at_risk)
            xs.extend([t, t])
            ys.extend([ys[-1], surv])
        # Extend flat tail to max censored follow-up time for visual completeness
        max_t = float(np.max(times)) if len(times) > 0 else 0.0
        if max_t > xs[-1]:
            xs.append(max_t)
            ys.append(surv)
        # Median survival (first time S(t) <= 0.5)
        median_surv = np.nan
        for x_val, y_val in zip(xs, ys):
            if y_val <= 0.5:
                median_surv = float(x_val)
                break
        return np.array(xs), np.array(ys), median_surv

    all_events = np.unique(np.concatenate([t1[e1 == 1], t2[e2 == 1]]))
    O1, E1, V = 0.0, 0.0, 0.0
    for t in all_events:
        n1 = np.sum(t1 >= t)
        n2 = np.sum(t2 >= t)
        d1 = np.sum((t1 == t) & (e1 == 1))
        d2 = np.sum((t2 == t) & (e2 == 1))
        n = n1 + n2
        d = d1 + d2
        if n > 1 and d > 0:
            O1 += d1
            E1 += d * (n1 / n)
            V += (n1 * n2 * d * (n - d)) / (n * n * (n - 1))

    chi2_stat = float(((O1 - E1) ** 2) / V) if V > 0 else 0.0
    p_val = float(1.0 - stats.chi2.cdf(chi2_stat, df=1))
    return km_curve(t1, e1), km_curve(t2, e2), chi2_stat, p_val


def main():
    # 1. Download GSE112676 and GPL6947 if needed
    download_if_missing(GSE112676_URL, LOCAL_MATRIX)
    download_if_missing(GPL6947_URL, LOCAL_ANNOT)

    # Load saved consensus 20-gene classifier
    with open(MODEL_PKL, "rb") as f:
        saved = pickle.load(f)
    pipe = saved["pipeline"]
    gene_cols = [str(c) for c in saved["gene_columns"]]
    print(f"[INFO] Loaded model: {MODEL_PKL} ({len(gene_cols)} universe genes)")

    # 2. Parse GSE112676 & isolate confirmed ALS patients (N = 233)
    expr_raw, meta_df = parse_geo_series_matrix(LOCAL_MATRIX)
    diag_col = next(
        (c for c in meta_df.columns if "diag" in c or "disease" in c or "status" in c),
        None,
    )
    if diag_col is None:
        raise ValueError(f"Could not locate diagnosis column in {list(meta_df.columns)}")

    print(f"[INFO] GSE112676 diagnostic breakdown ({diag_col}):")
    print(meta_df[diag_col].value_counts(dropna=False).to_string())

    als_mask = meta_df[diag_col].astype(str).str.strip().str.lower().isin(["als", "case", "sals"])
    als_meta = meta_df.loc[als_mask].copy()
    als_ids = [s for s in als_meta.index if s in expr_raw.columns]
    print(f"[INFO] Isolated {len(als_ids)} confirmed ALS patients in GSE112676 (excluding controls/mimics)")

    # Map probes -> Entrez IDs & Z-score align to GSE234297 training scale
    p2e = load_probe_map(LOCAL_ANNOT)
    expr_als = expr_raw[als_ids].apply(pd.to_numeric, errors="coerce")
    expr_als["Entrez_ID"] = expr_als.index.map(p2e)
    expr_als = expr_als.dropna(subset=["Entrez_ID"]).groupby("Entrez_ID").mean()

    tr_mean, tr_std = load_gse234297_train_stats(gene_cols)
    common = [g for g in gene_cols if g in expr_als.index]
    print(f"[INFO] Matched {len(common)}/{len(gene_cols)} universe genes in GSE112676")

    # Also verify how many of the selected 20 panel genes matched
    if "select" in pipe.named_steps:
        mask = pipe.named_steps["select"].get_support()
        panel_genes = [g for g, keep in zip(gene_cols, mask) if keep]
        panel_matched = sum(1 for g in panel_genes if g in common)
        print(f"[INFO] Matched {panel_matched}/{len(panel_genes)} selected consensus panel genes in GSE112676")

    sub = expr_als.loc[common]
    sub_aligned = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1) + 1e-8, axis=0)
    sub_aligned = sub_aligned.mul(tr_std.loc[common], axis=0).add(tr_mean.loc[common], axis=0)

    X_ext = pd.DataFrame(0.0, index=als_ids, columns=gene_cols)
    for g in common:
        X_ext[g] = sub_aligned.loc[g, als_ids].values

    preds = pipe.predict(X_ext)
    probs = pipe.predict_proba(X_ext)[:, 1]

    als_meta = als_meta.loc[als_ids].copy()
    als_meta["Predicted_Subtype"] = ["ALS-SG" if p == 1 else "ALS-Ox" for p in preds]
    als_meta["Prob_ALS_SG"] = np.round(probs, 4)

    gse112676_out = os.path.join(OUT_DIR, "gse112676_233_als_clinical_validation.csv")
    als_meta.to_csv(gse112676_out)
    print(f"[SAVED] GSE112676 predictions & metadata: {gse112676_out}")

    # 3. Pool GSE112676 (N = 233) + GSE112680 (N = 164) into N = 397
    gse112680 = pd.read_csv(GSE112680_CSV)
    gse112676_df = als_meta.reset_index()

    gse112676_df["Cohort"] = "GSE112676"
    gse112680["Cohort"] = "GSE112680"

    # Resolve any slight column naming differences cleanly if needed
    def standardize_cols(df: pd.DataFrame, cohort_name: str) -> pd.DataFrame:
        out = pd.DataFrame()
        out["Sample"] = df["Sample"].astype(str)
        out["Cohort"] = cohort_name
        sex_col = next((c for c in df.columns if "sex" in c.lower() or "gender" in c.lower()), None)
        site_col = next((c for c in df.columns if "site" in c.lower()), None)
        age_col = next((c for c in df.columns if "age" in c.lower() and "onset" in c.lower()), None)
        surv_col = next((c for c in df.columns if "surv" in c.lower()), None)
        cens_col = next((c for c in df.columns if "censor" in c.lower()), None)
        diag_c = next((c for c in df.columns if "diag" in c.lower()), None)

        out["sex"] = df[sex_col].astype(str) if sex_col else np.nan
        out["diagnosis"] = df[diag_c].astype(str) if diag_c else "ALS"
        out["site_onset"] = df[site_col] if site_col else np.nan
        out["site_onset_std"] = out["site_onset"].apply(normalize_site_onset)
        out["age_onset"] = pd.to_numeric(df[age_col], errors="coerce") if age_col else np.nan
        out["survival_yr"] = pd.to_numeric(df[surv_col], errors="coerce") if surv_col else np.nan
        out["censored"] = pd.to_numeric(df[cens_col], errors="coerce") if cens_col else np.nan
        out["event"] = np.where(out["censored"].notna(), (out["censored"] == 0).astype(int), np.nan)
        out["Predicted_Subtype"] = df["Predicted_Subtype"].astype(str)
        out["Prob_ALS_SG"] = pd.to_numeric(df["Prob_ALS_SG"], errors="coerce")
        return out

    df_76 = standardize_cols(gse112676_df, "GSE112676")
    df_80 = standardize_cols(gse112680, "GSE112680")
    pooled = pd.concat([df_76, df_80], ignore_index=True)

    pooled_csv = os.path.join(OUT_DIR, "pooled_n397_als_clinical_validation.csv")
    pooled.to_csv(pooled_csv, index=False)
    print(f"[SAVED] Pooled N={len(pooled)} clinical table: {pooled_csv}")

    # 4. Statistical analyses (censored == 0 -> event = 1 death)
    n_total = len(pooled)
    ox = pooled[pooled["Predicted_Subtype"] == "ALS-Ox"]
    sg = pooled[pooled["Predicted_Subtype"] == "ALS-SG"]

    n_ox, n_sg = len(ox), len(sg)
    pct_ox, pct_sg = 100.0 * n_ox / n_total, 100.0 * n_sg / n_total

    # Per-cohort subtype split
    ct_cohort = pd.crosstab(pooled["Cohort"], pooled["Predicted_Subtype"])

    # Site of onset: Bulbar vs Spinal (Chi-Square)
    site_valid = pooled.dropna(subset=["site_onset_std"])
    ct_site = pd.crosstab(site_valid["Predicted_Subtype"], site_valid["site_onset_std"])
    ct_site = ct_site.reindex(index=["ALS-Ox", "ALS-SG"], columns=["Bulbar", "Spinal"], fill_value=0)
    chi2_site, p_site, _, _ = stats.chi2_contingency(ct_site)
    ox_bulbar = int(ct_site.loc["ALS-Ox", "Bulbar"])
    ox_spinal = int(ct_site.loc["ALS-Ox", "Spinal"])
    sg_bulbar = int(ct_site.loc["ALS-SG", "Bulbar"])
    sg_spinal = int(ct_site.loc["ALS-SG", "Spinal"])

    # Age at onset (Mann-Whitney U)
    age_ox = ox["age_onset"].dropna()
    age_sg = sg["age_onset"].dropna()
    u_age, p_age = stats.mannwhitneyu(age_ox, age_sg, alternative="two-sided")

    # Mortality (censored == 0 -> event = 1): Fisher's exact test + Odds Ratio
    mort_valid = pooled.dropna(subset=["event"]).copy()
    mort_valid["event"] = mort_valid["event"].astype(int)
    ox_dead = int((mort_valid.loc[mort_valid["Predicted_Subtype"] == "ALS-Ox", "event"] == 1).sum())
    ox_alive = int((mort_valid.loc[mort_valid["Predicted_Subtype"] == "ALS-Ox", "event"] == 0).sum())
    sg_dead = int((mort_valid.loc[mort_valid["Predicted_Subtype"] == "ALS-SG", "event"] == 1).sum())
    sg_alive = int((mort_valid.loc[mort_valid["Predicted_Subtype"] == "ALS-SG", "event"] == 0).sum())
    table_mort = np.array([[ox_dead, ox_alive], [sg_dead, sg_alive]])
    or_mort, p_mort = stats.fisher_exact(table_mort)
    ox_mort_pct = 100.0 * ox_dead / (ox_dead + ox_alive)
    sg_mort_pct = 100.0 * sg_dead / (sg_dead + sg_alive)

    # Survival (Kaplan-Meier + Mantel-Haenszel Log-Rank)
    surv_valid = pooled.dropna(subset=["survival_yr", "event"]).copy()
    surv_valid["event"] = surv_valid["event"].astype(int)
    g_ox_s = surv_valid[surv_valid["Predicted_Subtype"] == "ALS-Ox"]
    g_sg_s = surv_valid[surv_valid["Predicted_Subtype"] == "ALS-SG"]

    (x_ox, y_ox, km_med_ox), (x_sg, y_sg, km_med_sg), chi2_lr, p_lr = kaplan_meier_and_logrank(
        g_ox_s["survival_yr"].values,
        g_ox_s["event"].values,
        g_sg_s["survival_yr"].values,
        g_sg_s["event"].values,
    )

    # Plot Kaplan-Meier survival curve
    plt.figure(figsize=(8, 5.2), dpi=150)
    plt.step(
        x_ox,
        y_ox,
        where="post",
        lw=2.3,
        color="#f59e0b",
        label=f"ALS-Ox (n={len(g_ox_s)}, deaths={ox_dead}, KM med={km_med_ox:.2f} yr)",
    )
    plt.step(
        x_sg,
        y_sg,
        where="post",
        lw=2.3,
        color="#2575fc",
        label=f"ALS-SG (n={len(g_sg_s)}, deaths={sg_dead}, KM med={km_med_sg:.2f} yr)",
    )
    plt.ylim(-0.02, 1.03)
    plt.xlabel("Survival Time (years)", fontsize=11)
    plt.ylabel("Survival Probability", fontsize=11)
    plt.title(
        f"Pooled Confirmed ALS Survival: GSE112676 + GSE112680 (N = {len(surv_valid)})\n"
        f"Mantel-Haenszel Log-Rank p = {p_lr:.4e}",
        fontsize=11.5,
    )
    plt.legend(frameon=True, loc="upper right", fontsize=9.5)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    km_png = os.path.join(OUT_DIR, "pooled_n397_survival_km.png")
    plt.savefig(km_png)
    plt.close()
    print(f"[SAVED] Kaplan-Meier plot: {km_png}")

    # 5. Print & save complete N = 397 summary table
    summary_rows = [
        {
            "Metric": "Cohort Sample Size (N)",
            "ALS-Ox": f"{n_ox} ({pct_ox:.1f}%)",
            "ALS-SG": f"{n_sg} ({pct_sg:.1f}%)",
            "Test": "Descriptive",
            "Statistic": f"Total N = {n_total}",
            "P_value": "",
        },
        {
            "Metric": "  GSE112676 Split",
            "ALS-Ox": f"{int(ct_cohort.loc['GSE112676', 'ALS-Ox'])} ({100*ct_cohort.loc['GSE112676', 'ALS-Ox']/len(df_76):.1f}%)",
            "ALS-SG": f"{int(ct_cohort.loc['GSE112676', 'ALS-SG'])} ({100*ct_cohort.loc['GSE112676', 'ALS-SG']/len(df_76):.1f}%)",
            "Test": "Descriptive",
            "Statistic": f"n = {len(df_76)}",
            "P_value": "",
        },
        {
            "Metric": "  GSE112680 Split",
            "ALS-Ox": f"{int(ct_cohort.loc['GSE112680', 'ALS-Ox'])} ({100*ct_cohort.loc['GSE112680', 'ALS-Ox']/len(df_80):.1f}%)",
            "ALS-SG": f"{int(ct_cohort.loc['GSE112680', 'ALS-SG'])} ({100*ct_cohort.loc['GSE112680', 'ALS-SG']/len(df_80):.1f}%)",
            "Test": "Descriptive",
            "Statistic": f"n = {len(df_80)}",
            "P_value": "",
        },
        {
            "Metric": "Site of Onset: Bulbar vs Spinal",
            "ALS-Ox": f"{ox_bulbar}B / {ox_spinal}S ({100*ox_bulbar/(ox_bulbar+ox_spinal):.1f}% B)",
            "ALS-SG": f"{sg_bulbar}B / {sg_spinal}S ({100*sg_bulbar/(sg_bulbar+sg_spinal):.1f}% B)",
            "Test": "Chi-Square",
            "Statistic": f"chi2 = {chi2_site:.4f}",
            "P_value": f"{p_site:.4e}",
        },
        {
            "Metric": "Age at Onset, median [IQR] (yr)",
            "ALS-Ox": f"{age_ox.median():.2f} [{age_ox.quantile(0.25):.2f}-{age_ox.quantile(0.75):.2f}] (n={len(age_ox)})",
            "ALS-SG": f"{age_sg.median():.2f} [{age_sg.quantile(0.25):.2f}-{age_sg.quantile(0.75):.2f}] (n={len(age_sg)})",
            "Test": "Mann-Whitney U",
            "Statistic": f"U = {u_age:.1f}",
            "P_value": f"{p_age:.4e}",
        },
        {
            "Metric": "Mortality (censored == 0)",
            "ALS-Ox": f"{ox_dead}/{ox_dead+ox_alive} ({ox_mort_pct:.1f}%)",
            "ALS-SG": f"{sg_dead}/{sg_dead+sg_alive} ({sg_mort_pct:.1f}%)",
            "Test": "Fisher's Exact",
            "Statistic": f"OR (Ox vs SG) = {or_mort:.4f}",
            "P_value": f"{p_mort:.4e}",
        },
        {
            "Metric": "Survival Time, KM median (yr)",
            "ALS-Ox": f"{km_med_ox:.2f} (obs med {g_ox_s['survival_yr'].median():.2f})",
            "ALS-SG": f"{km_med_sg:.2f} (obs med {g_sg_s['survival_yr'].median():.2f})",
            "Test": "Mantel-Haenszel Log-Rank",
            "Statistic": f"chi2 = {chi2_lr:.4f}",
            "P_value": f"{p_lr:.4e}",
        },
    ]

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(OUT_DIR, "pooled_n397_summary_stats.csv")
    summary_df.to_csv(summary_csv, index=False)

    print("\n" + "=" * 112)
    print(f"POOLED CONFIRMED ALS CLINICAL VALIDATION SUMMARY (GSE112676 + GSE112680, N = {n_total})")
    print("=" * 112)
    print(summary_df.to_string(index=False))
    print("=" * 112)
    print("\nSite of Onset Contingency Table (Bulbar vs Spinal):")
    print(ct_site.to_string())
    print("\nMortality Contingency Table (censored == 0 -> Dead):")
    print(pd.DataFrame(table_mort, index=["ALS-Ox", "ALS-SG"], columns=["Dead (censored=0)", "Alive/Censored (censored=1)"]).to_string())
    print(f"\n[DONE] Saved summary table to {summary_csv}")


if __name__ == "__main__":
    main()
