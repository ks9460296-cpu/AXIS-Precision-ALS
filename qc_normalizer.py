"""
Team AXIS — Zero-Retention In-Memory Gene-ID Normalizer & Tissue QC Guardrail
Handles real-world lab RNA-seq CSV/TSV uploads strictly in ephemeral RAM:
  - Strips whitespace, uppercases identifiers, removes Ensembl .version suffixes
  - Maps core AXIS consensus biomarkers (k=20 consensus + primary top-20) and
    canonical erythroid QC markers offline (zero external API latency)
  - Auto-detects matrix orientation (genes-as-rows vs. samples-as-rows)
  - Collapses duplicate gene symbols by mean and cleans non-numeric columns
  - Auto-detects raw count matrices and applies log2(CPM + 1) normalization
  - Evaluates panel coverage (PASS / WARNING / BLOCKED) and PBMC tissue mismatch
"""

import io
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Verified GRCh38 Ensembl Gene ID -> HGNC Symbol lookup (verified via MyGene.info)
# Covers all 29 unique genes across consensus_biomarker_panel_k20.csv and
# top20_biomarker_panel.csv plus 6 canonical whole-blood erythroid markers.
ENSEMBL_TO_HGNC: Dict[str, str] = {
    # Consensus k=20 panel (all 20 genes)
    "ENSG00000132424": "PNISR",
    "ENSG00000145703": "IQGAP2",
    "ENSG00000122042": "UBL3",
    "ENSG00000158201": "ABHD3",
    "ENSG00000105778": "AVL9",
    "ENSG00000034677": "RNF19A",
    "ENSG00000048828": "FAM120A",
    "ENSG00000205413": "SAMD9",
    "ENSG00000133704": "IPO8",
    "ENSG00000139218": "SCAF11",
    "ENSG00000138032": "PPM1B",
    "ENSG00000112406": "HECA",
    "ENSG00000172845": "SP3",
    "ENSG00000081087": "OSTM1",
    "ENSG00000112308": "C6ORF62",
    "ENSG00000118518": "RNF146",
    "ENSG00000168300": "PCMTD1",
    "ENSG00000140299": "BNIP2",
    "ENSG00000196504": "PRPF40A",
    "ENSG00000197601": "FAR1",
    # Additional primary top-20 RNA-seq panel genes
    "ENSG00000128881": "TTBK2",
    "ENSG00000198642": "KLHL9",
    "ENSG00000118873": "RAB3GAP2",
    "ENSG00000197860": "SGTB",
    "ENSG00000114796": "KLHL24",
    "ENSG00000102081": "FMR1",
    "ENSG00000172086": "KRCC1",
    "ENSG00000162368": "CMPK1",
    "ENSG00000066777": "ARFGEF1",
    # Canonical whole-blood erythroid markers (PBMC / erythrocyte-depletion QC)
    "ENSG00000206172": "HBA1",
    "ENSG00000188536": "HBA2",
    "ENSG00000244734": "HBB",
    "ENSG00000206177": "HBM",
    "ENSG00000158578": "ALAS2",
    "ENSG00000170180": "GYPA",
}

# Verified NCBI Entrez Gene ID -> HGNC Symbol lookup for the same 35 genes
ENTREZ_TO_HGNC: Dict[str, str] = {
    "25957": "PNISR",
    "10788": "IQGAP2",
    "5412": "UBL3",
    "171586": "ABHD3",
    "23080": "AVL9",
    "25897": "RNF19A",
    "23196": "FAM120A",
    "54809": "SAMD9",
    "10526": "IPO8",
    "9169": "SCAF11",
    "5495": "PPM1B",
    "51696": "HECA",
    "6670": "SP3",
    "28962": "OSTM1",
    "81688": "C6ORF62",
    "81847": "RNF146",
    "115294": "PCMTD1",
    "663": "BNIP2",
    "55660": "PRPF40A",
    "84188": "FAR1",
    "146057": "TTBK2",
    "55958": "KLHL9",
    "25782": "RAB3GAP2",
    "54557": "SGTB",
    "54800": "KLHL24",
    "2332": "FMR1",
    "51315": "KRCC1",
    "51727": "CMPK1",
    "10565": "ARFGEF1",
    "3039": "HBA1",
    "3040": "HBA2",
    "3043": "HBB",
    "3042": "HBM",
    "212": "ALAS2",
    "2993": "GYPA",
}

ERYTHROID_MARKERS: Tuple[str, ...] = ("HBA1", "HBA2", "HBB", "HBM", "ALAS2", "GYPA")
_ENSG_VERSION_RE = re.compile(r"^(ENSG\d+)\.\d+$")


def _clean_identifier(raw) -> str:
    """Strip whitespace, uppercase, and remove Ensembl version suffix (e.g. .14)."""
    tok = str(raw).strip().strip('"').strip("'").upper()
    m = _ENSG_VERSION_RE.match(tok)
    if m:
        return m.group(1)
    # Strip trailing .0 from numeric Entrez IDs parsed as floats (e.g. '25957.0')
    if re.match(r"^\d+\.0$", tok):
        return tok[:-2]
    return tok


def _map_identifier(tok: str) -> Tuple[str, str]:
    """Return (mapped_symbol, source_type) where source_type in {'ensembl', 'entrez', 'symbol'}."""
    cleaned = _clean_identifier(tok)
    if cleaned in ENSEMBL_TO_HGNC:
        return ENSEMBL_TO_HGNC[cleaned], "ensembl"
    if cleaned in ENTREZ_TO_HGNC:
        return ENTREZ_TO_HGNC[cleaned], "entrez"
    return cleaned, "symbol"


def read_uploaded_expression_table(uploaded_file) -> pd.DataFrame:
    """
    Read an uploaded CSV/TSV/TXT file strictly in ephemeral RAM (zero disk writes).
    Auto-detects tab vs. comma delimiter from filename extension or header line.
    """
    raw_bytes = uploaded_file.getvalue()
    text = raw_bytes.decode("utf-8", errors="replace")
    first_line = text.splitlines()[0] if text else ""
    filename = str(getattr(uploaded_file, "name", "")).lower()

    if filename.endswith((".tsv", ".txt")) or (first_line.count("\t") > first_line.count(",")):
        sep = "\t"
    else:
        sep = ","

    return pd.read_csv(io.StringIO(text), sep=sep)


def _count_known_hits(labels: Sequence, known_universe: set) -> int:
    hits = 0
    for lbl in labels:
        mapped, _ = _map_identifier(lbl)
        if mapped in known_universe or _clean_identifier(lbl) in known_universe:
            hits += 1
    return hits


def _detect_raw_counts(mat: pd.DataFrame) -> bool:
    """
    Heuristic to distinguish raw integer/expected RNA-seq counts from log-normalized data.
    Returns True when values are non-negative, max > 100, and >= 85% are integer-like.
    """
    vals = mat.values.astype(np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return False
    if np.min(finite) < -1e-6:
        return False
    if float(np.max(finite)) <= 100.0:
        return False
    frac_int_like = float(np.mean(np.isclose(finite, np.rint(finite), atol=1e-2)))
    return frac_int_like >= 0.85


def normalize_expression_matrix(
    df: pd.DataFrame,
    consensus_genes: Sequence[str],
) -> Tuple[pd.DataFrame, dict]:
    """
    Normalize a real-world expression matrix (genes x samples or samples x genes).

    Steps:
      1. Set first column as index if df uses a default RangeIndex and col 0 is ID-like.
      2. Auto-detect orientation (genes-as-rows vs. samples-as-rows) and transpose if needed.
      3. Strip whitespace, uppercase IDs, strip Ensembl .version suffixes, map Ensembl/Entrez -> HGNC.
      4. Coerce values to numeric, drop all-NaN columns/rows, collapse duplicates by mean.
      5. Auto-detect raw count matrices (non-negative integer-like, max > 100) and apply log2(CPM + 1).

    Returns:
        (normalized_df_genes_x_samples, prep_report_dict)
    """
    if df is None or df.empty:
        raise ValueError("Uploaded expression table is empty.")

    work = df.copy()

    # Promote first column to index if caller used default pd.read_csv without index_col=0
    if isinstance(work.index, pd.RangeIndex) and work.shape[1] >= 2:
        first_col_name = str(work.columns[0]).strip().lower()
        first_col_numeric_frac = pd.to_numeric(work.iloc[:, 0], errors="coerce").notna().mean()
        id_like_col = (
            first_col_numeric_frac < 0.8
            or any(k in first_col_name for k in ("gene", "symbol", "entrez", "ensembl", "id", "sample"))
        )
        if id_like_col:
            work = work.set_index(work.columns[0])

    # Build known gene universe for orientation scoring
    consensus_upper = [_clean_identifier(g) for g in consensus_genes]
    known_universe = (
        set(consensus_upper)
        | set(ENSEMBL_TO_HGNC.values())
        | set(ENSEMBL_TO_HGNC.keys())
        | set(ENTREZ_TO_HGNC.keys())
        | set(ERYTHROID_MARKERS)
    )

    row_hits = _count_known_hits(work.index, known_universe)
    col_hits = _count_known_hits(work.columns, known_universe)

    orientation_fixed = False
    if col_hits > row_hits:
        work = work.T
        orientation_fixed = True

    # Clean sample column names and drop metadata / all-NaN columns
    work.columns = [str(c).strip() for c in work.columns]
    raw_n_cols = work.shape[1]
    for col in work.columns:
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work = work.dropna(axis=1, how="all")
    non_numeric_cols_dropped = int(raw_n_cols - work.shape[1])

    if work.shape[1] == 0:
        raise ValueError("No numeric expression columns detected after cleaning.")

    # Clean & map gene IDs
    ensembl_mapped_count = 0
    entrez_mapped_count = 0
    mapped_index: List[str] = []
    for raw_gid in work.index:
        sym, src = _map_identifier(raw_gid)
        if src == "ensembl":
            ensembl_mapped_count += 1
        elif src == "entrez":
            entrez_mapped_count += 1
        mapped_index.append(sym)
    work.index = pd.Index(mapped_index, name="Gene_Symbol")

    # Drop completely NaN gene rows
    work = work.dropna(axis=0, how="all")
    if work.empty:
        raise ValueError("No valid numeric gene rows remained after normalization.")

    # Collapse duplicate gene symbols via mean aggregation
    n_before_dedup = len(work.index)
    work = work.groupby(level=0).mean()
    duplicate_genes_collapsed = int(n_before_dedup - len(work.index))

    # Impute isolated NaNs with gene median (or 0.0)
    missing_values_imputed = int(work.isna().sum().sum())
    if missing_values_imputed > 0:
        row_medians = work.median(axis=1).fillna(0.0)
        work = work.apply(lambda col: col.fillna(row_medians), axis=0)

    # Auto-detect raw counts and apply log2(CPM + 1)
    raw_counts_normalized = _detect_raw_counts(work)
    if raw_counts_normalized:
        lib_sizes = work.sum(axis=0).replace(0.0, 1.0)
        cpm = work.div(lib_sizes, axis=1) * 1e6
        norm_df = np.log2(cpm + 1.0)
        normalization_method = "Auto-applied log2(CPM + 1)"
    else:
        norm_df = work.copy()
        normalization_method = "Pre-normalized (log scale)"

    prep_report = {
        "orientation_fixed": orientation_fixed,
        "ensembl_mapped_count": ensembl_mapped_count,
        "entrez_mapped_count": entrez_mapped_count,
        "duplicate_genes_collapsed": duplicate_genes_collapsed,
        "non_numeric_cols_dropped": non_numeric_cols_dropped,
        "missing_values_imputed": missing_values_imputed,
        "raw_counts_normalized": raw_counts_normalized,
        "normalization_method": normalization_method,
        "n_samples": int(norm_df.shape[1]),
        "n_genes": int(norm_df.shape[0]),
    }
    return norm_df, prep_report


def evaluate_tissue_and_panel_qc(
    norm_df: pd.DataFrame,
    consensus_genes: Sequence[str],
    prep_report: Optional[dict] = None,
) -> dict:
    """
    Evaluate consensus panel gene coverage and erythroid / PBMC tissue integrity.

    Coverage tiers:
      - PASS:    >= 80% matched
      - WARNING: 50% - 79.9% matched
      - BLOCKED: < 50% matched

    Erythroid / PBMC Tissue Guardrail:
      Inspects canonical whole-blood erythroid markers (HBA1, HBA2, HBB, HBM, ALAS2, GYPA).
      Flags WARNING when erythrocyte depletion / PBMC tissue mismatch is suspected
      (analogous to the GSE115259 Italian PBMC stress test).
    """
    target_genes = list(dict.fromkeys(_clean_identifier(g) for g in consensus_genes if str(g).strip()))
    present_set = set(_clean_identifier(g) for g in norm_df.index)

    matched_genes = [g for g in target_genes if g in present_set]
    missing_genes = [g for g in target_genes if g not in present_set]
    matched_count = len(matched_genes)
    total_panel = len(target_genes)
    coverage_pct = (100.0 * matched_count / total_panel) if total_panel > 0 else 0.0

    warnings: List[str] = []

    if coverage_pct >= 80.0:
        coverage_status = "PASS"
    elif coverage_pct >= 50.0:
        coverage_status = "WARNING"
        warnings.append(
            f"Moderate panel coverage ({matched_count}/{total_panel}, {coverage_pct:.1f}%): "
            "missing biomarkers will be imputed from GSE234297 reference medians. Verify gene IDs."
        )
    else:
        coverage_status = "BLOCKED"
        warnings.append(
            f"Insufficient panel coverage ({matched_count}/{total_panel}, {coverage_pct:.1f}% < 50%): "
            "stratification predictions are unreliable and blocked until gene identifiers match."
        )

    # Erythroid / PBMC tissue check
    norm_index_upper = pd.Index([_clean_identifier(g) for g in norm_df.index])
    eryth_found = [m for m in ERYTHROID_MARKERS if m in present_set]
    eryth_median: Optional[float] = None

    if len(eryth_found) == 0:
        if norm_df.shape[0] >= 500:
            tissue_status = "WARNING"
            warnings.append(
                "Erythroid / PBMC Tissue Guardrail: None of the 6 canonical whole-blood erythroid "
                "markers (HBA1, HBA2, HBB, HBM, ALAS2, GYPA) were detected in this transcriptome-wide "
                "matrix. Suspect PBMC or erythrocyte-depleted tissue mismatch (analogous to GSE115259)."
            )
        else:
            tissue_status = "NOT_ASSESSED"
    else:
        eryth_mask = norm_index_upper.isin(eryth_found)
        eryth_vals = norm_df.loc[eryth_mask].values.astype(np.float64)
        all_vals = norm_df.values.astype(np.float64)
        eryth_median = float(np.nanmedian(eryth_vals))
        global_min = float(np.nanmin(all_vals))
        global_p25 = float(np.nanpercentile(all_vals, 25))

        if global_min < -0.5:
            # Centered / Z-scored scale: compare against 25th percentile
            depleted = eryth_median < global_p25
        else:
            # Standard log2(CPM+1) or log-intensity scale
            sample_eryth_med = np.nanmedian(eryth_vals, axis=0)
            low_frac = float(np.mean(sample_eryth_med < 2.0))
            depleted = (eryth_median < 2.0) or (low_frac >= 0.50)

        if depleted:
            tissue_status = "WARNING"
            warnings.append(
                f"Erythroid / PBMC Tissue Guardrail: Low expression of whole-blood erythroid markers "
                f"({', '.join(eryth_found)}; median = {eryth_median:.2f}). Suspect PBMC / "
                "erythrocyte-depleted sample or aggressive globin depletion (analogous to GSE115259)."
            )
        else:
            tissue_status = "PASS"

    qc = {
        "orientation_fixed": False,
        "ensembl_mapped_count": 0,
        "entrez_mapped_count": 0,
        "duplicate_genes_collapsed": 0,
        "non_numeric_cols_dropped": 0,
        "missing_values_imputed": 0,
        "raw_counts_normalized": False,
        "normalization_method": "Not recorded",
        "n_samples": int(norm_df.shape[1]),
        "n_genes": int(norm_df.shape[0]),
    }
    if prep_report:
        qc.update(prep_report)

    qc.update({
        "matched_count": matched_count,
        "total_panel_genes": total_panel,
        "coverage_pct": round(coverage_pct, 1),
        "coverage_status": coverage_status,
        "matched_genes": matched_genes,
        "missing_genes": missing_genes,
        "erythroid_markers_found": eryth_found,
        "erythroid_median_expr": round(eryth_median, 3) if eryth_median is not None else None,
        "tissue_guardrail_status": tissue_status,
        "warnings": warnings,
    })
    return qc
