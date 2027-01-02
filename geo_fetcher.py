"""
Team AXIS — 1-Click NCBI GEO Accession Fetcher for AXIS Universal
Fetches public GSE series metadata and series_matrix.txt.gz expression matrices over HTTPS
from NCBI GEO with a strict compressed RAM safety cap (default 40 MB) for safe execution
on Streamlit Community Cloud, graceful handling of empty RNA-seq series matrices, and
1-click handoff directly into AXIS Universal (Days 8–13).

Styled to match AXIS's dark navy (#060B16) and electric cyan (#00D4FF) Biotech SaaS theme.
Strictly Research Use Only (RUO) — Clinical-Trial Stratification & Drug Discovery.
"""

import csv
import gzip
import io
import re
from typing import Dict, List, Optional

import pandas as pd
import requests
import streamlit as st

_GSE_RE = re.compile(r"^GSE(\d+)$")
_MATRIX_HREF_RE = re.compile(r'href="([^"]*_series_matrix\.txt\.gz)"', re.IGNORECASE)
_GPL_RE = re.compile(r"(GPL\d+)", re.IGNORECASE)
_GSE_IN_STR_RE = re.compile(r"(GSE\d+)", re.IGNORECASE)

_HEADERS = {"User-Agent": "AXIS-Precision-RUO/1.0 (+https://doi.org/10.5281/zenodo.25750263)"}


def normalize_gse_id(gse_id: str) -> str:
    """Strip, uppercase, and validate an NCBI GEO accession ID (e.g., GSE112680)."""
    norm = str(gse_id or "").strip().upper()
    if not _GSE_RE.match(norm):
        raise ValueError(
            f"Invalid GEO accession ID `{gse_id}`. Expected format `GSE` followed by digits (e.g., `GSE112680`, `GSE4290`)."
        )
    return norm


def build_geo_matrix_dir_url(gse_id: str) -> str:
    """
    Build the NCBI GEO HTTPS matrix directory URL following GEO's nnn-bucket rule.

    Examples:
      GSE112680 -> https://ftp.ncbi.nlm.nih.gov/geo/series/GSE112nnn/GSE112680/matrix/
      GSE4290   -> https://ftp.ncbi.nlm.nih.gov/geo/series/GSE4nnn/GSE4290/matrix/
      GSE99     -> https://ftp.ncbi.nlm.nih.gov/geo/series/GSEnnn/GSE99/matrix/
    """
    norm = normalize_gse_id(gse_id)
    digits = norm[3:]
    prefix = "GSEnnn" if len(digits) <= 3 else f"GSE{digits[:-3]}nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{norm}/matrix/"


@st.cache_data(ttl=3600, show_spinner=False)
def list_geo_series_matrices(gse_id: str, timeout: int = 15) -> List[dict]:
    """
    Fetch the NCBI GEO HTTPS directory listing and return all *_series_matrix.txt.gz files.

    Raises ValueError with a user-friendly message if invalid, not found, or unreachable.
    """
    norm = normalize_gse_id(gse_id)
    dir_url = build_geo_matrix_dir_url(norm)
    try:
        resp = requests.get(dir_url, timeout=timeout, headers=_HEADERS)
        if resp.status_code == 404:
            raise ValueError(f"GEO accession `{norm}` was not found at NCBI GEO (`404 Not Found`).")
        resp.raise_for_status()
        html = resp.text
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Could not reach NCBI GEO for `{norm}` ({type(exc).__name__}: {exc}). Please retry shortly."
        ) from exc

    found = sorted(set(_MATRIX_HREF_RE.findall(html)))
    if not found:
        raise ValueError(
            f"No `*_series_matrix.txt.gz` files were found for `{norm}`. "
            f"Check supplementary files at https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={norm}"
        )

    entries: List[dict] = []
    for raw_href in found:
        fname = raw_href.split("/")[-1]
        m_gpl = _GPL_RE.search(fname)
        platform = m_gpl.group(1).upper() if m_gpl else "Single Platform"
        full_url = raw_href if raw_href.startswith("http") else f"{dir_url}{fname}"
        entries.append(
            {
                "filename": fname,
                "url": full_url,
                "platform": platform,
                "gse_id": norm,
            }
        )
    return entries


def _parse_characteristics_rows(char_rows: List[List[str]], n_samples: int) -> Dict[str, List[str]]:
    """Parse !Sample_characteristics_ch1 TSV rows into tidy key-value columns."""
    parsed_cols: Dict[str, List[str]] = {}
    for row_idx, vals in enumerate(char_rows):
        padded = list(vals) + [""] * max(0, n_samples - len(vals))
        padded = padded[:n_samples]
        non_empty = [v.strip() for v in padded if v and v.strip()]
        if not non_empty:
            continue
        # Detect dominant "key: value" structure
        has_colon = sum(1 for v in non_empty if ":" in v) >= max(1, len(non_empty) // 2)
        if has_colon:
            key_counts: Dict[str, int] = {}
            for v in non_empty:
                if ":" in v:
                    k = v.split(":", 1)[0].strip()
                    if k:
                        key_counts[k] = key_counts.get(k, 0) + 1
            if key_counts:
                col_key = max(key_counts, key=key_counts.get)
                clean_vals = [
                    v.split(":", 1)[1].strip() if ":" in v else v.strip()
                    for v in padded
                ]
            else:
                col_key = f"characteristic_{row_idx + 1}"
                clean_vals = [v.strip() for v in padded]
        else:
            col_key = f"characteristic_{row_idx + 1}"
            clean_vals = [v.strip() for v in padded]

        # Avoid overwriting duplicate characteristic keys
        base_key = col_key
        suffix = 2
        while col_key in parsed_cols:
            col_key = f"{base_key}_{suffix}"
            suffix += 1
        parsed_cols[col_key] = clean_vals
    return parsed_cols


def parse_series_matrix_bytes(gz_bytes: bytes, source_url: str = "") -> dict:
    """
    Decompress and parse a GEO *_series_matrix.txt.gz payload in memory.

    Gracefully handles RNA-seq GEO series whose matrix table is empty (0 rows between
    !series_matrix_table_begin and !series_matrix_table_end).
    """
    try:
        text = gzip.decompress(gz_bytes).decode("utf-8", errors="replace")
    except Exception as exc:
        raise ValueError(f"Failed to decompress GEO series matrix gzip payload: {exc}") from exc

    series_meta: Dict[str, List[str]] = {}
    sample_geo_ids: List[str] = []
    sample_titles: List[str] = []
    sample_organisms: List[str] = []
    sample_char_rows: List[List[str]] = []

    table_lines: List[str] = []
    in_table = False

    for raw_line in text.splitlines():
        line = raw_line.strip("\r\n")
        if not line:
            continue
        if line.startswith("!series_matrix_table_begin"):
            in_table = True
            continue
        if line.startswith("!series_matrix_table_end"):
            in_table = False
            continue
        if in_table:
            table_lines.append(line)
            continue

        if not line.startswith("!"):
            continue
        parts = next(csv.reader([line], delimiter="\t"))
        if not parts:
            continue
        key = parts[0].strip()
        vals = [v.strip() for v in parts[1:]]

        if key in {"!Series_title", "!Series_summary", "!Series_platform_id", "!Series_geo_accession"}:
            series_meta.setdefault(key, []).extend([v for v in vals if v])
        elif key == "!Sample_geo_accession":
            sample_geo_ids = vals
        elif key == "!Sample_title":
            sample_titles = vals
        elif key == "!Sample_organism_ch1":
            sample_organisms.extend([v for v in vals if v])
        elif key == "!Sample_characteristics_ch1":
            sample_char_rows.append(vals)

    gse_list = series_meta.get("!Series_geo_accession", [])
    if gse_list:
        gse_id = gse_list[0].upper()
    else:
        m = _GSE_IN_STR_RE.search(source_url)
        gse_id = m.group(1).upper() if m else "UNKNOWN_GSE"

    title = " | ".join(dict.fromkeys(series_meta.get("!Series_title", []))) or gse_id
    summary = " ".join(dict.fromkeys(series_meta.get("!Series_summary", [])))
    platform_id = ", ".join(dict.fromkeys(series_meta.get("!Series_platform_id", []))) or "Unknown"
    organism = ", ".join(dict.fromkeys(sample_organisms)) or "Unknown"

    n_samples = len(sample_geo_ids)
    meta_dict: Dict[str, List[str]] = {}
    if n_samples > 0:
        meta_dict["Sample_ID"] = sample_geo_ids
        if sample_titles:
            padded_titles = list(sample_titles) + [""] * max(0, n_samples - len(sample_titles))
            meta_dict["Sample_Title"] = padded_titles[:n_samples]
        meta_dict.update(_parse_characteristics_rows(sample_char_rows, n_samples))
    sample_meta_df = pd.DataFrame(meta_dict)

    # Parse expression matrix table between begin/end markers
    expr_df = pd.DataFrame()
    non_blank_table = [ln for ln in table_lines if ln.strip().strip('"')]
    if len(non_blank_table) >= 2:
        try:
            table_buf = io.StringIO("\n".join(non_blank_table))
            raw_tbl = pd.read_csv(table_buf, sep="\t", quotechar='"', low_memory=False)
            if not raw_tbl.empty and raw_tbl.shape[1] >= 2:
                id_col = raw_tbl.columns[0]
                raw_tbl[id_col] = raw_tbl[id_col].astype(str).str.strip().str.strip('"')
                raw_tbl = raw_tbl[~raw_tbl[id_col].isin(["", "nan", "NaN", "None"])]
                raw_tbl = raw_tbl.set_index(id_col)
                raw_tbl.index.name = "Gene"
                raw_tbl.columns = pd.Index([str(c).strip().strip('"') for c in raw_tbl.columns])
                raw_tbl = raw_tbl.apply(pd.to_numeric, errors="coerce")
                raw_tbl = raw_tbl.dropna(axis=0, how="all").dropna(axis=1, how="all")
                if not raw_tbl.empty:
                    expr_df = raw_tbl
        except Exception as exc:
            raise ValueError(f"Could not parse expression table for `{gse_id}`: {exc}") from exc

    matrix_empty = expr_df.empty
    is_probe_ids, probe_fraction = (
        detect_probe_ids(expr_df.index.tolist()) if not matrix_empty else (False, 0.0)
    )
    geo_acc_url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse_id}"
    note = (
        f"This GEO series (`{gse_id}`) has an empty series matrix table (common for RNA-seq cohorts "
        f"where raw/normalized counts are stored as supplementary files). "
        f"Download the count matrix directly from NCBI GEO: {geo_acc_url}"
        if matrix_empty
        else ""
    )

    return {
        "gse_id": gse_id,
        "title": title,
        "summary": summary,
        "platform_id": platform_id,
        "organism": organism,
        "n_samples": int(expr_df.shape[1]) if not matrix_empty else int(len(sample_meta_df)),
        "n_features": int(expr_df.shape[0]) if not matrix_empty else 0,
        "sample_meta_df": sample_meta_df,
        "expr_df": expr_df,
        "matrix_empty": matrix_empty,
        "is_probe_ids": is_probe_ids,
        "probe_fraction": round(probe_fraction, 4),
        "geo_acc_url": geo_acc_url,
        "note": note,
        "source_url": source_url,
    }


def detect_probe_ids(feature_ids: List[str]) -> tuple:
    """
    Detect whether >50% of feature IDs match microarray probe or numeric ID patterns
    (ILMN_, _at, _s_at, _x_at, or purely numeric IDs).
    """
    if not feature_ids:
        return False, 0.0
    sample = [str(f).strip() for f in feature_ids[: min(len(feature_ids), 2000)] if str(f).strip()]
    if not sample:
        return False, 0.0
    probe_re = re.compile(r"^(ILMN_\d+|.*_(?:s_|x_)?at|\d+)$", re.IGNORECASE)
    hits = sum(1 for fid in sample if probe_re.match(fid))
    frac = hits / len(sample)
    return bool(frac > 0.50), float(frac)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_and_parse_series_matrix(matrix_url: str, max_mb: int = 15, timeout: int = 30) -> dict:
    """
    Stream a compressed *_series_matrix.txt.gz over HTTPS with a strict RAM safety cap
    (default 15 MB compressed so Streamlit Community Cloud stays safely under 1 GB RAM).

    Raises ValueError cleanly if compressed size exceeds max_mb or download fails.
    """
    max_bytes = int(max_mb) * 1024 * 1024
    try:
        with requests.get(matrix_url, stream=True, timeout=timeout, headers=_HEADERS) as resp:
            if resp.status_code == 404:
                raise ValueError(f"Series matrix file not found on NCBI GEO (`404`): {matrix_url}")
            resp.raise_for_status()

            content_len = resp.headers.get("Content-Length")
            if content_len and content_len.isdigit() and int(content_len) > max_bytes:
                size_mb = int(content_len) / (1024 * 1024)
                raise ValueError(
                    f"Compressed matrix is {size_mb:.1f} MB, exceeding the {max_mb} MB compressed RAM safety cap "
                    "designed to keep Streamlit Community Cloud safely under 1 GB RAM. "
                    "Please download it locally from NCBI GEO and upload a filtered CSV instead."
                )

            buf = bytearray()
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise ValueError(
                        f"Downloaded payload exceeded the {max_mb} MB compressed RAM safety cap "
                        "(keeping cloud RAM safely under 1 GB). Please download locally from NCBI GEO and upload a filtered CSV instead."
                    )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            f"Failed to download series matrix from NCBI GEO ({type(exc).__name__}: {exc})."
        ) from exc

    return parse_series_matrix_bytes(bytes(buf), source_url=matrix_url)


def render_geo_fetcher_panel() -> None:
    """Render the dark glassmorphism 1-Click NCBI GEO Accession Fetcher inside AXIS Universal."""
    st.markdown(
        """
        <div class="axis-card" style="border-left: 3px solid #00D4FF; margin-bottom: 0.7rem;">
            <h4 style="margin:0; color:#F8FAFC;">🌐 Fetch Public Cohort Directly from NCBI GEO</h4>
            <p style="margin:4px 0 0 0; color:#94A3B8; font-size:0.86rem;">
                Enter any public <code>GSE...</code> accession ID to stream its series metadata and expression matrix
                directly from NCBI GEO HTTPS servers (15 MB compressed RAM safety cap • Zero-Retention • RUO).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "geo_input_gse" not in st.session_state:
        st.session_state["geo_input_gse"] = ""

    # Quick-fill example buttons
    q_label, q1, q2, q3, q_spacer = st.columns([0.9, 0.7, 0.7, 0.8, 2.2])
    with q_label:
        st.caption("Quick examples:")
    with q1:
        if st.button("GSE4290", key="geo_ex_4290", width="stretch"):
            st.session_state["geo_input_gse"] = "GSE4290"
    with q2:
        if st.button("GSE5281", key="geo_ex_5281", width="stretch"):
            st.session_state["geo_input_gse"] = "GSE5281"
    with q3:
        if st.button("GSE112680", key="geo_ex_112680", width="stretch"):
            st.session_state["geo_input_gse"] = "GSE112680"

    in_col, btn_col = st.columns([2.1, 1.1])
    with in_col:
        gse_input = st.text_input(
            "GEO Series Accession ID",
            placeholder="e.g., GSE112680, GSE4290, GSE5281",
            key="geo_input_gse",
            label_visibility="collapsed",
        )
    with btn_col:
        fetch_btn = st.button(
            "🌐 Fetch from NCBI GEO",
            type="primary",
            width="stretch",
            key="geo_fetch_btn",
        )

    if fetch_btn:
        try:
            norm_gse = normalize_gse_id(gse_input)
            with st.spinner(f"Listing NCBI GEO series matrices for `{norm_gse}`..."):
                files = list_geo_series_matrices(norm_gse)
            st.session_state["geo_matrix_files"] = files
            st.session_state["geo_active_gse"] = norm_gse
            # Auto-download immediately when only 1 matrix file exists for true 1-click UX
            if len(files) == 1:
                with st.spinner(f"Streaming `{files[0]['filename']}` from NCBI GEO..."):
                    parsed = fetch_and_parse_series_matrix(files[0]["url"])
                st.session_state["geo_parsed_cohort"] = parsed
            else:
                st.session_state.pop("geo_parsed_cohort", None)
        except ValueError as exc:
            st.warning(str(exc))
            return

    files = st.session_state.get("geo_matrix_files") or []
    if len(files) > 1:
        selected_idx = st.selectbox(
            f"Multiple platforms found for `{st.session_state.get('geo_active_gse', '')}` — choose a GPL matrix:",
            options=list(range(len(files))),
            format_func=lambda i: f"{files[i]['platform']}  —  {files[i]['filename']}",
            key="geo_platform_select",
        )
        if st.button("Download Selected Platform Matrix", key="geo_fetch_selected_btn", type="secondary"):
            try:
                chosen = files[selected_idx]
                with st.spinner(f"Streaming `{chosen['filename']}` from NCBI GEO..."):
                    parsed = fetch_and_parse_series_matrix(chosen["url"])
                st.session_state["geo_parsed_cohort"] = parsed
            except ValueError as exc:
                st.warning(str(exc))
                return

    parsed = st.session_state.get("geo_parsed_cohort")
    if not parsed:
        st.caption("Never auto-fires on page load. Click **🌐 Fetch from NCBI GEO** after entering an accession ID.")
        return

    # Display structured study card & metrics
    st.markdown(f"##### {parsed['gse_id']} — {parsed['title']}")
    if parsed.get("summary"):
        short_sum = parsed["summary"][:360] + ("…" if len(parsed["summary"]) > 360 else "")
        st.caption(short_sum)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Platform (GPL)", str(parsed["platform_id"])[:24])
    m2.metric("Organism", str(parsed["organism"])[:24])
    m3.metric("Samples (N)", f"{parsed['n_samples']:,}")
    m4.metric("Features (P)", f"{parsed['n_features']:,}")

    meta_df: pd.DataFrame = parsed.get("sample_meta_df", pd.DataFrame())
    if not meta_df.empty:
        with st.expander(f"Preview Sample Metadata ({len(meta_df)} samples)", expanded=False):
            st.dataframe(meta_df.head(50), width="stretch", hide_index=True)
            st.download_button(
                "📥 Download Sample Metadata (CSV)",
                data=meta_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{parsed['gse_id']}_sample_metadata.csv",
                mime="text/csv",
                width="stretch",
                key="geo_dl_meta_csv",
            )

    if parsed.get("matrix_empty"):
        st.warning(parsed.get("note", "Series matrix table is empty."))
        st.link_button(
            f"Open {parsed['gse_id']} Supplementary Files on NCBI GEO",
            parsed["geo_acc_url"],
        )
    else:
        if parsed.get("is_probe_ids"):
            pct = float(parsed.get("probe_fraction", 0.0)) * 100.0
            st.warning(
                f"Microarray probe / numeric IDs detected ({pct:.0f}% of features match `ILMN_`, `_at`/`_s_at`/`_x_at`, "
                "or numeric ID patterns). PCA/K-Means subtyping runs normally, while live Enrichr, STRING-db, "
                "and lineage checks work best with HGNC gene symbols."
            )
        if st.button(
            "🚀 Load Matrix into AXIS Universal",
            type="primary",
            width="stretch",
            key="geo_load_into_universal_btn",
        ):
            for _k in (
                "universal_pathways",
                "universal_drugs",
                "universal_ppi",
                "universal_biomarker_panel",
                "universal_confounding",
            ):
                st.session_state.pop(_k, None)
            st.session_state["universal_geo_matrix"] = parsed["expr_df"]
            st.session_state["universal_geo_meta"] = parsed["sample_meta_df"]
            st.session_state["universal_source"] = "geo"
            st.session_state["universal_source_label"] = (
                f"{parsed['gse_id']} ({parsed['platform_id']})"
            )
            st.success(
                f"Loaded `{parsed['gse_id']}` ({parsed['n_features']:,} features × {parsed['n_samples']:,} samples) "
                "into AXIS Universal!"
            )
