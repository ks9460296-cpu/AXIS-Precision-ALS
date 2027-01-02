"""
Team AXIS — Production FastAPI REST Backend (Research Use Only)
Programmatic API for whole-blood ALS stratification (frozen k=20 portable JSON weights,
zero pickle drift, pure NumPy inference) and disease-agnostic transcriptomic subtyping.

Completely decoupled from Streamlit imports for lean Docker / CRO deployments.
Interactive OpenAPI / Swagger docs available at /docs.

Strictly Research Use Only (RUO). Not for clinical diagnosis or treatment.
"""

import json
import os
from typing import Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from auth_gate import is_auth_configured, verify_pro_key
from qc_normalizer import evaluate_tissue_and_panel_qc, normalize_expression_matrix
from universal_subtyping import prepare_universal_matrix, run_universal_subtyping

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_JSON_PATH = os.path.join(BASE_DIR, "models", "als_consensus_k20_params.json")
RUO_DISCLAIMER = "Research Use Only (RUO). Not for clinical diagnosis or treatment."
DOI = "10.5281/zenodo.25750263"
AUTHOR = "Keshav Sharma (ORCID: 0009-0009-8578-5444)"

app = FastAPI(
    title="AXIS Precision Bioinformatics API (RUO)",
    version="2.5.0",
    description=(
        "Research Use Only (RUO) whole-blood ALS stratification and disease-agnostic "
        f"transcriptomic subtyping REST API. Zenodo DOI: {DOI}."
    ),
)


def _load_k20_params() -> dict:
    if not os.path.exists(MODEL_JSON_PATH):
        raise RuntimeError(f"Frozen model weights not found at {MODEL_JSON_PATH}")
    with open(MODEL_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


MODEL_PARAMS = _load_k20_params()
FEATURE_NAMES: List[str] = [str(g).strip().upper() for g in MODEL_PARAMS["feature_names"]]
COEF_VEC = np.asarray(MODEL_PARAMS["coef"], dtype=np.float64)
INTERCEPT = float(MODEL_PARAMS["intercept"])
SCALER_MEAN = np.asarray(MODEL_PARAMS["scaler_mean"], dtype=np.float64)
SCALER_SCALE = np.where(
    np.asarray(MODEL_PARAMS["scaler_scale"], dtype=np.float64) < 1e-12,
    1.0,
    np.asarray(MODEL_PARAMS["scaler_scale"], dtype=np.float64),
)


# ---------------------------------------------------------------------------
# Pydantic Request / Response Schemas
# ---------------------------------------------------------------------------


class ALSSampleInput(BaseModel):
    sample_id: str = Field(..., min_length=1, examples=["SAMPLE_001"])
    expression: Dict[str, float] = Field(
        ...,
        description="Mapping of HGNC gene symbols (or Ensembl GRCh38 IDs) to expression values.",
        examples=[{"PNISR": 1.2, "IQGAP2": 0.9, "UBL3": 0.8, "HBA1": 11.4, "HBB": 12.1}],
    )


class ALSPredictRequest(BaseModel):
    samples: List[ALSSampleInput] = Field(..., min_length=1, max_length=1000)
    apply_zscore: bool = Field(
        default=True,
        description=(
            "If true and >= 2 samples are supplied, applies cohort-level gene-wise Z-scoring "
            "before applying the frozen logistic regression weights; for single-sample requests, "
            "standardizes against the frozen training scaler mean/scale."
        ),
    )


class GeneDriver(BaseModel):
    gene: str
    zscore: float
    weight: float
    log_odds_contribution: float
    direction: str


class ALSSamplePrediction(BaseModel):
    sample_id: str
    predicted_subtype: Literal["ALS-Ox", "ALS-SG"]
    prob_als_ox: float
    prob_als_sg: float
    confidence_tier: Literal["High", "Moderate", "Borderline"]
    gene_coverage_pct: float
    top_xai_drivers: List[GeneDriver]


class ALSPredictResponse(BaseModel):
    model: str
    n_samples: int
    gene_coverage_pct: float
    tissue_guardrail_status: str
    qc_warnings: List[str]
    predictions: List[ALSSamplePrediction]
    disclaimer: str


class UniversalSubtypingRequest(BaseModel):
    sample_ids: List[str] = Field(..., min_length=4, description="Column sample identifiers.")
    gene_ids: List[str] = Field(..., min_length=3, description="Row gene identifiers.")
    values: List[List[float]] = Field(
        ...,
        description="2D expression matrix shaped (len(gene_ids), len(sample_ids)).",
    )
    n_hvg: int = Field(default=2000, ge=3, le=10000)
    k_mode: Literal["auto", "manual"] = Field(default="auto")
    fixed_k: int = Field(default=2, ge=2, le=5)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["System"])
def health_check() -> dict:
    """Service health check, RUO scope verification, and active model metadata."""
    return {
        "status": "ok",
        "ruo_only": True,
        "model": "als_consensus_k20",
        "n_features": len(FEATURE_NAMES),
        "doi": DOI,
        "author": AUTHOR,
    }


@app.get("/v1/models/als-k20", tags=["Models"])
def get_als_k20_model() -> dict:
    """Return frozen k=20 consensus biomarker weights and verified external benchmarks."""
    genes_table = [
        {
            "gene": gene,
            "entrez_id": str(MODEL_PARAMS["selected_entrez_ids"][i]),
            "weight": round(float(COEF_VEC[i]), 6),
            "scaler_mean": round(float(SCALER_MEAN[i]), 6),
            "scaler_scale": round(float(SCALER_SCALE[i]), 6),
            "favors": "ALS-SG" if COEF_VEC[i] >= 0 else "ALS-Ox",
        }
        for i, gene in enumerate(FEATURE_NAMES)
    ]
    return {
        "model_name": MODEL_PARAMS.get("model_name", "als_consensus_classifier_k20"),
        "panel_size": len(FEATURE_NAMES),
        "intercept": round(INTERCEPT, 6),
        "classes": {"0": "ALS-Ox", "1": "ALS-SG"},
        "genes": genes_table,
        "benchmarks": {
            "pooled_n": 397,
            "cohorts": {"GSE112676": 233, "GSE112680": 164},
            "site_onset_p": 2.58e-4,
            "site_onset_chi2": 13.36,
            "age_onset_p": 0.891,
            "km_survival_logrank_p": 0.244,
            "cv_roc_auc": 0.9963,
            "cell_adjusted_residual_auc": 0.7945,
        },
        "doi": DOI,
        "disclaimer": RUO_DISCLAIMER,
    }


def _confidence_tier(prob_max: float) -> str:
    if prob_max >= 0.85:
        return "High"
    if prob_max >= 0.65:
        return "Moderate"
    return "Borderline"


def require_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    """Enforce X-API-Key header whenever AXIS_PRO_KEYS or AXIS_PRO_KEY_HASHES is configured."""
    if not is_auth_configured():
        return
    if not verify_pro_key(x_api_key or ""):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing X-API-Key. Supply a valid AXIS Pro access key.",
        )


@app.post(
    "/v1/predict/als",
    response_model=ALSPredictResponse,
    tags=["Inference"],
    dependencies=[Depends(require_api_key)],
)
def predict_als_subtypes(payload: ALSPredictRequest) -> ALSPredictResponse:
    """
    Predict ALS-Ox vs. ALS-SG subtypes with gene-ID normalization, tissue QC guardrail,
    and exact linear log-odds XAI gene drivers using frozen k=20 JSON weights.
    """
    sample_ids = [s.sample_id for s in payload.samples]
    if len(set(sample_ids)) != len(sample_ids):
        raise HTTPException(status_code=422, detail="Duplicate sample_id entries are not permitted.")

    # Build genes x samples DataFrame and run Day 3 offline normalizer + QC guardrail
    raw_df = pd.DataFrame({s.sample_id: s.expression for s in payload.samples}).apply(
        pd.to_numeric, errors="coerce"
    )
    raw_df.index = raw_df.index.astype(str)

    # Explicitly preserve genes x samples orientation (rows = genes, cols = sample_ids)
    # Use normalize_expression_matrix cleanly for Ensembl/HGNC normalization & raw count log2(CPM+1)
    norm_df, norm_info = normalize_expression_matrix(raw_df, consensus_genes=FEATURE_NAMES)
    qc_info = evaluate_tissue_and_panel_qc(norm_df, consensus_genes=FEATURE_NAMES)

    # Align matrix strictly to frozen 20-gene panel order
    aligned = norm_df.reindex(FEATURE_NAMES)
    present_mask = aligned.notna().any(axis=1).to_numpy()
    gene_coverage_pct = round(float(np.mean(present_mask) * 100.0), 2)

    X_raw = aligned.to_numpy(dtype=np.float64, copy=True)  # shape: 20 x n_samples
    n_samples = X_raw.shape[1]

    if payload.apply_zscore and n_samples >= 2:
        # Cross-platform gene-wise Z-scoring across supplied cohort (missing genes stay 0.0 neutral)
        row_mean = np.nanmean(np.where(np.isfinite(X_raw), X_raw, np.nan), axis=1, keepdims=True)
        row_mean = np.nan_to_num(row_mean, nan=0.0)
        filled = np.where(np.isfinite(X_raw), X_raw, row_mean)
        row_std = np.std(filled, axis=1, ddof=0, keepdims=True)
        row_std = np.where(row_std < 1e-12, 1.0, row_std)
        X_z = (filled - row_mean) / row_std
        X_z[~present_mask, :] = 0.0
    elif payload.apply_zscore:
        # Single-sample standardization against frozen training scaler
        filled = np.where(np.isfinite(X_raw), X_raw, SCALER_MEAN.reshape(-1, 1))
        X_z = (filled - SCALER_MEAN.reshape(-1, 1)) / SCALER_SCALE.reshape(-1, 1)
        X_z[~present_mask, :] = 0.0
    else:
        X_z = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

    X_z = np.nan_to_num(X_z, nan=0.0, posinf=0.0, neginf=0.0)

    predictions: List[ALSSamplePrediction] = []
    for j, sid in enumerate(norm_df.columns.astype(str).tolist()):
        z_vec = X_z[:, j]
        contribs = COEF_VEC * z_vec
        logit = float(np.clip(INTERCEPT + np.sum(contribs), -500.0, 500.0))
        prob_sg = float(1.0 / (1.0 + np.exp(-logit)))
        prob_ox = float(1.0 - prob_sg)
        pred_label: Literal["ALS-Ox", "ALS-SG"] = "ALS-SG" if prob_sg >= 0.5 else "ALS-Ox"
        tier = _confidence_tier(max(prob_sg, prob_ox))

        sample_cov = float(np.mean(np.isfinite(X_raw[:, j])) * 100.0)
        order = np.argsort(-np.abs(contribs))[:5]
        drivers = [
            GeneDriver(
                gene=FEATURE_NAMES[idx],
                zscore=round(float(z_vec[idx]), 4),
                weight=round(float(COEF_VEC[idx]), 4),
                log_odds_contribution=round(float(contribs[idx]), 4),
                direction="Toward ALS-SG" if contribs[idx] >= 0 else "Toward ALS-Ox",
            )
            for idx in order
        ]
        predictions.append(
            ALSSamplePrediction(
                sample_id=sid,
                predicted_subtype=pred_label,
                prob_als_ox=round(prob_ox, 4),
                prob_als_sg=round(prob_sg, 4),
                confidence_tier=tier,
                gene_coverage_pct=round(sample_cov, 2),
                top_xai_drivers=drivers,
            )
        )

    warnings = list(qc_info.get("warnings", []))
    if norm_info.get("raw_counts_normalized"):
        warnings.append("Auto-applied log2(CPM + 1) normalization to detected raw count input.")

    return ALSPredictResponse(
        model="als_consensus_k20",
        n_samples=len(predictions),
        gene_coverage_pct=gene_coverage_pct,
        tissue_guardrail_status=str(qc_info.get("tissue_guardrail_status", "UNKNOWN")),
        qc_warnings=warnings,
        predictions=predictions,
        disclaimer=RUO_DISCLAIMER,
    )


@app.post(
    "/v1/subtyping/universal",
    tags=["Universal Subtyping"],
    dependencies=[Depends(require_api_key)],
)
def subtyping_universal(payload: UniversalSubtypingRequest) -> dict:
    """
    Run disease-agnostic transcriptomic subtyping (auto log2(CPM+1), HVG PCA,
    Silhouette-guided K-Means, and Welch/BH marker discovery) without Streamlit.
    """
    n_genes = len(payload.gene_ids)
    n_samples = len(payload.sample_ids)
    if len(payload.values) != n_genes:
        raise HTTPException(
            status_code=422,
            detail=f"Row count mismatch: values has {len(payload.values)} rows, gene_ids has {n_genes}.",
        )
    for r_idx, row in enumerate(payload.values):
        if len(row) != n_samples:
            raise HTTPException(
                status_code=422,
                detail=f"Column count mismatch on row {r_idx}: expected {n_samples}, got {len(row)}.",
            )

    expr_df = pd.DataFrame(
        np.asarray(payload.values, dtype=np.float64),
        index=pd.Index([str(g).strip() for g in payload.gene_ids], name="Gene"),
        columns=pd.Index([str(s).strip() for s in payload.sample_ids]),
    )
    try:
        norm_df, prep_info = prepare_universal_matrix(expr_df, transpose=False)
        res = run_universal_subtyping(
            norm_df,
            n_hvg=payload.n_hvg,
            k_mode=payload.k_mode,
            fixed_k=payload.fixed_k,
            prep_info=prep_info,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    top_markers: Dict[str, List[dict]] = {}
    for cname, mdf in res["markers_by_cluster"].items():
        if mdf is None or mdf.empty:
            top_markers[cname] = []
            continue
        sub = mdf.head(10)[["Gene", "Log2FC", "P-value", "Adj. P-value", "Direction"]]
        top_markers[cname] = [
            {
                "gene": str(r["Gene"]),
                "log2fc": round(float(r["Log2FC"]), 4),
                "p_value": float(r["P-value"]),
                "adj_p_value": float(r["Adj. P-value"]),
                "direction": str(r["Direction"]),
            }
            for _, r in sub.iterrows()
        ]

    assignments = [
        {
            "sample_id": str(r["Sample_ID"]),
            "cluster": str(r["Cluster"]),
            "pc1": round(float(r["PC1"]), 4),
            "pc2": round(float(r["PC2"]), 4),
        }
        for _, r in res["assignments_df"].iterrows()
    ]

    pca_cols = [c for c in res["pca_df"].columns if c.startswith("PC")]
    pca_coords = [
        {
            "sample_id": str(r["Sample_ID"]),
            "cluster": str(r["Cluster"]),
            **{c.lower(): round(float(r[c]), 4) for c in pca_cols},
        }
        for _, r in res["pca_df"].iterrows()
    ]

    return {
        "selected_k": int(res["selected_k"]),
        "best_silhouette": round(float(res["best_silhouette"]), 4),
        "var_explained_pct": [round(float(v) * 100.0, 2) for v in res["var_explained"]],
        "assignments": assignments,
        "pca_coords": pca_coords,
        "top_markers_per_cluster": top_markers,
        "prep_info": prep_info,
        "disclaimer": RUO_DISCLAIMER,
    }
