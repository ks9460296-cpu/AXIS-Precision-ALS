"""
Team AXIS — Secure AXIS Pro Access-Key Gating Module (SHA-256)
Validates client access keys against SHA-256 hashes (or env-only raw keys) loaded
exclusively from environment variables (AXIS_PRO_KEY_HASHES / AXIS_PRO_KEYS) or
Streamlit secrets (never hardcoded in git), using constant-time hmac.compare_digest.

Provides:
  - Free Explorer tier (public demos uncapped; uploaded cohorts previewed up to 25 samples)
  - AXIS Pro tier (up to 500 samples per cohort with valid AXIS-PRO-... key)
  - CLI key minter: python3 auth_gate.py --generate "LabName"

Strictly Research Use Only (RUO). Completely safe to import without Streamlit (for api.py).
"""

import argparse
import hashlib
import hmac
import os
import secrets
from typing import List, Tuple

import pandas as pd

try:
    import streamlit as st
except ImportError:  # pragma: no cover - optional for headless FastAPI/Docker deployments
    st = None

FREE_SAMPLE_LIMIT = 25
PRO_SAMPLE_LIMIT = 500


def hash_access_key(raw_key: str) -> str:
    """Return lowercase SHA-256 hex digest of a stripped access key."""
    return hashlib.sha256(str(raw_key or "").strip().encode("utf-8")).hexdigest()


def _split_csv_secret(value) -> List[str]:
    if not value:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [tok.strip() for tok in str(value).split(",") if tok.strip()]


def _read_secret_value(name: str):
    """Read secret from environment first, falling back safely to st.secrets."""
    env_val = os.environ.get(name)
    if env_val:
        return env_val
    if st is not None:
        try:
            if name in st.secrets:
                return st.secrets[name]
        except Exception:
            pass
    return None


def _load_allowed_hashes() -> List[str]:
    """Collect all allowed SHA-256 hex digests from env/secrets without exposing raw keys."""
    allowed: List[str] = []
    for h in _split_csv_secret(_read_secret_value("AXIS_PRO_KEY_HASHES")):
        hl = h.lower()
        if len(hl) == 64:
            allowed.append(hl)
    for raw in _split_csv_secret(_read_secret_value("AXIS_PRO_KEYS")):
        allowed.append(hash_access_key(raw))
    return allowed


def is_auth_configured() -> bool:
    """Return True if at least one AXIS Pro key or SHA-256 hash is configured."""
    return len(_load_allowed_hashes()) > 0


def verify_pro_key(raw_key: str) -> bool:
    """
    Verify a client-supplied access key against configured SHA-256 hashes using
    constant-time comparison (hmac.compare_digest). Never leaks timing info.
    """
    candidate = str(raw_key or "").strip()
    if not candidate:
        return False
    allowed = _load_allowed_hashes()
    if not allowed:
        return False
    cand_hash = hash_access_key(candidate)
    matched = False
    for expected in allowed:
        # Evaluate every hash without short-circuiting
        if hmac.compare_digest(cand_hash, expected):
            matched = True
    return matched


def generate_client_key(label: str = "Client") -> dict:
    """Mint a cryptographically random AXIS-PRO-XXXX-XXXX-XXXX key and its SHA-256 hash."""
    raw_hex = secrets.token_hex(6).upper()  # 12 hex chars -> 48 bits entropy
    access_key = f"AXIS-PRO-{raw_hex[0:4]}-{raw_hex[4:8]}-{raw_hex[8:12]}"
    return {
        "label": str(label).strip() or "Client",
        "access_key": access_key,
        "sha256_hash": hash_access_key(access_key),
    }


def apply_sample_tier_limit(
    df: pd.DataFrame,
    is_pro: bool,
    is_demo: bool = False,
) -> Tuple[pd.DataFrame, dict]:
    """
    Apply sample-count tier limits to genes x samples expression matrices.

    Built-in public demos (is_demo=True) are NEVER capped.
    Free Explorer uploads (is_demo=False, is_pro=False) are previewed up to 25 samples.
    AXIS Pro uploads (is_demo=False, is_pro=True) allow up to 500 samples.
    """
    if df is None or df.empty:
        return df, {
            "truncated": False,
            "original_n": 0,
            "shown_n": 0,
            "limit": None if is_demo else (PRO_SAMPLE_LIMIT if is_pro else FREE_SAMPLE_LIMIT),
            "tier": "Demo" if is_demo else ("AXIS Pro" if is_pro else "Free Explorer"),
        }

    original_n = int(df.shape[1])
    if is_demo:
        return df, {
            "truncated": False,
            "original_n": original_n,
            "shown_n": original_n,
            "limit": None,
            "tier": "Demo",
        }

    limit = PRO_SAMPLE_LIMIT if is_pro else FREE_SAMPLE_LIMIT
    if original_n > limit:
        return df.iloc[:, :limit].copy(), {
            "truncated": True,
            "original_n": original_n,
            "shown_n": limit,
            "limit": limit,
            "tier": "AXIS Pro" if is_pro else "Free Explorer",
        }

    return df, {
        "truncated": False,
        "original_n": original_n,
        "shown_n": original_n,
        "limit": limit,
        "tier": "AXIS Pro" if is_pro else "Free Explorer",
    }


def render_tier_limit_banner(tier_info: dict) -> None:
    """Display an amber/cyan upgrade callout when an uploaded cohort exceeds the tier limit."""
    if st is None or not tier_info or not tier_info.get("truncated"):
        return
    orig_n = int(tier_info["original_n"])
    shown_n = int(tier_info["shown_n"])
    tier_name = tier_info.get("tier", "Free Explorer")
    if tier_name == "Free Explorer":
        st.markdown(
            f'<div style="background:rgba(15,35,66,0.82); border:1px solid rgba(0,212,255,0.45); '
            f'border-left:4px solid #F59E0B; border-radius:12px; padding:11px 16px; margin:8px 0 12px 0;">'
            f'<div style="color:#FBBF24; font-weight:700; font-size:0.86rem;">'
            f'⚡ Free Explorer Preview: Showing First {shown_n} of {orig_n} Uploaded Samples'
            f'</div>'
            f'<div style="color:#CBD5E1; font-size:0.81rem; margin-top:3px; line-height:1.42;">'
            f'Built-in public benchmarks remain uncapped. To analyze all <b>{orig_n}</b> samples (up to 500/cohort), '
            f'enter an <b>AXIS Pro Access Key</b> in the sidebar or visit the <b>💼 AXIS Pro &amp; Services</b> tab '
            f'(50% Founding Lab Offer: <b>₹1,999 / $39</b> • Strictly RUO).'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning(
            f"AXIS Pro cohort preview capped at the first **{shown_n}** of **{orig_n}** samples "
            f"(limit: {PRO_SAMPLE_LIMIT} samples/cohort). Contact `ks9460296@gmail.com` for enterprise batch pipelines."
        )


def render_sidebar_pro_gate() -> bool:
    """Render the AXIS Pro Access-Key card in the Streamlit sidebar and return unlock status."""
    if st is None:
        return False

    if "axis_pro_unlocked" not in st.session_state:
        st.session_state["axis_pro_unlocked"] = False

    if st.session_state["axis_pro_unlocked"]:
        st.markdown(
            '<div style="background:linear-gradient(135deg, rgba(0,119,182,0.28) 0%, rgba(10,22,44,0.92) 100%); '
            'border:1px solid #00D4FF; border-radius:12px; padding:10px 12px; margin:8px 0 6px 0; '
            'box-shadow:0 0 14px rgba(0,212,255,0.22);">'
            '<div style="color:#7CE8FF; font-weight:800; font-size:0.78rem; letter-spacing:0.04em;">'
            '⚡ AXIS PRO UNLOCKED'
            '</div>'
            '<div style="color:#E2E8F0; font-size:0.76rem; margin-top:2px;">'
            'Up to 500 Samples / Cohort (RUO)'
            '</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("🔒 Lock / Sign Out", key="axis_pro_signout_btn", width="stretch"):
            st.session_state["axis_pro_unlocked"] = False
            st.rerun()
        return True

    st.markdown(
        '<div style="background:rgba(10,22,44,0.70); border:1px solid rgba(148,163,184,0.28); '
        'border-radius:12px; padding:9px 12px; margin:8px 0 6px 0;">'
        '<div style="color:#E2E8F0; font-weight:700; font-size:0.79rem;">Free Explorer Tier</div>'
        '<div style="color:#94A3B8; font-size:0.74rem; margin-top:2px;">'
        'Demos uncapped • Up to 25 uploaded samples'
        '</div></div>',
        unsafe_allow_html=True,
    )
    with st.expander("🔑 Have an AXIS Pro Access Key?", expanded=False):
        key_in = st.text_input(
            "Access Key",
            type="password",
            placeholder="AXIS-PRO-XXXX-XXXX-XXXX",
            key="axis_pro_key_input",
            label_visibility="collapsed",
        )
        if st.button("Unlock Pro", key="axis_pro_unlock_btn", type="primary", width="stretch"):
            if not is_auth_configured():
                st.warning("No Pro access keys are configured on this server instance yet.")
            elif verify_pro_key(key_in):
                st.session_state["axis_pro_unlocked"] = True
                st.success("AXIS Pro unlocked! Up to 500 samples enabled.")
                st.rerun()
            else:
                st.error("Invalid AXIS Pro access key. Verify and try again.")
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Team AXIS Pro Access-Key Utility (SHA-256)")
    parser.add_argument(
        "--generate",
        type=str,
        metavar="LABEL",
        help='Mint a new AXIS-PRO key and SHA-256 hash for a client (e.g., --generate "AcmeBio")',
    )
    args = parser.parse_args()
    if args.generate:
        minted = generate_client_key(args.generate)
        print(f"Label:       {minted['label']}")
        print(f"Access Key:  {minted['access_key']}   (share privately with client; NEVER commit to git)")
        print(f"SHA-256:     {minted['sha256_hash']}")
        print("\nAdd ONLY the SHA-256 hash to Streamlit Secrets or env var:")
        print(f'  AXIS_PRO_KEY_HASHES="{minted["sha256_hash"]}"')
    else:
        parser.print_help()
