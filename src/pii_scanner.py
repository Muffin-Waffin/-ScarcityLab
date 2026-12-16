"""Automatic PII detection and pre-generation redaction/masking utilities."""

import hashlib
import hmac
import os
import re
from typing import Any
import pandas as pd


_EPHEMERAL_HMAC_KEY = os.environ.get("SCARCITYLAB_HMAC_SECRET", "").encode("utf-8") or os.urandom(32)


_NAME_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("email", ("email", "e_mail", "mail")),
    ("phone", ("phone", "mobile", "tel", "contact_no")),
    ("ssn_or_gov_id", ("ssn", "aadhaar", "pan", "passport", "national_id", "tax_id")),
    ("person_name", ("first_name", "last_name", "full_name", "customer_name", "name")),
    ("address", ("address", "street", "zipcode", "zip_code", "postal")),
    ("financial_id", ("card_number", "credit_card", "iban", "account_no", "account_number")),
    ("identifier", ("user_id", "customer_id", "patient_id", "emp_id", "person_id", "person id", "record_id", "uuid")),
]

_VALUE_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")),
    ("phone", re.compile(r"^\+?\d[\d\s\-()]{7,16}\d$")),
    ("ipv4", re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")),
    ("ssn_or_gov_id", re.compile(r"^\d{3}-\d{2}-\d{4}$")),
]


def scan_dataframe_for_pii(
    df: pd.DataFrame,
    target_col: str | None = None,
    sample_size: int = 100,
) -> dict[str, Any]:
    """Scan a DataFrame for potential PII columns using name and value heuristics."""
    flagged: list[dict[str, Any]] = []
    sample = df.head(sample_size)

    for col in df.columns:
        if col == target_col:
            continue
        col_lower = col.strip().lower()
        detected_type = None
        confidence = "medium"

        for pii_type, keywords in _NAME_RULES:
            if any(kw == col_lower or kw in col_lower for kw in keywords):
                detected_type = pii_type
                confidence = "high"
                break

        # Value-level regex check on object/string columns
        match_rate = 0.0
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            vals = sample[col].dropna().astype(str).str.strip()
            if len(vals) > 0:
                for pii_type, pattern in _VALUE_REGEXES:
                    rate = float(vals.apply(lambda v: bool(pattern.match(v))).mean())
                    if rate >= 0.30:
                        detected_type = pii_type
                        confidence = "high"
                        match_rate = rate
                        break

                # High-cardinality string identifier check
                if detected_type is None and len(df) >= 30:
                    unique_ratio = df[col].nunique(dropna=True) / max(1, len(df))
                    if unique_ratio >= 0.95:
                        detected_type = "high_cardinality_id"
                        confidence = "medium"
        elif detected_type is None and len(df) >= 30 and pd.api.types.is_integer_dtype(df[col]):
            unique_ratio = df[col].nunique(dropna=True) / max(1, len(df))
            if unique_ratio >= 0.98 and (
                col_lower == "id"
                or col_lower.endswith("_id")
                or col_lower.endswith(" id")
            ):
                detected_type = "identifier"
                confidence = "high"

        if detected_type is not None:
            flagged.append(
                {
                    "column": col,
                    "pii_type": detected_type,
                    "confidence": confidence,
                    "sample_match_rate": round(match_rate, 3),
                    "recommended_action": "drop" if confidence == "high" else "mask",
                }
            )

    return {
        "pii_detected": len(flagged) > 0,
        "pii_count": len(flagged),
        "flagged_columns": flagged,
    }


def apply_pii_actions(
    df: pd.DataFrame,
    pii_actions: dict[str, str] | None,
    target_col: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Apply 'drop' or 'mask' actions to flagged columns before training generators."""
    if not pii_actions:
        return df.copy(), []

    out = df.copy()
    applied: list[str] = []
    for col, action in pii_actions.items():
        if col == target_col or col not in out.columns:
            continue
        if action == "drop":
            out = out.drop(columns=[col])
            applied.append(f"Dropped PII column '{col}'")
        elif action == "mask":
            out[col] = out[col].astype(str).apply(
                lambda v: "PSEUDO_" + hmac.new(_EPHEMERAL_HMAC_KEY, v.encode("utf-8"), hashlib.sha256).hexdigest()[:10]
            )
            applied.append(f"Pseudonymised column '{col}' (keyed HMAC-SHA256; not anonymous)")
    return out, applied
