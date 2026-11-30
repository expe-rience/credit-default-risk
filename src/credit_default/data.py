"""Data loading, validation and splitting."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

# Other public copies of this dataset (Kaggle / UCI) use different names.
COLUMN_ALIASES = {
    "default payment next month": "defaulted",
    "default.payment.next.month": "defaulted",
    "default_payment_next_month": "defaulted",
    "PAY_1": "PAY_0",
}

# Documented category codes (see docs/DATA.md). Other codes exist in the raw data.
KNOWN_CODES = {"SEX": {1, 2}, "EDUCATION": {1, 2, 3, 4}, "MARRIAGE": {1, 2, 3}}


class DataValidationError(ValueError):
    """Raised when the input data violates the expected schema."""


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` or place the CSV there."
        )
    df = pd.read_csv(path)
    return df.rename(columns=COLUMN_ALIASES)


def validate(df: pd.DataFrame, target: str, id_column: str | None = None) -> list[str]:
    """Hard-fail on schema problems; return a list of non-fatal warnings."""
    errors: list[str] = []
    warnings: list[str] = []

    missing = [c for c in [*FEATURE_COLUMNS, target] if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    if df[target].isna().any():
        errors.append(f"Target '{target}' contains nulls")
    if not set(df[target].dropna().unique()) <= {0, 1}:
        errors.append(f"Target '{target}' must be binary 0/1")
    if df[FEATURE_COLUMNS].isna().any().any():
        warnings.append("Feature nulls present; the pipeline imputes them (median / mode)")
    if id_column and id_column in df.columns and df[id_column].duplicated().any():
        errors.append(f"Duplicate values in '{id_column}'")
    if (df["LIMIT_BAL"] <= 0).any():
        errors.append("LIMIT_BAL must be positive")
    if not df["AGE"].between(18, 110).all():
        errors.append("AGE outside 18-110")
    if len(df) < 100:
        errors.append(f"Too few rows ({len(df)})")

    for col, known in KNOWN_CODES.items():
        unknown = set(df[col].dropna().unique()) - known
        if unknown:
            share = df[col].isin(unknown).mean()
            warnings.append(f"{col}: undocumented codes {sorted(unknown)} ({share:.2%} of rows)")

    if errors:
        raise DataValidationError("; ".join(errors))
    for w in warnings:
        log.warning(w)
    return warnings


def split(df: pd.DataFrame, cfg: dict[str, Any]):
    """Stratified train/test split; ID and target are never features."""
    target = cfg["data"]["target"]
    drop = set(cfg["features"].get("drop", []))
    cols = [c for c in FEATURE_COLUMNS if c not in drop]
    X, y = df[cols], df[target].astype(int)
    return train_test_split(
        X,
        y,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["random_state"],
        stratify=y,
    )
