"""Model loading and scoring (shared by the batch CLI and the API)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

log = logging.getLogger(__name__)


def load_bundle(path: str | Path) -> dict[str, Any]:
    """Load the persisted model bundle. Only load files you produced: joblib uses pickle."""
    return joblib.load(path)


def score_frame(bundle: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Score a frame. Extra columns (e.g. ID, target) are ignored; missing ones raise."""
    cols = bundle["feature_columns"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    prob = bundle["pipeline"].predict_proba(df[cols])[:, 1]
    out = pd.DataFrame(
        {
            "default_probability": prob,
            "predicted_default": prob >= bundle["threshold"],
        },
        index=df.index,
    )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Batch-score a CSV.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="models/model.joblib")
    args = ap.parse_args(argv)
    bundle = load_bundle(args.model)
    df = pd.read_csv(args.input)
    scored = score_frame(bundle, df)
    scored.insert(0, "model_version", bundle["model_version"])
    pd.concat([df.reset_index(drop=True), scored.reset_index(drop=True)], axis=1).to_csv(
        args.output, index=False
    )
    print(f"Scored {len(df):,} rows -> {args.output}")


if __name__ == "__main__":
    main()
