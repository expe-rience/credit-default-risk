"""Synthetic data with the same schema as the real dataset.

FOR TESTS AND SMOKE RUNS ONLY. Metrics computed on this data say nothing about the real model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    limit = rng.choice([20000, 50000, 90000, 140000, 240000, 500000], n)
    pay0 = rng.choice([-2, -1, 0, 1, 2, 3], n, p=[0.09, 0.19, 0.49, 0.12, 0.09, 0.02])
    df = pd.DataFrame(
        {
            "ID": np.arange(1, n + 1),
            "LIMIT_BAL": limit,
            "SEX": rng.choice([1, 2], n, p=[0.4, 0.6]),
            "EDUCATION": rng.choice([1, 2, 3, 4], n, p=[0.35, 0.47, 0.16, 0.02]),
            "MARRIAGE": rng.choice([1, 2, 3], n, p=[0.45, 0.53, 0.02]),
            "AGE": rng.integers(21, 70, n),
            "PAY_0": pay0,
        }
    )
    for c in ["PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        noise = rng.integers(-1, 2, n)
        df[c] = np.clip(pay0 + noise, -2, 8)
    base = (limit * rng.uniform(0.05, 0.6, n)).round()
    for i in range(1, 7):
        df[f"BILL_AMT{i}"] = (base * rng.uniform(0.7, 1.3, n)).round()
        df[f"PAY_AMT{i}"] = (base * rng.uniform(0.0, 0.2, n)).round()
    logit = -1.9 + 0.75 * np.clip(pay0, -1, 4) - 0.000002 * limit + rng.normal(0, 0.8, n)
    df["defaulted"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df
