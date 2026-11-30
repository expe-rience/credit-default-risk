"""Preprocessing. Everything is inside the sklearn Pipeline so train and serving cannot drift."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    feature_columns: list[str], categorical: list[str], scale_numeric: bool = False
) -> ColumnTransformer:
    cat = [c for c in categorical if c in feature_columns]
    num = [c for c in feature_columns if c not in cat]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:  # needed for linear models; trees don't care
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), num),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat,
            ),
        ]
    )
