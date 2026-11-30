import pytest

from credit_default.config import load_config
from credit_default.data import DataValidationError, load_raw, split, validate


def test_valid_data_passes(synthetic_df):
    validate(synthetic_df, "defaulted", "ID")


def test_missing_column_fails(synthetic_df):
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate(synthetic_df.drop(columns=["PAY_0"]), "defaulted")


def test_non_binary_target_fails(synthetic_df):
    bad = synthetic_df.copy()
    bad.loc[0, "defaulted"] = 3
    with pytest.raises(DataValidationError, match="binary"):
        validate(bad, "defaulted")


def test_duplicate_ids_fail(synthetic_df):
    bad = synthetic_df.copy()
    bad.loc[1, "ID"] = bad.loc[0, "ID"]
    with pytest.raises(DataValidationError, match="Duplicate"):
        validate(bad, "defaulted", "ID")


def test_aliases_normalised(tmp_path, synthetic_df):
    p = tmp_path / "kaggle.csv"
    synthetic_df.rename(
        columns={"defaulted": "default.payment.next.month", "PAY_0": "PAY_1"}
    ).to_csv(p, index=False)
    df = load_raw(p)
    assert {"defaulted", "PAY_0"} <= set(df.columns)


def test_split_is_stratified_and_excludes_id_and_target(synthetic_df):
    cfg = load_config("configs/config.yaml")
    X_tr, X_te, y_tr, y_te = split(synthetic_df, cfg)
    assert "ID" not in X_tr.columns and "defaulted" not in X_tr.columns
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
    assert len(X_tr) + len(X_te) == len(synthetic_df)


def test_drop_config_removes_features(synthetic_df):
    cfg = load_config("configs/config.yaml", overrides={"features": {"drop": ["SEX"]}})
    X_tr, *_ = split(synthetic_df, cfg)
    assert "SEX" not in X_tr.columns
