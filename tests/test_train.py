import json
from pathlib import Path

import numpy as np

from credit_default.evaluate import choose_threshold, compute_metrics, ks_statistic
from credit_default.predict import load_bundle, score_frame
from credit_default.train import run


def test_artifacts_written(trained):
    cfg = trained["cfg"]
    assert Path(cfg["artifacts"]["model_path"]).exists()
    assert Path(cfg["artifacts"]["metadata_path"]).exists()
    reports = Path(cfg["artifacts"]["reports_dir"])
    for name in ["metrics.json", "METRICS.md", "roc_curve.png", "calibration.png"]:
        assert (reports / name).exists(), name


def test_metrics_are_sane(trained):
    m = trained["meta"]["metrics_tuned_threshold"]
    assert 0.6 < m["roc_auc"] <= 1.0  # synthetic data has a strong signal
    assert abs(m["gini"] - (2 * m["roc_auc"] - 1)) < 1e-9
    assert 0 <= m["ks"] <= 1
    cm = m["confusion_matrix"]
    assert sum(cm.values()) == m["n"]


def test_metadata_is_traceable(trained):
    md = json.loads(Path(trained["cfg"]["artifacts"]["metadata_path"]).read_text())
    for key in ["model_version", "git_commit", "data_sha256", "environment", "config"]:
        assert key in md


def test_training_is_reproducible(trained):
    again = run(trained["cfg"])
    a = trained["meta"]["metrics_tuned_threshold"]["roc_auc"]
    b = again["metrics_tuned_threshold"]["roc_auc"]
    assert a == b


def test_scoring_ignores_extra_columns_and_is_valid(trained, synthetic_df):
    bundle = load_bundle(trained["cfg"]["artifacts"]["model_path"])
    out = score_frame(bundle, synthetic_df.head(20))  # still has ID + target columns
    assert len(out) == 20
    assert out["default_probability"].between(0, 1).all()


def test_threshold_is_chosen_without_test_data_and_in_range(trained):
    assert 0.05 <= trained["meta"]["threshold"] <= 0.95


def test_metric_helpers():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    assert ks_statistic(y, p) == 0.5
    assert compute_metrics(y, p, 0.5)["recall"] == 0.5
    assert choose_threshold(y, p, "fixed", fixed=0.3) == 0.3
