import pytest

from credit_default.config import load_config
from credit_default.synthetic import make_synthetic
from credit_default.train import run


@pytest.fixture(scope="session")
def synthetic_df():
    return make_synthetic(2500, seed=1)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, synthetic_df):
    """Train a tiny model once per test session on synthetic data."""
    root = tmp_path_factory.mktemp("run")
    csv = root / "data.csv"
    synthetic_df.to_csv(csv, index=False)
    cfg = load_config(
        "configs/config.yaml",
        overrides={
            "data": {"path": str(csv)},
            "model": {"n_estimators": 25, "n_jobs": 1},
            "tuning": {"cv_folds": 2, "ccp_alpha_grid": [0.0, 0.001]},
            "quality_gates": {"min_roc_auc": 0.0, "min_pr_auc": 0.0},
            "artifacts": {
                "model_path": str(root / "m.joblib"),
                "metadata_path": str(root / "m.json"),
                "reports_dir": str(root / "reports"),
            },
        },
    )
    meta = run(cfg)
    return {"cfg": cfg, "meta": meta, "root": root}
