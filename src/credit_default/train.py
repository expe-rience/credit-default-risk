"""Training entrypoint: validate -> split -> benchmark -> tune champion -> evaluate -> persist.

Usage:  python -m credit_default.train [--config configs/config.yaml]
Exit code 1 if a quality gate fails (so CI/CD can block the release).
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from credit_default import __version__
from credit_default.config import load_config
from credit_default.data import file_sha256, load_raw, split, validate
from credit_default.evaluate import (
    choose_threshold,
    compute_metrics,
    save_plots,
    slice_metrics,
    write_markdown_report,
)
from credit_default.features import build_preprocessor

log = logging.getLogger("credit_default.train")


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _rf(cfg: dict, **kw) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=cfg["model"]["n_estimators"],
        n_jobs=cfg["model"]["n_jobs"],
        random_state=cfg["random_state"],
        **kw,
    )


def _pipe(cfg: dict, cols: list[str], model, scale: bool = False) -> Pipeline:
    pre = build_preprocessor(cols, cfg["features"]["categorical"], scale_numeric=scale)
    return Pipeline([("preprocess", pre), ("model", model)])


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    seed = cfg["random_state"]
    target = cfg["data"]["target"]

    # 1. Data
    df = load_raw(cfg["data"]["path"])
    validate(df, target, cfg["data"].get("id_column"))
    X_train, X_test, y_train, y_test = split(df, cfg)
    cols = list(X_train.columns)
    log.info(
        "Train %s | test %s | default rate %.2f%%",
        X_train.shape,
        X_test.shape,
        100 * y_train.mean(),
    )

    # 2. Benchmarks (a model is only meaningful relative to something simple)
    candidates: dict[str, Pipeline] = {
        "Dummy (prior)": _pipe(cfg, cols, DummyClassifier(strategy="prior")),
        "Logistic regression": _pipe(
            cfg, cols, LogisticRegression(max_iter=1000, random_state=seed), scale=True
        ),
        "Random Forest (baseline)": _pipe(cfg, cols, _rf(cfg)),
        "Random Forest (balanced)": _pipe(cfg, cols, _rf(cfg, class_weight="balanced")),
    }
    for name, est in candidates.items():
        log.info("Fitting %s", name)
        est.fit(X_train, y_train)

    # 3. Champion: Random Forest tuned over ccp_alpha by CV on TRAIN only
    cv = StratifiedKFold(cfg["tuning"]["cv_folds"], shuffle=True, random_state=seed)
    search = GridSearchCV(
        _pipe(cfg, cols, _rf(cfg)),
        param_grid={"model__ccp_alpha": cfg["tuning"]["ccp_alpha_grid"]},
        scoring=cfg["tuning"]["scoring"],
        cv=cv,
        n_jobs=1,
        return_train_score=True,
    )
    log.info("Tuning ccp_alpha over %s", cfg["tuning"]["ccp_alpha_grid"])
    search.fit(X_train, y_train)
    champion: Pipeline = search.best_estimator_
    alpha = search.best_params_["model__ccp_alpha"]
    candidates[f"Random Forest (pruned, ccp_alpha={alpha:g}) [champion]"] = champion

    # 4. Threshold from out-of-fold train predictions (no test leakage)
    oof = cross_val_predict(champion, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    t_cfg = cfg["threshold"]
    threshold = choose_threshold(y_train, oof, t_cfg["strategy"], t_cfg["beta"], t_cfg["fixed"])
    log.info("Decision threshold: %.2f", threshold)

    # 5. Evaluate everything once on the held-out test set
    rows = []
    for name, est in candidates.items():
        m = compute_metrics(y_test, est.predict_proba(X_test)[:, 1], 0.5)
        rows.append(
            {
                "model": name,
                **{
                    k: m[k]
                    for k in [
                        "roc_auc",
                        "gini",
                        "ks",
                        "pr_auc",
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                    ]
                },
            }
        )
    comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)

    test_prob = champion.predict_proba(X_test)[:, 1]
    m_default = compute_metrics(y_test, test_prob, 0.5)
    m_tuned = compute_metrics(y_test, test_prob, threshold)
    slices = slice_metrics(X_test, y_test, test_prob, cfg["features"]["slice_columns"], threshold)

    importance = pd.DataFrame(
        {
            "feature": champion.named_steps["preprocess"].get_feature_names_out(),
            "importance": champion.named_steps["model"].feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    # 6. Quality gates
    q = cfg["quality_gates"]
    gates = {
        "ROC-AUC": {"required": q["min_roc_auc"], "actual": m_tuned["roc_auc"]},
        "PR-AUC": {"required": q["min_pr_auc"], "actual": m_tuned["pr_auc"]},
    }
    for g in gates.values():
        g["passed"] = bool(g["actual"] >= g["required"])

    # 7. Persist artifacts
    now = datetime.now(UTC)
    commit = _git_commit()
    version = f"{now:%Y%m%d%H%M%S}-{commit}"
    meta = {
        "model_version": version,
        "trained_at_utc": now.isoformat(timespec="seconds"),
        "package_version": __version__,
        "git_commit": commit,
        "data_sha256": file_sha256(cfg["data"]["path"]),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "feature_columns": cols,
        "best_params": {k: float(v) for k, v in search.best_params_.items()},
        "cv_mean_roc_auc": float(search.best_score_),
        "threshold": threshold,
        "metrics_default_threshold": m_default,
        "metrics_tuned_threshold": m_tuned,
        "quality_gates": gates,
        "environment": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "config": cfg,
    }
    art = cfg["artifacts"]
    for p in (art["model_path"], art["metadata_path"]):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": champion,
            "threshold": threshold,
            "feature_columns": cols,
            "model_version": version,
        },
        art["model_path"],
        compress=3,
    )
    Path(art["metadata_path"]).write_text(json.dumps(meta, indent=2, default=str))

    reports = Path(art["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metrics.json").write_text(
        json.dumps(
            {
                "model_version": version,
                "champion": m_tuned,
                "champion_at_0.5": m_default,
                "comparison": comparison.to_dict(orient="records"),
                "slices": json.loads(slices.to_json(orient="records")),
                "quality_gates": gates,
            },
            indent=2,
        )
    )
    comparison.to_csv(reports / "model_comparison.csv", index=False)
    save_plots(y_test, test_prob, threshold, importance, reports)
    write_markdown_report(
        reports / "METRICS.md", meta, comparison, m_default, m_tuned, slices, gates
    )
    log.info("Artifacts written to %s and %s", art["model_path"], reports)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    meta = run(load_config(args.config))
    failed = [n for n, g in meta["quality_gates"].items() if not g["passed"]]
    if failed:
        log.error("Quality gates FAILED: %s", failed)
        return 1
    log.info("All quality gates passed. ROC-AUC=%.4f", meta["metrics_tuned_threshold"]["roc_auc"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
