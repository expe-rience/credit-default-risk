"""Metrics, plots and the human-readable report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true, prob) -> float:
    """Kolmogorov-Smirnov: max separation between defaulter / non-defaulter score CDFs."""
    fpr, tpr, _ = roc_curve(y_true, prob)
    return float(np.max(tpr - fpr))


def compute_metrics(y_true, prob, threshold: float = 0.5) -> dict[str, Any]:
    y_true = np.asarray(y_true)
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, prob)
    return {
        "threshold": float(threshold),
        "roc_auc": float(auc),
        "gini": float(2 * auc - 1),  # standard credit-risk ranking metric
        "ks": ks_statistic(y_true, prob),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "brier": float(brier_score_loss(y_true, prob)),
        "log_loss": float(log_loss(y_true, prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y_true)),
        "default_rate": float(y_true.mean()),
    }


def choose_threshold(
    y_true, prob, strategy: str = "fbeta", beta: float = 2.0, fixed: float = 0.5
) -> float:
    """Pick the decision threshold. Must be called on TRAIN (out-of-fold) data only."""
    if strategy == "fixed":
        return float(fixed)
    grid = np.linspace(0.05, 0.95, 91)
    scores = [
        fbeta_score(y_true, (prob >= t).astype(int), beta=beta, zero_division=0) for t in grid
    ]
    return float(grid[int(np.argmax(scores))])


def slice_metrics(
    X: pd.DataFrame, y_true, prob, columns: list[str], threshold: float
) -> pd.DataFrame:
    """Per-group performance: a first-pass fairness / stability check."""
    y_true = pd.Series(np.asarray(y_true), index=X.index)
    prob = pd.Series(np.asarray(prob), index=X.index)
    rows = []
    for col in columns:
        if col not in X.columns:
            continue
        for value, idx in X.groupby(col).groups.items():
            yt, pr = y_true.loc[idx], prob.loc[idx]
            pred = (pr >= threshold).astype(int)
            rows.append(
                {
                    "feature": col,
                    "group": value,
                    "n": len(idx),
                    "default_rate": yt.mean(),
                    "flag_rate": pred.mean(),
                    "recall": recall_score(yt, pred, zero_division=0) if yt.sum() else np.nan,
                    "roc_auc": roc_auc_score(yt, pr) if yt.nunique() == 2 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_plots(y_true, prob, threshold: float, importance: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = (np.asarray(prob) >= threshold).astype(int)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    RocCurveDisplay.from_predictions(y_true, prob, ax=ax, name="Champion")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("ROC curve (test set)")
    _save(fig, out_dir / "roc_curve.png")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    PrecisionRecallDisplay.from_predictions(y_true, prob, ax=ax, name="Champion")
    ax.axhline(np.mean(y_true), color="k", ls="--", lw=1, label="Base rate")
    ax.legend()
    ax.set_title("Precision-recall curve (test set)")
    _save(fig, out_dir / "pr_curve.png")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, pred, ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix @ threshold {threshold:.2f}")
    _save(fig, out_dir / "confusion_matrix.png")

    frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(mean_pred, frac_pos, "o-", label="Champion")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration (test set)")
    ax.legend()
    _save(fig, out_dir / "calibration.png")

    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top["feature"], top["importance"])
    ax.set_title("Top 15 feature importances (impurity-based, exploratory)")
    _save(fig, out_dir / "feature_importance.png")


def _fmt(x: Any) -> str:
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def write_markdown_report(
    path: Path,
    meta: dict[str, Any],
    comparison: pd.DataFrame,
    champion_default: dict,
    champion_tuned: dict,
    slices: pd.DataFrame,
    gates: dict[str, Any],
) -> None:
    cm = champion_tuned["confusion_matrix"]
    lines = [
        "# Model performance report",
        "",
        f"- **Model version:** `{meta['model_version']}`",
        f"- **Trained at (UTC):** {meta['trained_at_utc']}",
        f"- **Git commit:** `{meta['git_commit']}`",
        f"- **Data SHA-256:** `{meta['data_sha256'][:16]}...`",
        f"- **Train / test rows:** {meta['n_train']:,} / {meta['n_test']:,}",
        f"- **Selected `ccp_alpha`:** {meta['best_params'].get('model__ccp_alpha')}",
        f"- **Decision threshold:** {champion_tuned['threshold']:.2f} "
        "(chosen on out-of-fold train predictions)",
        "",
        "## Model comparison (held-out test set, threshold 0.5)",
        "",
        _md_table(comparison),
        "",
        "## Champion: threshold impact",
        "",
        "| Metric | @ 0.50 | @ tuned |",
        "|---|---|---|",
    ]
    for k in ["precision", "recall", "f1", "accuracy"]:
        lines.append(f"| {k} | {champion_default[k]:.4f} | {champion_tuned[k]:.4f} |")
    lines += [
        "",
        f"Ranking quality (threshold-independent): ROC-AUC **{champion_tuned['roc_auc']:.4f}**, "
        f"Gini **{champion_tuned['gini']:.4f}**, KS **{champion_tuned['ks']:.4f}**, "
        f"PR-AUC **{champion_tuned['pr_auc']:.4f}**, Brier **{champion_tuned['brier']:.4f}**.",
        "",
        f"Confusion matrix @ tuned threshold: TN={cm['tn']:,}  FP={cm['fp']:,}  "
        f"FN={cm['fn']:,}  TP={cm['tp']:,}",
        "",
        "![ROC](roc_curve.png) ![PR](pr_curve.png)",
        "![Confusion](confusion_matrix.png) ![Calibration](calibration.png)",
        "",
        "## Quality gates",
        "",
        "| Gate | Required | Actual | Status |",
        "|---|---|---|---|",
    ]
    for name, g in gates.items():
        lines.append(
            f"| {name} | >= {g['required']} | {g['actual']:.4f} | "
            f"{'PASS' if g['passed'] else 'FAIL'} |"
        )
    lines += [
        "",
        "## Slice metrics (fairness / stability check)",
        "",
        _md_table(slices) if len(slices) else "_none_",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])
