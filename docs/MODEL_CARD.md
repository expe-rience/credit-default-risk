# Model card: Credit Default Risk (Random Forest)

| | |
|---|---|
| **Task** | Binary classification: probability a card client defaults next month |
| **Model** | scikit-learn `RandomForestClassifier` (200 trees), cost-complexity pruned (`ccp_alpha` chosen by 3-fold stratified CV on ROC-AUC), inside a single `Pipeline` with preprocessing |
| **Output** | `default_probability` in [0, 1] and a boolean flag at a configured decision threshold |
| **Owner** | Ankit Kumar Sharma |
| **Status** | Prototype: not approved for production lending decisions |

## Intended use

Ranking and early-warning of card accounts for collections / limit-management review, with a human in the loop. Intended as a reference implementation of an ML delivery workflow.

**Out of scope:** automated approval/decline of credit, pricing, or any decision with legal effect on an individual, without independent validation, compliance review and monitoring.

## Data

See [DATA.md](DATA.md). 30,000 clients, one Taiwanese issuer, 2005. 70/30 stratified split (21,000 train / 9,000 test), `random_state=101`. The test set is used once, for final evaluation; `ccp_alpha` and the decision threshold are chosen on training data only (CV and out-of-fold predictions).

## Evaluation

Run `make train` to regenerate everything in `reports/` (`METRICS.md`, `metrics.json`, ROC/PR/calibration/confusion plots, per-slice table). The model is compared with a dummy prior, logistic regression, baseline RF and class-weighted RF.

Metrics reported: ROC-AUC, Gini, KS, PR-AUC, Brier, log-loss, precision, recall, F1, confusion matrix. Accuracy is reported but is not a headline metric: always predicting "no default" already gives ~78%.

Exploratory-notebook reference results (test set, threshold 0.5):

| Model | ROC-AUC | PR-AUC | Precision (default) | Recall (default) |
|---|---|---|---|---|
| Baseline RF | 0.7716 | 0.5461 | 0.65 | 0.37 |
| Balanced RF | 0.7720 | 0.5413 | 0.67 | 0.34 |
| **Pruned RF (`ccp_alpha=0.001`)** | **0.7777** | **0.5559** | 0.70 | 0.32 |

## Key limitations and risks

- **Low recall at 0.5.** The model catches about a third of defaulters at the default threshold. The pipeline therefore selects an F-beta (beta=2) threshold on out-of-fold training predictions. The right threshold is a business decision: set it from the cost of a missed default versus a false alarm.
- **Protected attribute.** `SEX` (and `MARRIAGE`, `AGE`) are model inputs for parity with the notebook. In many jurisdictions this is not permitted for credit decisions. Add them to `features.drop` in `configs/config.yaml` and re-run before any real use. Slice metrics by `SEX`, `EDUCATION`, `MARRIAGE` are generated as a first check; they are not a full fairness audit.
- **Data age and geography.** 2005 Taiwan card data. Expect drift in any other market or period; re-train and re-validate on your own portfolio.
- **Calibration.** Forest probabilities are not guaranteed to be calibrated; check `reports/calibration.png` and consider isotonic/Platt calibration if probabilities feed pricing or provisioning.
- **Feature importance** is impurity-based and exploratory, not causal.
- **No monitoring yet.** See the production checklist in the README.
