# Data

**Source:** UCI *Default of Credit Card Clients* (Yeh & Lien, 2009): 30,000 credit card clients in Taiwan, April-September 2005. Licensed CC BY 4.0. The CSV is **not** committed; run `python scripts/download_data.py`.

**Target:** `defaulted` (1 = defaulted next month). Base rate 22.12% (6,636 / 30,000).

| Column | Meaning |
|---|---|
| `ID` | Client ID (never used as a feature) |
| `LIMIT_BAL` | Credit limit in NT$ (individual + family) |
| `SEX` | 1 = male, 2 = female |
| `EDUCATION` | 1 = graduate school, 2 = university, 3 = high school, 4 = other, 5/6 = unknown |
| `MARRIAGE` | 1 = married, 2 = single, 3 = other |
| `AGE` | Years |
| `PAY_0`, `PAY_2`..`PAY_6` | Repayment status Sep..Apr 2005: -2/-1/0 = on time or no use, 1..9 = months delayed. (`PAY_1` does not exist in the source; the loader maps it to `PAY_0`.) |
| `BILL_AMT1..6` | Bill statement Sep..Apr 2005 |
| `PAY_AMT1..6` | Amount paid Sep..Apr 2005 |

## Known data quality issues (from the EDA notebook)

- Undocumented codes: `EDUCATION` 0 (14 rows), 5 (280), 6 (51); `MARRIAGE` 0 (54 rows). Validation logs a warning; the one-hot encoder handles them.
- `BILL_AMT1..6` are highly correlated (pairwise |r| up to 0.95, VIF up to ~25). Harmless for tree models, but matters if you move to a linear model.
- Heavy right tails in bill and payment amounts (about 8-9% IQR outliers). Kept as-is: they are real customers and trees are robust to them.
- No missing values and no duplicate rows or IDs.

## Validation (`credit_default.data.validate`)

Hard failures: missing columns, non-binary or null target, duplicate IDs, non-positive `LIMIT_BAL`, `AGE` outside 18-110, fewer than 100 rows. Warnings: feature nulls, undocumented category codes.
