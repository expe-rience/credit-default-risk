"""Write a SYNTHETIC dataset to data/synthetic/ for smoke-testing without real data."""

from pathlib import Path

from credit_default.synthetic import make_synthetic

out = Path("data/synthetic/credit-card-default.csv")
out.parent.mkdir(parents=True, exist_ok=True)
make_synthetic(6000).to_csv(out, index=False)
print(f"Wrote synthetic data to {out} (not real data; do not report its metrics)")
