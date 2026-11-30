"""Download the dataset to data/raw/. Data is never committed to git.

Usage: python scripts/download_data.py [--url URL] [--out data/raw/credit-card-default.csv]
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

import yaml


def main() -> int:
    cfg = yaml.safe_load(Path("configs/config.yaml").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=cfg["data"]["url"])
    ap.add_argument("--out", default=cfg["data"]["path"])
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"{out} already exists, nothing to do.")
        return 0
    try:
        urllib.request.urlretrieve(args.url, out)
    except Exception as exc:  # noqa: BLE001
        print(
            f"Download failed: {exc}\nDownload the CSV manually and save it as {out}.",
            file=sys.stderr,
        )
        return 1
    head = out.read_text(errors="ignore")[:200]
    if "<html" in head.lower():
        out.unlink()
        print(
            "Got an HTML page instead of a CSV (Google Drive quota/confirm page).\n"
            f"Download manually and save as {out}.",
            file=sys.stderr,
        )
        return 1
    print(f"Saved {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
