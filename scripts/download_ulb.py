"""Download the ULB credit card fraud dataset (150 MB, real anonymised payments) to data/raw.

The file is not redistributed here. It is fetched from the public copy that TensorFlow's
tutorials use. Licence: Open Database Licence; see docs/dataset_card.md.
"""

import sys
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
ROWS = 284_807


def main() -> None:
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/creditcard.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    urllib.request.urlretrieve(URL, partial)
    with partial.open("rb") as f:
        rows = sum(1 for _ in f) - 1
    if rows != ROWS:
        raise SystemExit(f"expected {ROWS:,} rows, found {rows:,}; the partial file was kept at {partial}")
    partial.rename(target)
    print(f"{rows:,} transactions in {target}")


if __name__ == "__main__":
    main()
