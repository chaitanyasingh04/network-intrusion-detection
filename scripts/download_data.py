"""Download the NSL-KDD train/test files and check them.

    python scripts/download_data.py

NSL-KDD is a public benchmark from the Canadian Institute for Cybersecurity (UNB),
intended for research use. Files are fetched from a public GitHub mirror.
"""
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {"KDDTrain+.txt": 125973, "KDDTest+.txt": 22544}  # expected row counts


def main() -> int:
    out = Path("data")
    out.mkdir(exist_ok=True)
    for name, rows in FILES.items():
        target = out / name
        if not target.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(BASE + name.replace("+", "%2B"), target)
        found = sum(1 for _ in target.open("rb"))
        if found != rows:
            print(f"ERROR: {name} has {found} rows, expected {rows}", file=sys.stderr)
            return 1
        print(f"ok  {name}  {found:,} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
