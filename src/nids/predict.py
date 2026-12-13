"""Score network connections with the trained model.

    python -m nids.predict --input data/sample/sample_connections.txt

The input uses the NSL-KDD record format: 41 comma-separated fields per connection,
no header (a trailing label and difficulty column, if present, are ignored).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .data import COLUMNS


def load_model(path: str | Path = "models/model.joblib") -> dict:
    return joblib.load(path)


def read_connections(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None)
    if df.shape[1] < 41:
        raise ValueError(f"Expected at least 41 columns, found {df.shape[1]}")
    df = df.iloc[:, :41]
    df.columns = COLUMNS[:41]
    return df


def score(bundle: dict, df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    prob = bundle["model"].predict_proba(df[bundle["columns"]])[:, 1]
    return pd.DataFrame({
        "attack_probability": prob.round(4),
        "verdict": ["attack" if p >= threshold else "normal" for p in prob],
    })


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", default="models/model.joblib")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args(argv)

    bundle = load_model(args.model)
    df = read_connections(args.input)
    out = score(bundle, df, args.threshold)
    view = pd.concat([df[["protocol_type", "service", "flag", "src_bytes", "dst_bytes"]], out], axis=1)
    print(view.to_string(index=False))
    print(f"\n{(out['verdict'] == 'attack').sum()} of {len(out)} connections flagged as attacks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
