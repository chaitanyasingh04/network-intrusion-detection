"""Train, compare and evaluate intrusion-detection models on NSL-KDD.

    python -m nids.train --train data/KDDTrain+.txt --test data/KDDTest+.txt

Protocol
  1. Hold out 20% of the training file as a validation set and use it to pick the model.
  2. Refit every model on the full training file.
  3. Report all models once on the official KDDTest+ file, which the models never saw.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score, train_test_split

from . import __version__
from .data import load_nsl, split_xy
from .evaluate import (
    binary_metrics, plot_category_recall, plot_confusion, plot_importance, plot_roc,
    recall_by_category, recall_seen_vs_unseen, threshold_table,
)
from .model import build_models

warnings.filterwarnings("ignore")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--train", default="data/KDDTrain+.txt")
    ap.add_argument("--test", default="data/KDDTest+.txt")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--reports-dir", default="reports")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    models_dir, reports_dir = Path(args.models_dir), Path(args.reports_dir)
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    train_df, test_df = load_nsl(args.train), load_nsl(args.test)
    X_train, y_train = split_xy(train_df)
    X_test, y_test = split_xy(test_df)
    numeric = [c for c in X_train.columns if c not in ("protocol_type", "service", "flag")]
    models = build_models(numeric, args.seed)

    # 1. model selection on a validation split of the TRAINING file only
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=args.seed)
    val_f1 = {}
    for name, model in models.items():
        m = clone(model).fit(X_fit, y_fit)
        val_f1[name] = round(f1_score(y_val, m.predict(X_val)), 4)
        print(f"validation F1  {name:32} {val_f1[name]:.4f}")
    best_name = max(val_f1, key=val_f1.get)
    print(f"-> selected: {best_name}\n")

    # 2-3. refit on the full training file, evaluate once on the official test file
    results, scores, fitted = {}, {}, {}
    for name, model in models.items():
        t0 = time.time()
        fitted[name] = clone(model).fit(X_train, y_train)
        scores[name] = fitted[name].predict_proba(X_test)[:, 1]
        results[name] = binary_metrics(y_test, scores[name])
        print(f"test  {name:32} F1 {results[name]['f1']:.4f}  precision {results[name]['precision']:.4f}  "
              f"recall {results[name]['recall']:.4f}  ({time.time() - t0:.0f}s)")

    best = fitted[best_name]
    best_scores = scores[best_name]

    # How much easier is the training distribution than the real test set?
    cv = cross_val_score(clone(models[best_name]), X_train, y_train, cv=3, scoring="f1")

    # 4. which features matter (on a test subsample, using the original columns)
    rng = np.random.RandomState(args.seed)
    idx = rng.choice(len(X_test), size=3000, replace=False)
    imp = permutation_importance(best, X_test.iloc[idx], y_test.iloc[idx], scoring="f1",
                                 n_repeats=3, random_state=args.seed, n_jobs=1)
    order = np.argsort(imp.importances_mean)[::-1]
    top_features = [(X_test.columns[i], round(float(imp.importances_mean[i]), 4)) for i in order[:12]]

    by_cat = recall_by_category(test_df, best_scores)
    shift = recall_seen_vs_unseen(train_df, test_df, best_scores)

    metrics = {
        "version": __version__,
        "dataset": "NSL-KDD (KDDTrain+ / KDDTest+)",
        "n_train": len(train_df), "n_test": len(test_df),
        "attack_share_train": round(float(y_train.mean()), 4),
        "attack_share_test": round(float(y_test.mean()), 4),
        "selected_model": best_name,
        "validation_f1": val_f1,
        "test_results": results,
        "cv_f1_on_training_file": {"mean": round(float(cv.mean()), 4), "folds": [round(float(x), 4) for x in cv]},
        "recall_by_attack_family": by_cat,
        "recall_seen_vs_unseen_attack_types": shift,
        "threshold_table_illustrative": threshold_table(y_test, best_scores),
        "top_features": top_features,
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    plot_roc({n: (y_test, s) for n, s in scores.items()}, reports_dir / "roc_curve.png")
    plot_confusion(results[best_name]["confusion_matrix"], reports_dir / "confusion_matrix.png",
                   f"{best_name} on KDDTest+")
    plot_category_recall(by_cat, reports_dir / "recall_by_family.png")
    plot_importance([c for c, _ in top_features][::-1], [v for _, v in top_features][::-1],
                    reports_dir / "feature_importance.png")

    joblib.dump({"model": best, "columns": list(X_train.columns), "name": best_name,
                 "version": __version__}, models_dir / "model.joblib")
    print(f"\ntraining-file CV F1 {cv.mean():.4f} vs official test F1 {results[best_name]['f1']:.4f}")
    print(f"saved model to {models_dir / 'model.joblib'} and reports to {reports_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
