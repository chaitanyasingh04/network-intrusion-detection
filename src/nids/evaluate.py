"""Metrics and plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)

PALETTE = {"ink": "#1F3A5F", "alert": "#C2410C", "muted": "#94A3B8"}


def binary_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_score), 4),
        "false_positive_rate": round(fp / (fp + tn), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def recall_by_category(df: pd.DataFrame, y_score, threshold: float = 0.5) -> dict:
    """Share of attacks caught per family (DoS, Probe, R2L, U2R)."""
    pred = np.asarray(y_score) >= threshold
    out = {}
    for cat in ["DoS", "Probe", "R2L", "U2R"]:
        mask = (df["category"] == cat).to_numpy()
        recall = round(float(pred[mask].mean()), 4) if mask.any() else None
        out[cat] = {"count": int(mask.sum()), "recall": recall}
    return out


def recall_seen_vs_unseen(train_df, test_df, y_score, threshold: float = 0.5) -> dict:
    """Recall on attack types that appear in training vs attack types never seen."""
    pred = np.asarray(y_score) >= threshold
    seen_types = set(train_df["label"])
    attack = (test_df["is_attack"] == 1).to_numpy()
    seen = attack & test_df["label"].isin(seen_types).to_numpy()
    unseen = attack & ~test_df["label"].isin(seen_types).to_numpy()
    return {
        "seen_attack_types": {"count": int(seen.sum()), "recall": round(float(pred[seen].mean()), 4)},
        "unseen_attack_types": {"count": int(unseen.sum()), "recall": round(float(pred[unseen].mean()), 4)},
        "unseen_labels": sorted(set(test_df.loc[attack, "label"]) - seen_types),
    }


def threshold_table(y_true, y_score, thresholds=(0.5, 0.4, 0.3, 0.2, 0.1)) -> list[dict]:
    rows = []
    for t in thresholds:
        m = binary_metrics(y_true, y_score, t)
        rows.append({"threshold": t, **{k: m[k] for k in ("precision", "recall", "f1", "false_positive_rate")}})
    return rows


# ------------------------------------------------------------------ plots
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_roc(curves: dict, path: Path):
    fig, ax = plt.subplots(figsize=(5.4, 4.4), dpi=150)
    colors = [PALETTE["muted"], PALETTE["ink"], PALETTE["alert"]]
    for (name, (y, s)), color in zip(curves.items(), colors):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, s):.3f})", color=color, lw=2)
    ax.plot([0, 1], [0, 1], ls="--", color="#CBD5E1", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC on official test set")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_confusion(cm: dict, path: Path, title: str):
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=150)
    ax.imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:,}", ha="center", va="center",
                    color="white" if mat[i, j] > mat.max() / 2 else "#0F172A", fontsize=12)
    ax.set_xticks([0, 1], ["Predicted normal", "Predicted attack"])
    ax.set_yticks([0, 1], ["Actual normal", "Actual attack"])
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_category_recall(by_cat: dict, path: Path):
    cats = list(by_cat)
    vals = [by_cat[c]["recall"] for c in cats]
    labels = [f"{c}\n(n={by_cat[c]['count']:,})" for c in cats]
    fig, ax = plt.subplots(figsize=(5.4, 3.8), dpi=150)
    bars = ax.bar(labels, vals, color=[PALETTE["ink"] if v >= 0.5 else PALETTE["alert"] for v in vals])
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.0%}", ha="center", fontsize=9)
    ax.set(ylim=(0, 1.1), ylabel="Share of attacks detected", title="Detection rate by attack family")
    _style(ax)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_importance(names, values, path: Path):
    order = np.argsort(values)[-12:]
    fig, ax = plt.subplots(figsize=(5.8, 4.2), dpi=150)
    ax.barh([names[i] for i in order], [values[i] for i in order], color=PALETTE["ink"])
    ax.set(xlabel="F1 drop when the feature is shuffled", title="Permutation importance (top 12)")
    _style(ax)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
