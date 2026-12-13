import numpy as np
import pandas as pd

from nids.evaluate import binary_metrics, recall_by_category, recall_seen_vs_unseen, threshold_table


def test_binary_metrics_on_known_values():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.6, 0.4, 0.9])
    m = binary_metrics(y, s, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["false_positive_rate"] == 0.5


def test_lower_threshold_never_lowers_recall():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, 200)
    s = np.clip(y * 0.4 + rng.rand(200) * 0.6, 0, 1)
    rows = threshold_table(y, s, thresholds=(0.7, 0.5, 0.3))
    recalls = [r["recall"] for r in rows]
    assert recalls == sorted(recalls)


def _toy():
    return pd.DataFrame({
        "label": ["normal", "neptune", "satan", "apache2", "guess_passwd"],
        "category": ["normal", "DoS", "Probe", "DoS", "R2L"],
        "is_attack": [0, 1, 1, 1, 1],
    })


def test_recall_by_category_counts_each_family():
    out = recall_by_category(_toy(), np.array([0.1, 0.9, 0.2, 0.8, 0.6]))
    assert out["DoS"] == {"count": 2, "recall": 1.0}
    assert out["Probe"]["recall"] == 0.0
    assert out["U2R"]["count"] == 0


def test_seen_vs_unseen_attack_types():
    test_df = _toy()
    train_df = pd.DataFrame({"label": ["normal", "neptune", "satan", "guess_passwd"]})
    out = recall_seen_vs_unseen(train_df, test_df, np.array([0.1, 0.9, 0.9, 0.2, 0.9]))
    assert out["unseen_labels"] == ["apache2"]
    assert out["unseen_attack_types"] == {"count": 1, "recall": 0.0}
    assert out["seen_attack_types"]["count"] == 3
