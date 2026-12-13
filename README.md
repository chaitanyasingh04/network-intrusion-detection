# Network Intrusion Detection (NSL-KDD)

A machine learning pipeline that flags malicious network connections, evaluated the way a security team would care about: on a held-out test set with **attack types the model never saw in training**.

The headline finding is not a big accuracy number. It is the gap between a model that looks perfect on its own training distribution (F1 0.999) and the same model on the official test set (F1 0.804), and a breakdown of exactly where it fails.

## Results

Trained on `KDDTrain+` (125,973 connections), evaluated once on the official `KDDTest+` (22,544 connections, 57% attacks). The model was selected on a validation split of the training file, not on the test set.

| Model | Precision | Recall | F1 | ROC-AUC | False alarm rate |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.918 | 0.624 | 0.743 | 0.792 | 7.4% |
| Random Forest | 0.969 | 0.633 | 0.766 | 0.960 | 2.7% |
| **Gradient Boosting** (selected) | **0.970** | **0.686** | **0.804** | **0.959** | **2.8%** |

When the selected model raises an alert, it is right 97% of the time. It catches about 69% of attacks.

![ROC curves](reports/roc_curve.png)

### Where it fails, and why

| Attack family | Connections in test set | Detected |
|---|---|---|
| DoS (denial of service) | 7,460 | 87% |
| Probe (reconnaissance) | 2,421 | 81% |
| R2L (remote to local, e.g. password guessing) | 2,885 | **11%** |
| U2R (user to root, privilege escalation) | 67 | **21%** |

![Detection rate by attack family](reports/recall_by_family.png)

The test set contains **17 attack types that never appear in the training file**. Detection of attacks the model had seen is 79%; for the unseen ones it drops to 44%. A random split of the training file hides this completely (3-fold cross-validation F1 is 0.999), which is why a model can look excellent in a notebook and still miss novel attacks in practice.

### What the model looks at

![Permutation importance](reports/feature_importance.png)

Bytes sent from the source (`src_bytes`) dominates, followed by how many connections hit the same service in the last window (`dst_host_srv_count`) and error rates. This matches how floods and scans behave: unusual volume and many failed connections.

### Threshold trade-off (illustrative)

Lowering the alert threshold trades a little precision for recall. Computed on the test set, so treat it as an illustration of the trade-off rather than a tuned operating point; a real deployment would choose the threshold on validation data.

| Threshold | Precision | Recall | F1 | False alarm rate |
|---|---|---|---|---|
| 0.5 | 0.970 | 0.686 | 0.804 | 2.8% |
| 0.3 | 0.970 | 0.702 | 0.814 | 2.9% |
| 0.1 | 0.971 | 0.747 | 0.845 | 3.0% |

Full numbers are in [`reports/metrics.json`](reports/metrics.json).

## How it works

```
connection record (41 fields) -> one-hot (protocol, service, flag) + scaling -> classifier -> attack probability
```

- **Data:** NSL-KDD, a cleaned version of the KDD Cup 99 benchmark with duplicate records removed. 41 features per connection (duration, bytes, flags, error rates, host-level statistics).
- **Target:** attack vs normal (binary). Attack names are also grouped into the four standard families for the per-family analysis.
- **Models:** logistic regression baseline, random forest, gradient boosting, all in one scikit-learn pipeline so preprocessing is identical in training and prediction.
- **No leakage:** the dataset's `difficulty` column (how many classifiers got the record right) is metadata, not a network feature, so it is excluded.
- **Unseen categories:** unknown services or flags at prediction time are ignored by the encoder instead of crashing.

## Quick start

```bash
git clone https://github.com/chaitanyasingh04/network-intrusion-detection.git
cd network-intrusion-detection

python -m venv .venv
.venv\Scripts\activate           # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

python scripts/download_data.py  # fetches NSL-KDD into data/
python -m nids.train             # trains, evaluates, writes models/ and reports/
python -m pytest                 # 14 tests (no dataset needed)
```

Score connections with the trained model (a 40-row sample is included):

```bash
python -m nids.predict --input data/sample/sample_connections.txt
```

```
protocol_type  service flag  src_bytes  dst_bytes  attack_probability verdict
          tcp  private   S0          0          0              1.0000  attack
          udp  private   SF        105        146              0.0000  normal
          ...
11 of 40 connections flagged as attacks
```

Input is the NSL-KDD record format: 41 comma-separated fields per connection, no header. Extra label and difficulty columns are ignored.

## Project layout

```
src/nids/
  data.py       load NSL-KDD, attack-family mapping, feature/target split
  model.py      preprocessing and the three models
  train.py      validation-based selection, test evaluation, plots, saved model
  evaluate.py   metrics, per-family and seen-vs-unseen recall, plots
  predict.py    command-line scoring
scripts/download_data.py   fetch and verify the dataset
tests/                     14 tests
reports/                   metrics.json and figures from the run above
.github/workflows/ci.yml   pytest on Python 3.10 and 3.12
```

## Limitations

- **Old, lab-generated data.** NSL-KDD comes from a 1999 simulated network. Modern traffic is mostly encrypted and looks different, so these numbers say nothing about performance on a real network today. The value here is the method, not the scores.
- **Weak on rare, stealthy attacks.** R2L and U2R look like normal sessions at the connection level, and the model misses most of them. Catching those needs content, host or behavioural data.
- **Alerts are not decisions.** 97% precision at a 2.8% false alarm rate still produces many false alerts at real traffic volumes. This is a triage signal, not an automatic blocker.
- **One split.** Results come from the single official train/test split. A stronger study would repeat this across several datasets such as CIC-IDS2017.

## Ideas for next steps

- Repeat the evaluation on CIC-IDS2017 or UNSW-NB15 to test whether conclusions hold on newer traffic.
- Add an anomaly-detection model (Isolation Forest) trained on normal traffic only, to see if it generalises better to unseen attacks.
- SHAP explanations for individual alerts.
- Serve the model behind a small API.

## Data and license

The code is MIT licensed. NSL-KDD is a public research dataset from the Canadian Institute for Cybersecurity (University of New Brunswick); `data/sample/` contains 40 records from it for demonstration. Download the full files with `scripts/download_data.py`.
