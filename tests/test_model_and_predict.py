import joblib
import pandas as pd
import pytest

from nids.data import split_xy
from nids.model import build_models
from nids.predict import main as predict_main
from nids.predict import read_connections, score


@pytest.fixture(scope="module")
def bundle(sample_df):
    X, y = split_xy(sample_df)
    numeric = [c for c in X.columns if c not in ("protocol_type", "service", "flag")]
    model = build_models(numeric)["Logistic Regression (baseline)"].fit(X, y)
    return {"model": model, "columns": list(X.columns), "name": "test", "version": "test"}


def test_three_models_are_compared(sample_df):
    X, _ = split_xy(sample_df)
    numeric = [c for c in X.columns if c not in ("protocol_type", "service", "flag")]
    assert len(build_models(numeric)) == 3


def test_unseen_category_value_does_not_crash(bundle, sample_df):
    X, _ = split_xy(sample_df)
    X = X.copy()
    X.loc[X.index[0], "service"] = "a_service_never_seen_in_training"
    probs = bundle["model"].predict_proba(X)[:, 1]
    assert len(probs) == len(X) and ((probs >= 0) & (probs <= 1)).all()


def test_read_connections_accepts_41_or_43_columns(sample_path, tmp_path):
    full = read_connections(sample_path)
    assert full.shape == (40, 41)
    trimmed = pd.read_csv(sample_path, header=None).iloc[:, :41]
    path = tmp_path / "x.txt"
    trimmed.to_csv(path, header=False, index=False)
    assert read_connections(path).shape == (40, 41)


def test_too_few_columns_is_an_error(tmp_path):
    path = tmp_path / "short.txt"
    path.write_text("1,2,3\n")
    with pytest.raises(ValueError, match="at least 41"):
        read_connections(path)


def test_score_returns_probability_and_verdict(bundle, sample_path):
    out = score(bundle, read_connections(sample_path))
    assert list(out.columns) == ["attack_probability", "verdict"]
    assert set(out["verdict"]) <= {"attack", "normal"}


def test_cli_end_to_end(bundle, sample_path, tmp_path, capsys):
    model_path = tmp_path / "m.joblib"
    joblib.dump(bundle, model_path)
    assert predict_main(["--input", str(sample_path), "--model", str(model_path)]) == 0
    assert "flagged as attacks" in capsys.readouterr().out
