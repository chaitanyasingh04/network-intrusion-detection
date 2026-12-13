"""Preprocessing and the models that are compared."""
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL


def build_preprocessor(numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), numeric),
    ])


def build_models(numeric: list[str], seed: int = 42) -> dict[str, Pipeline]:
    """Baseline first, then two stronger models."""
    def wrap(estimator):
        return Pipeline([("prep", build_preprocessor(numeric)), ("clf", estimator)])

    return {
        "Logistic Regression (baseline)": wrap(
            LogisticRegression(max_iter=1000, random_state=seed)),
        "Random Forest": wrap(
            RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)),
        "Gradient Boosting": wrap(
            HistGradientBoostingClassifier(random_state=seed)),
    }
