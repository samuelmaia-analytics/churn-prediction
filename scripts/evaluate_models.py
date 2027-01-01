"""Compara os modelos com uma regra simples em clientes fora do treino.

Repete a validacao cruzada (5 partes, 3 vezes). Uso: python -m scripts.evaluate_models
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from src.modeling.churn import build_churn_models, simple_rule_score
from src.pipelines.feature_engineering import BASE_MODEL_FEATURES

RAW_PATH = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
TOP_SHARE = 0.2


def _evaluate(name: str, y_true: np.ndarray, scores: np.ndarray) -> dict[str, float | str]:
    selected = np.argsort(-scores, kind="stable")[: int(len(y_true) * TOP_SHARE)]
    return {
        "model": name,
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision_top_20pct": float(y_true[selected].mean()),
        "recall_top_20pct": float(y_true[selected].sum() / y_true.sum()),
    }


def _evaluate_fold(
    X: pd.DataFrame, y: pd.Series, train: np.ndarray, test: np.ndarray
) -> list[dict[str, float | str]]:
    y_test = y.iloc[test].to_numpy()
    rule = simple_rule_score(X).iloc[test].to_numpy(dtype=float)
    rows = [_evaluate("Simple rule", y_test, rule)]
    models, names = build_churn_models(seed=42)
    for key, model in models.items():
        model.fit(X.iloc[train], y.iloc[train])
        rows.append(_evaluate(names[key], y_test, model.predict_proba(X.iloc[test])[:, 1]))
    return rows


def compare_models(raw: pd.DataFrame, repeats: int = 3) -> pd.DataFrame:
    X = raw[BASE_MODEL_FEATURES].copy()
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce").fillna(0.0)
    y = raw["Churn"].eq("Yes").astype(int)
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=7)
    results = Parallel(n_jobs=2)(
        delayed(_evaluate_fold)(X, y, train, test) for train, test in folds.split(X, y)
    )
    rows = pd.DataFrame([row for fold in results for row in fold])
    return rows.groupby("model").mean().sort_values("roc_auc", ascending=False)


if __name__ == "__main__":
    print(compare_models(pd.read_csv(RAW_PATH)).round(3).to_string())
