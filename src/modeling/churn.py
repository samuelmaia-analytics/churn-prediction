from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.pipelines.feature_engineering import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    engineer_features,
)

FEATURES = MODEL_FEATURES
MODEL_DISPLAY_NAMES = {
    "Logistic": "Logistic Regression",
    "RandomForest": "RandomForest",
    "XGBoost": "XGBoost",
}
BUSINESS_FEATURE_NAMES = {
    "Contract": "Contract type",
    "tenure": "Tenure",
    "MonthlyCharges": "Monthly charges",
    "charges_per_tenure": "Charges per tenure",
    "service_count": "Service count",
    "support_services_count": "Support services count",
    "is_month_to_month": "Month-to-month customer",
}
PIPELINE_VISUAL = "Raw -> Bronze -> Silver -> Gold"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_feature_engineering_step() -> FunctionTransformer:
    return FunctionTransformer(engineer_features, validate=False)


def simple_rule_score(df: pd.DataFrame) -> pd.Series:
    """Regra de referencia: contrato mensal primeiro e, em cada grupo, menos tempo de casa."""
    longest_tenure = float(df["tenure"].max()) + 1.0
    return df["Contract"].eq("Month-to-month") * longest_tenure - df["tenure"]


def build_churn_models(seed: int) -> tuple[dict[str, Pipeline], dict[str, str]]:
    models = {
        "Logistic": Pipeline(
            steps=[
                ("features", build_feature_engineering_step()),
                ("prep", build_preprocessor()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1500,
                        random_state=seed,
                        solver="liblinear",
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("features", build_feature_engineering_step()),
                ("prep", build_preprocessor()),
                ("clf", RandomForestClassifier(n_estimators=250, random_state=seed)),
            ]
        ),
        "XGBoost": Pipeline(
            steps=[
                ("features", build_feature_engineering_step()),
                ("prep", build_preprocessor()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=260,
                        max_depth=5,
                        learning_rate=0.06,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }
    aliases = {
        "Logistic": MODEL_DISPLAY_NAMES["Logistic"],
        "RandomForest": MODEL_DISPLAY_NAMES["RandomForest"],
        "XGBoost": MODEL_DISPLAY_NAMES["XGBoost"],
    }

    return models, aliases


def top_feature_drivers(model: Pipeline, top_n: int = 3) -> list[tuple[str, float]]:
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    feature_names = prep.get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        raw_importance = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_importance = np.asarray(np.abs(clf.coef_)).ravel()
    else:
        return []

    feature_scores: dict[str, float] = {}
    for transformed_name, score in zip(feature_names, raw_importance):
        cleaned = transformed_name.split("__", 1)[-1]
        base_feature = max(
            (name for name in FEATURES if cleaned == name or cleaned.startswith(f"{name}_")),
            key=len,
        )
        feature_scores[base_feature] = feature_scores.get(base_feature, 0.0) + float(score)

    ranked = sorted(feature_scores.items(), key=lambda item: item[1], reverse=True)
    return ranked[:top_n]


def month_to_month_risk_ratio(df: pd.DataFrame) -> float:
    month_mask = df["Contract"].eq("Month-to-month")
    other_mask = ~month_mask
    month_rate = float(df.loc[month_mask, "Churn"].mean()) if month_mask.any() else 0.0
    other_rate = float(df.loc[other_mask, "Churn"].mean()) if other_mask.any() else 0.0
    if other_rate <= 0:
        return 0.0
    return month_rate / other_rate
