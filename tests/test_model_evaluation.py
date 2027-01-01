from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from scripts.evaluate_models import compare_models
from src.modeling.churn import build_churn_models, simple_rule_score
from src.modeling.pipeline import ModelOutputs, train_models_and_score
from src.pipelines.feature_engineering import MODEL_FEATURES
from src.pipelines.ingestion import build_bronze_layer
from src.pipelines.reporting import build_business_outputs
from src.pipelines.transformation import build_silver_layer
from src.runtime.config import PipelineConfig
from tests.test_enterprise_pipeline import build_dataset


@pytest.fixture(scope="module")
def noise_outputs(tmp_path_factory) -> tuple[PipelineConfig, ModelOutputs]:
    """Treina com rotulos sorteados: nao existe padrao real para o modelo aprender."""
    raw = build_dataset(400)
    rng = np.random.default_rng(0)
    raw["Churn"] = rng.permutation(np.where(np.arange(len(raw)) % 4 == 0, "Yes", "No"))
    config = PipelineConfig(
        data_dir=tmp_path_factory.mktemp("noise") / "data",
        seed=42,
        log_level="INFO",
        mlflow_tracking_uri="disabled",
    )
    silver = build_silver_layer(build_bronze_layer(raw))
    return config, train_models_and_score(config, silver)


def test_xgboost_is_the_real_library() -> None:
    models, _ = build_churn_models(seed=42)

    assert isinstance(models["XGBoost"].named_steps["clf"], XGBClassifier)


def test_customer_scores_come_from_models_that_did_not_see_the_customer(noise_outputs) -> None:
    _, outputs = noise_outputs
    scored = outputs.scored_df

    # Com rotulos sorteados, uma nota alta so seria possivel se o modelo tivesse visto a resposta.
    assert roc_auc_score(scored["Churn"], scored["churn_probability"]) < 0.65


def test_model_is_selected_by_cross_validation_on_training_data(noise_outputs) -> None:
    _, outputs = noise_outputs
    comparison = outputs.metrics["model_comparison"]

    best = max(comparison, key=lambda row: row["cv_roc_auc"])
    assert outputs.metrics["selected_churn_model"] == best["model"]
    assert outputs.metrics["churn_roc_auc"] == pytest.approx(best["roc_auc"])


def test_metrics_compare_model_with_simple_rule(noise_outputs) -> None:
    _, outputs = noise_outputs
    rule = outputs.metrics["rule_baseline"]

    assert 0.0 <= rule["roc_auc"] <= 1.0
    assert 0.0 <= rule["precision_top_20pct"] <= 1.0
    assert 0.0 <= outputs.metrics["precision_top_20pct"] <= 1.0


def test_simple_rule_ranks_monthly_contract_and_short_tenure_first() -> None:
    customers = pd.DataFrame(
        {"Contract": ["Two year", "Month-to-month", "Month-to-month"], "tenure": [1, 60, 2]}
    )

    assert simple_rule_score(customers).rank(ascending=False).tolist() == [3.0, 2.0, 1.0]


def test_customer_value_uses_current_monthly_charge(noise_outputs) -> None:
    config, outputs = noise_outputs
    report = build_business_outputs(config, outputs.scored_df, outputs.metrics)
    recommendations = report.recommendations

    assert "next_purchase_prediction" not in recommendations.columns
    expected = np.where(recommendations["MonthlyCharges"] >= 80.0, "high_ltv", "low_ltv")
    assert (recommendations["value_segment"] == expected).all()


def test_drivers_use_complete_feature_names(noise_outputs) -> None:
    _, outputs = noise_outputs

    assert {row["feature"] for row in outputs.metrics["feature_importance"]} <= set(MODEL_FEATURES)


def test_repeated_comparison_includes_rule_and_every_model() -> None:
    table = compare_models(build_dataset(120), repeats=1)

    assert set(table.index) == {"Simple rule", "Logistic Regression", "RandomForest", "XGBoost"}
    assert table.stack().between(0.0, 1.0).all()
