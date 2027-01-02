from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from src.contracts import ArtifactEntry, ArtifactManifest, ExecutiveMetrics
from src.modeling.churn import (
    BUSINESS_FEATURE_NAMES,
    FEATURES,
    MODEL_DISPLAY_NAMES,
    PIPELINE_VISUAL,
    build_churn_models,
    month_to_month_risk_ratio,
    simple_rule_score,
    top_feature_drivers,
)
from src.pipelines.decisioning import DecisionPolicy, decision_threshold, get_policy
from src.pipelines.feature_engineering import BASE_MODEL_FEATURES
from src.pipelines.validation import validate_training_dataframe
from src.runtime.config import PipelineConfig
from src.utils.io import write_json_atomic

logger = logging.getLogger(__name__)

try:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            module=r"mlflow\.gateway\.config",
        )
        warnings.filterwarnings(
            "ignore",
            category=FutureWarning,
            module=r"mlflow\.gateway\.config",
        )
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
except ImportError:  # pragma: no cover
    mlflow = None
    infer_signature = None

# Tipos que os três modelos candidatos gravam. O MLflow recusa qualquer outro.
TRUSTED_MODEL_TYPES = [
    "sklearn.compose._column_transformer._RemainderColsList",
    "sklearn.tree._tree.Tree",
    "src.pipelines.feature_engineering.engineer_features",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]


@dataclass(frozen=True)
class ModelOutputs:
    scored_df: pd.DataFrame
    metrics: dict[str, object]


def _prepare_mlflow_example(df: pd.DataFrame) -> pd.DataFrame:
    example = df.copy()
    integer_columns = example.select_dtypes(include=["int", "int32", "int64"]).columns
    for column in integer_columns:
        example[column] = example[column].astype(float)
    return example


def _precision_at_top(y_true: pd.Series, scores: pd.Series, share: float = 0.2) -> float:
    """Parcela de churn real entre os clientes de maior nota."""
    size = max(1, int(len(y_true) * share))
    ranking = np.argsort(-np.asarray(scores, dtype=float), kind="stable")[:size]
    return float(np.asarray(y_true)[ranking].mean())


def _risk_profile_summary(scored_df: pd.DataFrame, top_n: int = 3) -> list[dict[str, object]]:
    grouped = (
        scored_df.groupby(["Contract", "InternetService"], dropna=False)
        .agg(
            customers=("customerID", "count"),
            avg_churn_probability=("churn_probability", "mean"),
            churn_rate=("Churn", "mean"),
            avg_monthly_charges=("MonthlyCharges", "mean"),
        )
        .reset_index()
        .sort_values("avg_churn_probability", ascending=False)
        .head(top_n)
    )
    return [
        {
            "contract": str(row["Contract"]),
            "internet_service": str(row["InternetService"]),
            "customers": int(row["customers"]),
            "avg_churn_probability": float(row["avg_churn_probability"]),
            "churn_rate": float(row["churn_rate"]),
            "avg_monthly_charges": float(row["avg_monthly_charges"]),
        }
        for _, row in grouped.iterrows()
    ]


def _build_metrics_payload(
    y_test: pd.Series,
    churn_pred: pd.Series,
    churn_prob: pd.Series,
    rule_score: pd.Series,
    comparison_rows: list[dict[str, float | str]],
    top_drivers: list[tuple[str, float]],
    selected_model_name: str,
    risk_ratio: float,
    decision_threshold: float,
    policy: DecisionPolicy,
    scored_df: pd.DataFrame,
) -> dict[str, object]:
    sorted_comparison = sorted(
        comparison_rows, key=lambda row: float(row["cv_roc_auc"]), reverse=True
    )
    baseline_auc = float(
        next(
            row["roc_auc"]
            for row in sorted_comparison
            if row["model"] == MODEL_DISPLAY_NAMES["Logistic"]
        )
    )
    precision = float(precision_score(y_test, churn_pred, zero_division=0))
    recall = float(recall_score(y_test, churn_pred, zero_division=0))
    f1 = float(f1_score(y_test, churn_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, churn_prob))
    tn, fp, fn, tp = confusion_matrix(y_test, churn_pred).ravel()

    metrics = ExecutiveMetrics(
        churn_precision=precision,
        churn_recall=recall,
        churn_f1=f1,
        churn_roc_auc=roc_auc,
        precision_top_20pct=_precision_at_top(y_test, churn_prob),
        baseline_model={"name": MODEL_DISPLAY_NAMES["Logistic"], "roc_auc": baseline_auc},
        rule_baseline={
            "name": "Month-to-month contract, shortest tenure first",
            "roc_auc": float(roc_auc_score(y_test, rule_score)),
            "precision_top_20pct": _precision_at_top(y_test, rule_score),
        },
        model_comparison=[
            {
                "model": str(row["model"]),
                "cv_roc_auc": float(row["cv_roc_auc"]),
                "roc_auc": float(row["roc_auc"]),
            }
            for row in sorted_comparison
        ],
        selected_churn_model=selected_model_name,
        feature_importance=[
            {"feature": feature, "importance": float(importance)}
            for feature, importance in top_drivers
        ],
        top_drivers_of_churn=[
            BUSINESS_FEATURE_NAMES.get(feature, feature) for feature, _ in top_drivers
        ],
        key_insights=[
            f"Customers with month-to-month contracts show {risk_ratio:.1f}x higher churn risk."
        ],
        confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        decision_threshold=decision_threshold,
        decision_policy={
            "name": policy.name,
            "fp_cost": policy.fp_cost,
            "fn_cost": policy.fn_cost,
            "description": policy.description,
        },
        cost_interpretation={
            "false_positive": (
                "Contato de retencao aplicado a cliente sem risco real. "
                "Aumenta custo de campanha e ocupa capacidade operacional."
            ),
            "false_negative": (
                "Cliente com risco real nao acionado. "
                "Tende a gerar perda de receita e piora no churn evitavel."
            ),
            "business_tradeoff": (
                "Reducao do threshold aumenta recall e cobertura da carteira, "
                "mas tambem eleva custo operacional com mais falsos positivos."
            ),
        },
        risk_profiles=_risk_profile_summary(scored_df),
        pipeline_visual=PIPELINE_VISUAL,
    )
    return metrics.to_dict()


def train_models_and_score(config: PipelineConfig, silver_df: pd.DataFrame) -> ModelOutputs:
    validate_training_dataframe(silver_df)
    X = silver_df[BASE_MODEL_FEATURES].copy()
    y_churn = silver_df["Churn"].astype(int)
    policy = get_policy(config.decision_policy)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_churn,
        test_size=config.test_size,
        random_state=config.seed,
        stratify=y_churn,
    )

    churn_models, model_aliases = build_churn_models(config.seed)
    comparison_rows: list[dict[str, float | str]] = []
    fitted_models: dict[str, Pipeline] = {}
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.seed)

    for model_key, churn_model in churn_models.items():
        cv_auc = cross_val_score(churn_model, X_train, y_train, cv=folds, scoring="roc_auc")
        churn_model.fit(X_train, y_train)
        fitted_models[model_key] = churn_model
        churn_prob = churn_model.predict_proba(X_test)[:, 1]
        churn_auc = float(roc_auc_score(y_test, churn_prob))
        comparison_rows.append(
            {
                "model_key": model_key,
                "model": model_aliases[model_key],
                "cv_roc_auc": float(cv_auc.mean()),
                "roc_auc": churn_auc,
            }
        )

    # A escolha usa apenas o treino; o teste fica reservado para a nota final.
    best_key = max(comparison_rows, key=lambda row: row["cv_roc_auc"])["model_key"]
    champion_model = fitted_models[best_key]
    churn_prob = champion_model.predict_proba(X_test)[:, 1]
    classification_threshold = decision_threshold(policy)
    churn_pred = (churn_prob >= classification_threshold).astype(int)

    scored = silver_df.copy()
    # Cada cliente recebe a nota de um modelo que nao o viu no treino.
    scored["churn_probability"] = cross_val_predict(
        clone(champion_model), X, y_churn, cv=folds, method="predict_proba"
    )[:, 1]

    top_drivers = top_feature_drivers(champion_model, top_n=5)
    risk_ratio = month_to_month_risk_ratio(silver_df)
    metrics = _build_metrics_payload(
        y_test=y_test,
        churn_pred=pd.Series(churn_pred),
        churn_prob=pd.Series(churn_prob),
        rule_score=simple_rule_score(X_test),
        comparison_rows=comparison_rows,
        top_drivers=top_drivers,
        selected_model_name=model_aliases[best_key],
        risk_ratio=risk_ratio,
        decision_threshold=classification_threshold,
        policy=policy,
        scored_df=scored,
    )

    logger.info(
        "model_selected algorithm=%s precision=%.4f recall=%.4f f1=%.4f roc_auc=%.4f",
        model_aliases[best_key],
        metrics["churn_precision"],
        metrics["churn_recall"],
        metrics["churn_f1"],
        metrics["churn_roc_auc"],
    )

    config.models_dir.mkdir(parents=True, exist_ok=True)
    config.resolved_model_registry_dir.mkdir(parents=True, exist_ok=True)
    config.metadata_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion_model, config.churn_model_path)
    joblib.dump(champion_model, config.versioned_model_path)
    joblib.dump(
        {
            "model": champion_model,
            "selected_model_name": model_aliases[best_key],
            "decision_threshold": classification_threshold,
            "decision_policy": policy.name,
            "base_feature_names": BASE_MODEL_FEATURES,
            "feature_names": FEATURES,
        },
        config.enterprise_bundle_path,
    )

    metadata = {
        "schema_version": "2.0.0",
        "model_version": "v1.0.0",
        "model_file": str(config.versioned_model_path.as_posix()),
        "bundle_file": str(config.enterprise_bundle_path.as_posix()),
        "algorithm": model_aliases[best_key],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": config.run_id,
        "environment": config.environment,
        "seed": config.seed,
        "base_features": BASE_MODEL_FEATURES,
        "features": FEATURES,
        "decision_policy": {
            "name": policy.name,
            "fp_cost": policy.fp_cost,
            "fn_cost": policy.fn_cost,
            "description": policy.description,
        },
        "decision_threshold": classification_threshold,
        "threshold_strategy": {"high_ltv": 0.65, "low_ltv": 0.80},
        "metrics": {
            "churn_precision": metrics["churn_precision"],
            "churn_recall": metrics["churn_recall"],
            "churn_f1": metrics["churn_f1"],
            "churn_roc_auc": metrics["churn_roc_auc"],
            "precision_top_20pct": metrics["precision_top_20pct"],
        },
    }
    write_json_atomic(config.model_metadata_path, metadata)
    registry_manifest = ArtifactManifest(
        schema_version="1.0.0",
        artifact_type="model_registry",
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        run_id=config.run_id,
        environment=config.environment,
        entries=[
            ArtifactEntry(
                name="champion_model",
                path=str(config.versioned_model_path.as_posix()),
                format="joblib",
            ),
            ArtifactEntry(
                name="bundle",
                path=str(config.enterprise_bundle_path.as_posix()),
                format="joblib",
            ),
            ArtifactEntry(
                name="model_metadata",
                path=str(config.model_metadata_path.as_posix()),
                format="json",
            ),
        ],
    )
    write_json_atomic(config.model_registry_manifest_path, registry_manifest.to_dict())

    if mlflow is not None and config.mlflow_tracking_uri.lower() != "disabled":
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        with mlflow.start_run(run_name="churn-enterprise-pipeline"):
            mlflow.log_param("seed", config.seed)
            mlflow.log_param("test_size", config.test_size)
            mlflow.log_param("decision_policy", policy.name)
            mlflow.log_param("decision_threshold", classification_threshold)
            mlflow.log_metric("churn_precision", metrics["churn_precision"])
            mlflow.log_metric("churn_recall", metrics["churn_recall"])
            mlflow.log_metric("churn_f1", metrics["churn_f1"])
            mlflow.log_metric("churn_roc_auc", metrics["churn_roc_auc"])
            mlflow.log_metric("precision_top_20pct", metrics["precision_top_20pct"])

            churn_input_example = _prepare_mlflow_example(X_train.head(5))

            if infer_signature is not None:
                churn_signature = infer_signature(
                    churn_input_example, champion_model.predict_proba(churn_input_example)
                )
            else:  # pragma: no cover
                churn_signature = None

            mlflow.sklearn.log_model(
                champion_model,
                name="churn_model",
                input_example=churn_input_example,
                signature=churn_signature,
                skops_trusted_types=TRUSTED_MODEL_TYPES,
            )

    return ModelOutputs(scored_df=scored, metrics=metrics)
