from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TypedDict


class BaselineModel(TypedDict):
    name: str
    roc_auc: float


class ModelComparisonRow(TypedDict):
    model: str
    cv_roc_auc: float
    roc_auc: float


class RuleBaseline(TypedDict):
    name: str
    roc_auc: float
    precision_top_20pct: float


class FeatureImportanceRow(TypedDict):
    feature: str
    importance: float


class ConfusionMatrix(TypedDict):
    tn: int
    fp: int
    fn: int
    tp: int


@dataclass(frozen=True)
class ExecutiveMetrics:
    churn_precision: float
    churn_recall: float
    churn_f1: float
    churn_roc_auc: float
    precision_top_20pct: float
    baseline_model: BaselineModel
    rule_baseline: RuleBaseline
    model_comparison: list[ModelComparisonRow]
    selected_churn_model: str
    feature_importance: list[FeatureImportanceRow]
    top_drivers_of_churn: list[str]
    key_insights: list[str]
    confusion_matrix: ConfusionMatrix
    decision_threshold: float
    decision_policy: dict[str, object]
    cost_interpretation: dict[str, str]
    risk_profiles: list[dict[str, object]]
    pipeline_visual: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
