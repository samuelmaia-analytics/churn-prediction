# Churn Prediction: who to contact first

[![CI](https://github.com/samuelmaia-analytics/churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/samuelmaia-analytics/churn-prediction/actions/workflows/ci.yml)

[Português](README.md) | **English**

A retention team cannot call every customer. This project estimates each customer's risk of leaving, builds a priority list and shows whether the model does better than a simple rule.

It is a personal project based on the public [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset: 7,043 customers of a fictional telecom company.

![Dashboard plotting churn risk against the monthly charge of each customer, by contract type](assets/painel-risco.png)

## Is the model worth it?

The rule used for comparison was chosen before measuring: customers on monthly contracts first and, among them, those with the shortest tenure.

| | AUC | Actually left, among the 20% at highest risk | Share of all departures found in that 20% |
|---|---:|---:|---:|
| Simple rule | 0.780 | 55% | 42% |
| **Logistic regression** | **0.846** | **67%** | **51%** |
| XGBoost | 0.841 | 66% | 50% |
| Random Forest | 0.828 | 65% | 49% |

For every 100 customers contacted, the model finds about 12 more who would actually leave. AUC measures how well customers are ranked by risk: 0.5 is chance and 1 is a perfect ranking.

The figures are averages of 15 rounds, always on customers the model did not see in training (5-fold cross-validation, repeated 3 times). To reproduce them: `python -m scripts.evaluate_models`.

**Logistic regression was selected.** XGBoost brought no gain on this dataset, and the simpler model is easier to explain to the people who will use the list.

## How it works

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: light)" srcset="assets/diagrama-en-claro-celular.svg">
  <source media="(max-width: 640px)" srcset="assets/diagrama-en-celular.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/diagrama-en-claro.svg">
  <img src="assets/diagrama-en.svg" alt="Project flow in three parts: prepare the data, select the model using training data only and prioritize customers." width="960">
</picture>

1. **Validation:** the run stops if a column is missing, a customer is duplicated or a label is invalid.
2. **Model selection:** three models are compared using training data only. The test set is kept for the final score.
3. **Risk per customer:** each customer is scored by a model that did not see them in training.
4. **Priority:** the list combines risk with the current monthly charge and suggests an action.
5. **Monitoring:** PSI and KS show when new data moves away from the reference.

Each run records where the data came from, the SHA-256 hash of the input file and the metrics.

## Project decisions

- **The cost of an error changes the threshold.** There are three campaign policies. If contact is expensive, the model only flags higher risks. If it is cheap, it flags more people.
- **Customer value is the current monthly charge.** An earlier version used a "purchase prediction" trained on a formula from the code itself. It was removed because it predicted nothing.
- **Protected identity.** One of the outputs replaces the customer ID with another code. `strict` mode also removes the original ID from that output.

## Running it

Requires Python 3.12. The dataset is already in `data/raw/`. On Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.cli.pipeline --data-dir data --decision-policy balanceada
.venv\Scripts\python.exe -m streamlit run app.py
```

To start the API: `.venv\Scripts\python.exe -m uvicorn api:app`. To run the tests: `.venv\Scripts\python.exe -m pytest -q`.

## Limits

- The results apply to this dataset. There was no campaign and no use in a real company.
- High risk does not explain why someone leaves, nor does it guarantee that contact prevents it. That would require a test with a comparison group.
- Policy costs, value thresholds and the return per action shown in the dashboard are examples, not measured values.
- The API uses a fixed 0.5 threshold and does not follow the campaign policy.
- Without ready outputs, the dashboard tries to run the pipeline. If that fails, it uses a demonstration estimate and says so on screen.
- dbt is optional and is not covered by the automated tests.

## Structure

| Folder | Content |
|---|---|
| `src/pipelines/` | input, validation, layers, priorities and monitoring |
| `src/modeling/` | comparison, training and prediction |
| `apps/` | dashboard and API |
| `analytics_dbt/` | optional dbt models |
| `tests/` | automated tests |

More details: [architecture](docs/ARCHITECTURE.md), [dashboard](docs/DASHBOARD.md), [operations](docs/OPERATIONS.md) and [governance](docs/GOVERNANCE.md).

## License

[CC BY-NC 4.0](LICENSE): non-commercial use, with credit to the author.
