# Food delivery time prediction

How accurately can order, courier and travel conditions predict delivery time in minutes?

## Data and approach

The [notebook](food_delivery_regression%20%283%29.ipynb) loads `Food_Delivery_Times.csv`, removes incomplete rows and order IDs, encodes categorical inputs and compares regressors. The final grid searches use five folds on 564 training rows, with 142 validation and 177 test rows.

## Results

The final saved comparison reports the following scores for capped delivery times.

| Model | Test MSE (min²) | Test R² |
|---|---:|---:|
| Gradient boosting | 80.51 | 0.80 |
| XGBoost | 80.98 | 0.80 |
| Random forest | 90.38 | 0.78 |
| Decision tree | 122.20 | 0.70 |

The notebook plots distributions, correlations and model scores. It calculates clipping bounds before splitting and reuses the test set across experiments. A fresh evaluation should fit preprocessing on training data and report errors on untouched delivery times.

## Run locally

Run the cells in sequence, including the second data load. It starts the preprocessing variant used in the final comparison. Allow time for the four grid searches.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab 'food_delivery_regression (3).ipynb'
```
