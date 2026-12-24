# Food delivery time prediction

**[Try the interactive demo ↗](https://aruzhan1919.github.io/aruzhan1919/#delivery)**

Change distance, traffic and weather to see how the ETA and prediction interval change. The browser evaluates the two exported Ridge models locally.

[![Delivery estimate of 39.29 minutes for a 5.8 km bicycle trip with a 90% interval of 17.69 to 60.89 minutes](docs/demo.jpg)](https://aruzhan1919.github.io/aruzhan1919/#delivery)

How much does knowing the preparation time improve a delivery estimate?

On 200 held-out orders, Ridge regression missed the recorded delivery time by **8.54 minutes on average** without preparation time. With the recorded preparation time available, the error fell to **6.02 minutes**. The first result is the relevant one when the kitchen has yet to finish the order.

[Original notebook](food_delivery_regression%20%283%29.ipynb) · [Dataset](Food_Delivery_Times.csv) · [Validation scores](reports/validation.csv) · [Test predictions](reports/test_predictions.csv)

![Mean absolute error in minutes for each scenario during validation and testing](reports/comparison.png)

## Results on original delivery times

| Estimate | MAE (min) | RMSE (min) | R² | Within 10 min | 90th percentile absolute error (min) |
|---|---:|---:|---:|---:|---:|
| Training median | 17.47 | 21.18 | −0.001 | 31.5% | 34.00 |
| Ridge without preparation time | 8.54 | 11.11 | 0.724 | 67.5% | 17.27 |
| Ridge with preparation time | 6.02 | 8.78 | 0.828 | 83.0% | 12.31 |

Ridge reduced MAE by **51.1%** relative to the median without using preparation time. Adding recorded preparation time reduced MAE by a further **29.5%**. Both scenarios assume that courier assignment, distance, weather, traffic, vehicle and time of day are available or can be marked missing. If a restaurant supplies an *estimated* prep time, validate that input separately. The target in both scenarios is total delivery duration.

## Architecture

[Training](src/train.py) fits separate pipelines for orders with and without a known preparation time. Both the [API](src/api.py) and [batch command](src/predict.py) load the saved pipelines and calibration radii.

```mermaid
flowchart TD
    A["600 training orders"] --> B["Select and fit two Ridge pipelines"]
    B --> C["Calibrate prediction intervals"]
    D["200 calibration orders"] --> C
    C --> E["eta.joblib"]
    E --> F["Shared prediction logic"]
    G["FastAPI request"] --> F
    H["Batch CSV"] --> F
    F --> I["ETA and interval in minutes"]
```

The browser runs the exported coefficients and interval calculations locally. It does not call the API.

## How the comparison works

- Keep all 1,000 orders, including incomplete records and delivery times up to 153 minutes. Exclude order IDs from predictors and leave the target uncapped.
- Use identical random partitions in both scenarios. The file has no timestamps, so this measures performance on similar orders and cannot establish future performance.
- On 600 fitting orders, compare a median baseline, Ridge, random forest and gradient boosting by five-fold MAE. Fit imputation, scaling and one-hot encoding inside each fold. Ridge had the lowest mean validation MAE in both scenarios.
- Refit the selected model on those 600 orders. Use 200 separate calibration orders for a 90% split conformal interval. Its half-width is the 181st smallest absolute calibration residual.
- Evaluate the selected model and baseline on the remaining 200 orders. The test partition was held out from the new pipeline. The original notebook explored the same source dataset.

## Where estimates are less reliable

Without preparation time, **191 of 200** test outcomes fell inside the interval, which averaged 43.2 minutes wide. With preparation time, **188 of 200** fell inside a 31.6-minute interval. The nominal coverage assumes exchangeable orders and applies across orders overall. Intervals use a fixed width per scenario and can extend below zero.

High traffic had an MAE of 11.18 minutes across 38 orders, compared with 8.33 across 72 low-traffic orders without preparation time. In fog, predictions were 5.51 minutes too short on average across just 21 orders. More observations would help check whether those differences persist.

See [errors by traffic, weather and distance](reports/errors.csv) and [overall metrics](reports/overall.csv). Bias is predicted minus observed time. Coverage and within-10-minute rates in the CSVs are fractions.

## Reproduce the benchmark

Tested with Python 3.12. Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-eta.txt
python -m src.train
python -m unittest discover -s tests -v
python -m src.plot
```

The [configuration](configs/eta.json) sets the split sizes, seed, fold count and nominal coverage. Regenerate the reports after changing the data or settings.

## Predict a batch

```bash
python -m src.predict examples/orders.csv
python -m src.predict examples/orders.csv --known-prep
```

Use the [sample CSV](examples/orders.csv) as a template. The default ignores Preparation_Time_min and accepts files without that column. The second command requires a known preparation time for every row. Both commands load the pipelines and interval radii from `reports/eta.joblib` and append eta, lower and upper in minutes.

## Original notebook

The [original analysis](food_delivery_regression%20%283%29.ipynb) includes exploratory plots, four grid searches and a comparison on capped targets. It derives clipping bounds before splitting and reuses test data across experiments. Those scores answer a different question and should be reported separately.

To reproduce that work, use a separate environment and run all cells in sequence, including the second data load.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab 'food_delivery_regression (3).ipynb'
```

## Serve predictions

Training saves both calibrated pipelines once. Use only artifacts you trained locally. The API loads them on startup and needs no training CSV at inference time.

```bash
python -m uvicorn src.api:app
# Or build and run the container, which trains during build
docker build -t delivery-eta .
docker run --rm -p 127.0.0.1:8000:8000 delivery-eta
```

```bash
curl http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"Distance_km":5.8,"Weather":"Clear","Traffic_Level":"Low","Time_of_Day":"Afternoon","Vehicle_Type":"Bike","Courier_Experience_yrs":2}'
```

This order returns an ETA of 39.29 minutes with a nominal 90% interval of 17.69 to 60.89 minutes (rounded). Include `Preparation_Time_min` only when the actual duration is known. Both estimates refer to total delivery time.
