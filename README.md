# Voyage Analytics: Flight Price Prediction

An end-to-end machine learning project that predicts flight prices from route, flight class, agency, distance, and travel date, and prepares the final model for deployment.

## Repository contents

| File | Description |
|---|---|
| `1_regression_flight_price.ipynb` | Colab notebook: data analysis, charts, feature engineering, models, evaluation, and model saving |
| `flight_price_model.joblib` | Final trained model (HistGradientBoostingRegressor) |
| `model_columns.joblib` | The 24 input feature names, in the order the model expects |
| `flights.csv`, `hotels.csv`, `users.csv` | Dataset files |

## Data

- **flights.csv:** 271,888 rows. Target: `price`. Features: `from`, `to`, `flightType`, `agency`, `distance`, `time`, `date`.
- **hotels.csv** and **users.csv** are linked to flights through `travelCode` and `userCode`. They are not used in the flight price model.

## Approach

1. **Data check:** no missing values, no duplicates, no price outliers.
2. **Feature engineering:** the date becomes month, day of week, and days since the first flight. Origin, destination, flight class, and agency are one-hot encoded. `time` is dropped because it correlates 1.00 with `distance`.
3. **Models:**
   - Linear regression (baseline)
   - Ridge regression with GridSearchCV tuning (no improvement)
   - HistGradientBoostingRegressor tuned with GridSearchCV (final model)
4. **Evaluation:** a time-based split (train on the earliest 80% of dates, test on the latest 20%).

## Results (time-based split)

| Model | RMSE | R² |
|---|---|---|
| Linear regression | 102.18 | 0.9207 |
| HistGradientBoostingRegressor (tuned) | 0.44 | 1.0 |

## Setup

```bash
pip install -r requirements.txt
```

The notebook loads the data directly from this repository, so no manual download is needed.

## Usage

Load the saved model and predict a fare:

```python
import joblib
import pandas as pd

model = joblib.load('flight_price_model.joblib')
columns = joblib.load('model_columns.joblib')

# Start with all features at 0, then set the ones that apply
row = pd.DataFrame(0, index=[0], columns=columns)
row['distance'] = 500
row['month'] = 6
row['dayofweek'] = 2
row['days_since_start'] = 1000
row['from_Recife (PE)'] = 1
row['to_Florianopolis (SC)'] = 1
row['flightType_premium'] = 1
row['agency_Rainbow'] = 1

print(model.predict(row)[0])
```

## Limitations

- Every test route also appears in the training data, so performance on unseen routes is not yet tested.
- The data is highly structured, so validate the model on new routes and periods before using it for live pricing.
