# Airflow DAG: retrains the flight price model weekly and saves the new model files.
# Requires Apache Airflow 2.4 or later. The whole retraining runs in one task, so
# no intermediate files need to be shared between workers.
from datetime import datetime, timedelta
import os

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from airflow import DAG
from airflow.operators.python import PythonOperator

DATA_URL = "https://raw.githubusercontent.com/Baviyas/voyage-analytics/refs/heads/main/flights.csv"
MODEL_OUT = "/opt/airflow/models/flight_price_model.joblib"
COLUMNS_OUT = "/opt/airflow/models/model_columns.joblib"


def prepare_data():
    """Load the flight data and build the same 24 features used in training."""
    flights = pd.read_csv(DATA_URL)
    flights['date'] = pd.to_datetime(flights['date'], format='%m/%d/%Y')
    flights['month'] = flights['date'].dt.month
    flights['dayofweek'] = flights['date'].dt.dayofweek
    flights['days_since_start'] = (flights['date'] - flights['date'].min()).dt.days

    model_df = pd.get_dummies(flights, columns=['from', 'to', 'flightType', 'agency'],
                              drop_first=True, dtype=int)
    model_df = model_df.drop(columns=['travelCode', 'userCode', 'date'])
    return model_df


def retrain_and_save(**context):
    """Prepare the data, train the tuned model, save it, and run a sanity check."""
    model_df = prepare_data()

    X = model_df.drop(columns=['price', 'time'])
    y = model_df['price']

    # Same tuned settings as the notebook
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1,
                                          max_leaf_nodes=63, random_state=42)
    model.fit(X, y)

    # Save the model and its feature list, in the same format as the notebook
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    joblib.dump(list(X.columns), COLUMNS_OUT)

    # Sanity check: reload the saved files and predict one flight
    loaded_model = joblib.load(MODEL_OUT)
    loaded_cols = joblib.load(COLUMNS_OUT)

    row = pd.DataFrame(0, index=[0], columns=loaded_cols)
    row['distance'] = 500
    row['month'] = 6
    row['dayofweek'] = 2
    row['days_since_start'] = 1000
    row['from_Recife (PE)'] = 1
    row['to_Florianopolis (SC)'] = 1
    row['flightType_premium'] = 1
    row['agency_Rainbow'] = 1

    price = float(loaded_model.predict(row)[0])
    if not 0 < price < 5000:
        raise ValueError(f"Sanity check failed: predicted price {price:.2f} is outside a plausible range")

    print(f"Retrained with {X.shape[1]} features. Sample prediction: {price:.2f}")


default_args = {
    "owner": "baviya",
    "retries": 2,                          # retry a failed run twice before marking it failed
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="retrain_flight_model",
    description="Weekly retraining of the flight price model",
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,                         # do not backfill past weeks when the DAG is enabled
    default_args=default_args,
    tags=["mlops", "regression"],
) as dag:

    retrain = PythonOperator(task_id="retrain_and_save", python_callable=retrain_and_save)
