# MLflow tracking: logs the linear and gradient-boosting models, their settings,
# their scores, and the saved model file, so each run can be compared and reproduced.
# Run from the repo root with: py -3.12 mlflow\track_experiment.py
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

DATA_URL = "https://raw.githubusercontent.com/Baviyas/voyage-analytics/refs/heads/main/flights.csv"
EXPERIMENT_NAME = "flight_price_regression"

# Types MLflow needs to trust before it saves a scikit-learn model.
# These are the scikit-learn internals used by HistGradientBoostingRegressor.
# The model is created and saved by this project, so these types are trusted.
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]

mlflow.set_experiment(EXPERIMENT_NAME)


def prepare_data():
    """Build the same 24 features used in the notebook."""
    flights = pd.read_csv(DATA_URL)
    flights['date'] = pd.to_datetime(flights['date'], format='%m/%d/%Y')
    flights['month'] = flights['date'].dt.month
    flights['dayofweek'] = flights['date'].dt.day_of_week
    flights['days_since_start'] = (flights['date'] - flights['date'].min()).dt.days

    model_df = pd.get_dummies(flights, columns=['from', 'to', 'flightType', 'agency'],
                              drop_first=True, dtype=int)
    model_df = model_df.drop(columns=['travelCode', 'userCode', 'date'])
    X = model_df.drop(columns=['price', 'time'])
    y = model_df['price']
    return X, y


def time_split(X, y, quantile=0.8):
    """Train on the earliest 80% of dates, test on the latest 20%."""
    cutoff = X['days_since_start'].quantile(quantile)
    is_train = X['days_since_start'] <= cutoff
    return X[is_train], X[~is_train], y[is_train], y[~is_train]


def log_run(run_name, model, params, X_tr, X_te, y_tr, y_te):
    """Fit one model, then log its settings, its scores, and the model itself."""
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)

        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)

        rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
        r2 = float(r2_score(y_te, pred))
        mlflow.log_metric("rmse_time_split", rmse)
        mlflow.log_metric("r2_time_split", r2)

        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=TRUSTED_TYPES)
        print(f"{run_name}: RMSE={rmse:.2f}, R2={r2:.4f}")
        return model


def main():
    X, y = prepare_data()
    X_tr, X_te, y_tr, y_te = time_split(X, y)

    # Run 1: linear regression baseline
    log_run("linear_regression", LinearRegression(), {"model": "LinearRegression"},
            X_tr, X_te, y_tr, y_te)

    # Run 2: tuned gradient boosting, the final model.
    # The model only receives its real settings; the label is logged separately.
    gb_settings = {"max_iter": 300, "learning_rate": 0.1,
                   "max_leaf_nodes": 63, "random_state": 42}
    gb_log_params = {"model": "HistGradientBoostingRegressor", **gb_settings}
    final = log_run("gradient_boosting_tuned", HistGradientBoostingRegressor(**gb_settings),
                    gb_log_params, X_tr, X_te, y_tr, y_te)

    # Save the final model in the same format as the notebook, so the API still loads it.
    # The model is refit on all rows for deployment, as in the notebook.
    final.fit(X, y)
    joblib.dump(final, "flight_price_model.joblib")
    joblib.dump(list(X.columns), "model_columns.joblib")
    print("Saved flight_price_model.joblib and model_columns.joblib")


if __name__ == "__main__":
    main()
