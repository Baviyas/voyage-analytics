import os
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, request, jsonify

# Paths point to the repo root, so the API works wherever it is started from
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'flight_price_model.joblib')
COLUMNS_PATH = os.path.join(BASE_DIR, 'model_columns.joblib')

# First flight date in the training data. days_since_start is counted from this date.
START_DATE = datetime(2019, 9, 26)

# Categories that have a dummy column. Each group also has one dropped
# baseline category, which is the case when every dummy column is 0:
# Aracaju (SE) for origin and destination, economic for flightType, CloudFy for agency.
CITIES = {'Aracaju (SE)', 'Brasilia (DF)', 'Campo Grande (MS)', 'Florianopolis (SC)',
          'Natal (RN)', 'Recife (PE)', 'Rio de Janeiro (RJ)', 'Salvador (BH)', 'Sao Paulo (SP)'}
FLIGHT_TYPES = {'economic', 'premium', 'firstClass'}
AGENCIES = {'CloudFy', 'FlyingDrops', 'Rainbow'}

# Load the model and feature list once at startup
try:
    model = joblib.load(MODEL_PATH)
    columns = joblib.load(COLUMNS_PATH)
except FileNotFoundError as e:
    raise SystemExit(f"Model file missing: {e}")

app = Flask(__name__)


def build_row(data):
    """Turn one flight request into a row with the same columns as training."""
    origin, dest = data['from'], data['to']
    flight_type, agency = data['flightType'], data['agency']

    if origin not in CITIES or dest not in CITIES:
        raise ValueError(f"'from' and 'to' must be one of: {sorted(CITIES)}")
    if flight_type not in FLIGHT_TYPES:
        raise ValueError(f"'flightType' must be one of: {sorted(FLIGHT_TYPES)}")
    if agency not in AGENCIES:
        raise ValueError(f"'agency' must be one of: {sorted(AGENCIES)}")

    distance = float(data['distance'])
    if distance <= 0:
        raise ValueError("'distance' must be greater than 0")

    # Date features: use the given date, or today if none is sent
    date_str = data.get('date')
    flight_date = datetime.strptime(date_str, '%m/%d/%Y') if date_str else datetime.now()

    # Start with every column at 0, then set the ones that apply
    row = dict.fromkeys(columns, 0)
    row['distance'] = distance
    row['month'] = flight_date.month
    row['dayofweek'] = flight_date.weekday()
    row['days_since_start'] = (flight_date - START_DATE).days

    # Baseline categories (Aracaju, economic, CloudFy) have no column, so they stay at 0
    if origin != 'Aracaju (SE)':
        row[f'from_{origin}'] = 1
    if dest != 'Aracaju (SE)':
        row[f'to_{dest}'] = 1
    if flight_type != 'economic':
        row[f'flightType_{flight_type}'] = 1
    if agency != 'CloudFy':
        row[f'agency_{agency}'] = 1

    return pd.DataFrame([row], columns=columns)


@app.route('/health', methods=['GET'])
def health():
    """Simple check that the service is running and the model is loaded."""
    return jsonify({'status': 'ok', 'features': len(columns)})


@app.route('/predict', methods=['POST'])
def predict():
    """Predict a flight price from JSON input."""
    data = request.get_json(silent=True)
    if not data:
        return jsonify({'error': 'Send a JSON body'}), 400

    required = ['from', 'to', 'flightType', 'agency', 'distance']
    missing = [k for k in required if k not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 400

    try:
        row = build_row(data)
        price = float(model.predict(row)[0])
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception:
        return jsonify({'error': 'Prediction failed'}), 500

    return jsonify({'predicted_price': round(price, 2)})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
