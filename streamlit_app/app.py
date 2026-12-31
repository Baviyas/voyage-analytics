# Streamlit app: an interactive interface for the flight price model.
# Run with: streamlit run streamlit_app/app.py
import os

import joblib
import pandas as pd
import streamlit as st

# Model files sit in the repo root, one folder above this file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'flight_price_model.joblib')
COLUMNS_PATH = os.path.join(BASE_DIR, 'model_columns.joblib')

# Same category lists used in training. Aracaju (SE), economic, and CloudFy are the baselines.
CITIES = ['Aracaju (SE)', 'Brasilia (DF)', 'Campo Grande (MS)', 'Florianopolis (SC)',
          'Natal (RN)', 'Recife (PE)', 'Rio de Janeiro (RJ)', 'Salvador (BH)', 'Sao Paulo (SP)']
FLIGHT_TYPES = ['economic', 'premium', 'firstClass']
AGENCIES = ['CloudFy', 'FlyingDrops', 'Rainbow']
START_DATE = pd.Timestamp('2019-09-26')


@st.cache_resource
def load_model():
    """Load the model and feature list once, and reuse them across user sessions."""
    return joblib.load(MODEL_PATH), joblib.load(COLUMNS_PATH)


def build_row(columns, origin, dest, flight_type, agency, distance, flight_date):
    """Turn the user's inputs into one row with the same columns as training."""
    row = dict.fromkeys(columns, 0)
    row['distance'] = distance
    row['month'] = flight_date.month
    row['dayofweek'] = flight_date.weekday()
    row['days_since_start'] = (flight_date - START_DATE).days

    if origin != 'Aracaju (SE)':
        row[f'from_{origin}'] = 1
    if dest != 'Aracaju (SE)':
        row[f'to_{dest}'] = 1
    if flight_type != 'economic':
        row[f'flightType_{flight_type}'] = 1
    if agency != 'CloudFy':
        row[f'agency_{agency}'] = 1

    return pd.DataFrame([row], columns=columns)


st.set_page_config(page_title='Voyage Analytics', page_icon='✈️')
st.title('Flight Price Predictor')
st.write('Estimate a flight fare from route, class, agency, distance, and travel date.')

model, columns = load_model()

col1, col2 = st.columns(2)
with col1:
    origin = st.selectbox('From', CITIES, index=CITIES.index('Recife (PE)'))
    flight_type = st.selectbox('Flight class', FLIGHT_TYPES, index=1)
    distance = st.slider('Distance (km)', min_value=160, max_value=950, value=500)
with col2:
    dest_options = [c for c in CITIES if c != origin]
    dest = st.selectbox('To', dest_options, index=dest_options.index('Florianopolis (SC)') if 'Florianopolis (SC)' in dest_options else 0)
    agency = st.selectbox('Agency', AGENCIES, index=2)
    flight_date = st.date_input('Travel date', value=pd.Timestamp('2023-06-15'))

if st.button('Predict price'):
    row = build_row(columns, origin, dest, flight_type, agency, distance,
                    pd.Timestamp(flight_date))
    price = float(model.predict(row)[0])
    st.success(f'Estimated fare: {price:,.2f}')
    st.caption('Estimate based on past flights. Routes not in the training data are not covered.')

st.divider()
st.subheader('About this model')
st.write('Gradient boosting model (HistGradientBoostingRegressor) trained on 271,888 flights. '
         'On a time-based test split it reached R² of 1.0 and RMSE of 0.44.')

# ---- Hotel recommendation -------------------------------------------------
RECOMMEND_PATH = os.path.join(BASE_DIR, 'recommend_popularity.joblib')


@st.cache_resource
def load_popularity():
    """Load the hotel popularity ranking once, and reuse it across user sessions."""
    return joblib.load(RECOMMEND_PATH)


st.divider()
st.header('Hotel recommendation')
st.write('Select the hotels a guest has already booked. The app suggests up to three hotels '
         'they have not booked, ranked by overall popularity.')

popularity = load_popularity()
booked = st.multiselect('Hotels already booked', popularity.index.tolist())

if st.button('Recommend hotels'):
    options = [h for h in popularity.index if h not in booked][:3]
    if options:
        st.write('Recommended hotels:')
        for rank, hotel in enumerate(options, start=1):
            st.write(f'{rank}. {hotel}')
    else:
        st.warning('This guest has already booked every hotel, so there is nothing left to recommend.')
    st.caption('Popularity baseline. On our leave-one-out test it matched the personalised model '
               '(hit rate 0.944 at k = 3), and that test cannot separate the two methods. '
               'Treat these suggestions as a starting point, not a validated ranking.')
