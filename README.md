# Voyage Analytics: Flight Price, Gender, and Hotel Recommendation

An end-to-end machine learning project with three parts. It predicts flight prices from route, flight class, agency, distance, and travel date, and prepares the final model for deployment. It tests whether gender can be predicted from user profiles. It also tests whether hotel recommendations can be made from booking history, and compares a personalised recommender with a simple popularity baseline.

## Repository contents

| File | Description |
|---|---|
| `1_regression_flight_price.ipynb` | Colab notebook: flight price regression, charts, feature engineering, models, evaluation, and model saving |
| `2_classification_gender.ipynb` | Colab notebook: gender classification from age and company, with logistic regression and random forest models |
| `3_recommendation_hotel.ipynb` | Colab notebook: hotel recommendation, popularity baseline and personalised co-booking, leave-one-out evaluation |
| `flight_price_model.joblib` | Final trained flight price model (HistGradientBoostingRegressor) |
| `model_columns.joblib` | The 24 input feature names for the flight price model, in the order the model expects |
| `gender_model.joblib` | Random forest trained on all labelled users, for the classification notebook |
| `gender_columns.joblib` | The five input feature names for the classification model |
| `recommend_popularity.joblib` | Popularity ranking of the nine hotels, used as the saved recommendation model |
| `flights.csv`, `hotels.csv`, `users.csv` | Dataset files |

## Data

- **flights.csv:** 271,888 rows. Target: `price`. Features: `from`, `to`, `flightType`, `agency`, `distance`, `time`, `date`.
- **users.csv:** 1,340 users. Used for the gender classification, after removing 140 users with unknown gender.
- **hotels.csv:** 40,552 bookings from 1,310 users across nine hotels and nine cities. Linked to flights through `travelCode` and `userCode`. It is used only by the hotel recommendation notebook, not by the flight price or gender models.

## Flight price regression

### Approach

1. **Data check:** no missing values, no duplicates, no price outliers.
2. **Feature engineering:** the date becomes month, day of week, and days since the first flight. Origin, destination, flight class, and agency are one-hot encoded. `time` is dropped because it correlates 1.00 with `distance`.
3. **Models:**
   - Linear regression (baseline)
   - Ridge regression with GridSearchCV tuning (no improvement)
   - HistGradientBoostingRegressor tuned with GridSearchCV (final model)
4. **Evaluation:** a time-based split (train on the earliest 80% of dates, test on the latest 20%).

### Results (time-based split)

| Model | RMSE | R² |
|---|---|---|
| Linear regression | 102.18 | 0.9207 |
| HistGradientBoostingRegressor (tuned) | 0.44 | 1.0 |

### Usage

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

## Gender classification

A second notebook tests whether a user's gender can be predicted from age and company. It uses 900 labelled users (male and female), an 80/20 stratified split, and two models: logistic regression and a random forest.

Neither model separates the two genders. Both score close to chance on the test set (accuracy about 0.51 to 0.52), a binomial test confirms the random forest is not significantly better than guessing, and age and company show no meaningful relationship with gender. The saved gender model is included for the deployment workflow, but its predictions should not be used for targeting or pricing.

## Hotel recommendation

A third notebook recommends hotels from booking history. Each user's bookings form a user-by-hotel table, with an average of 7.42 distinct hotels per user. Repeat booking is common: 83.3% of user-hotel pairs were booked more than once.

Two recommenders were tested with a leave-one-out evaluation. For each user with at least two bookings, one booking is hidden and the model must recommend that hotel in its top 3:

- **Popularity baseline:** the three most-booked hotels the user has not yet booked.
- **Personalised co-booking:** hotels booked by other users who share at least one booking with this user, ranked by how many of those users booked each hotel.

Results on 1,285 users:

| Method | Hit rate at k = 3 |
|---|---|
| Random (reference) | 0.923 |
| Popularity baseline | 0.944 |
| Personalised co-booking | 0.944 |

The personalised model added no measurable value over popularity at any list length tested (k = 1, 3, and 5). The test is limited because most users have booked about seven of the nine hotels, so only a few candidates remain, and random picks often succeed. Top-1 accuracy or live testing would be needed to separate the methods. The popularity counts and co-booking scores use all users' histories, including the hidden bookings, so the scores are slightly optimistic.

The popularity ranking is saved as `recommend_popularity.joblib`:

```python
import joblib

popularity = joblib.load('recommend_popularity.joblib')
seen = ['Hotel K']  # hotels this user has already booked
top3 = [h for h in popularity.index if h not in seen][:3]
print(top3)
```

## Setup

```bash
pip install -r requirements.txt
```

The flight price and gender notebooks load their data directly from this repository, so no manual download is needed. The hotel recommendation notebook needs `hotels.csv`, so check its first code cell for where it reads the file from before you run it on a new machine.

## Limitations

- **Flight price:** every test route also appears in the training data, so performance on unseen routes is not yet tested. The data is highly structured, so validate the model on new routes and periods before using it for live pricing.
- **Gender classification:** the classifier does not work on these features. Gender prediction would need a separate review of accuracy, fairness, and privacy before any use.
- **Hotel recommendation:** the test is not sensitive enough to separate the two methods, and the scores are slightly optimistic because the hidden bookings are part of the popularity counts. Before any business use, evaluate with top-1 accuracy or live click-through, and test on new users and hotels.
