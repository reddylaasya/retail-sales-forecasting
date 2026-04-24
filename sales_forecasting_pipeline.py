
''' EDA'''

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("seaborn-v0_8")

train = pd.read_csv("train.csv", parse_dates=["Date"])
store = pd.read_csv("store.csv")


# 1. Initial Data Inspection

# 1.1 Shape of the Data

print(train.shape)
print(store.shape)

# 1.2 Preview the Data

print(train.head())
print(store.head())

# 1.3 Data Types & Info

print(train.info())
print(store.info())


# 2. Merge Train & Store Data
# Why merge? - Store-level characteristics significantly affect sales and must be included in modeling

data = train.merge(store, on="Store", how="left")
data.head()


# 3. Missing Value Analysis

data.isnull().sum().sort_values(ascending=False)

'''
Column	             Reason for Missing
CompetitionDistance	 Competitor info unavailable
Promo2SinceWeek	     Store not in Promo2
Promo2SinceYear	     Store not in Promo2
PromoInterval	     Promo2 not applicable
'''

# CompetitionDistance → fill with median later
# Promo2 fields → fill logically after feature engineering


# 4. Target Variable Analysis (Sales)

# 4.1 Distribution of Sales

plt.figure(figsize=(8,5))
sns.histplot(data["Sales"], bins=50, kde=True)
plt.title("Distribution of Daily Sales")
plt.show()

# Highly right-skewed
# Many zero sales due to store closures

# 4.2 Sales on Open vs Closed Days

data.groupby("Open")["Sales"].describe()

# When Open = 0, Sales = 0, these rows do not help prediction and will be removed before modeling


# 5. Sales vs Customers Relationship

plt.figure(figsize=(6,6))
sns.scatterplot(
    x=data["Customers"],
    y=data["Sales"],
    alpha=0.3
)
plt.title("Sales vs Customers")
plt.show()

# Strong positive linear relationship, Customers is one of the most important predictors


# 6. Impact of Promotions

# 6.1 Promo vs Non-Promo Sales

sns.boxplot(x="Promo", y="Sales", data=data)
plt.title("Sales Distribution: Promo vs No Promo")
plt.show()

# Promo days significantly boost sales, Higher variance during promotions


# 8. Store-Level Analysis

# 8.1 Store Type

sns.boxplot(x="StoreType", y="Sales", data=data)
plt.title("Sales by Store Type")
plt.show()

# Different store formats show distinct sales distributions


# 9. Time-Based Analysis

# 9.1 Sales Trend Over Time

daily_sales = data.groupby("Date")["Sales"].sum()

plt.figure(figsize=(12,5))
daily_sales.plot()
plt.title("Total Daily Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

# Strong seasonality, Repeating weekly patterns, Yearly sales growth trend

# 9.2 Weekly Seasonality

data["DayOfWeek"] = data["DayOfWeek"].astype(int)

sns.boxplot(x="DayOfWeek", y="Sales", data=data)
plt.title("Sales by Day of Week")
plt.show()

# Highest sales on weekends, Lower sales early in the week


'''
Key Findings:

Sales are highly dependent on customer count
Promotions significantly increase sales
Strong weekly and yearly seasonality exists
Store type and assortment influence sales
Closed-store days must be removed
Sales distribution is skewed → transformations may help

'''


''' ML Models'''


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


# =========================================
# 1. Data Cleaning & Feature Engineering
# =========================================

# Remove days when store was closed (because Sales = 0 and they don't help prediction)
data_ml = data[data["Open"] == 1].copy()

# Convert categorical columns to string type
# This avoids errors during One-Hot Encoding
data_ml["StateHoliday"] = data_ml["StateHoliday"].astype(str)
data_ml["StoreType"] = data_ml["StoreType"].astype(str)
data_ml["Assortment"] = data_ml["Assortment"].astype(str)
data_ml["PromoInterval"] = data_ml["PromoInterval"].astype(str)

# Create useful features from Date column
# Models cannot directly use dates, so we extract parts of the date
data_ml["Year"] = data_ml["Date"].dt.year
data_ml["Month"] = data_ml["Date"].dt.month
data_ml["Day"] = data_ml["Date"].dt.day


# =========================================
# 2. Separate Target and Features
# =========================================

# Target variable we want to predict
y = data_ml["Sales"]

# Input features (drop Sales and Date because Date is already converted)
X = data_ml.drop(columns=["Sales", "Date"])


# =========================================
# 3. Identify Categorical and Numerical Columns
# =========================================

# Categorical columns need encoding (One-Hot Encoding)
categorical_cols = X.select_dtypes(include=["object"]).columns

# Numerical columns can be used directly (after filling missing values)
numerical_cols = X.select_dtypes(exclude=["object"]).columns


# =========================================
# 4. Build Preprocessing Pipelines
# =========================================

# For numerical columns:
# - Fill missing values using median
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# For categorical columns:
# - Fill missing values using most frequent value
# - Convert categories into numbers using One-Hot Encoding
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both numerical and categorical preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_cols),
        ("cat", categorical_transformer, categorical_cols)
    ]
)


# =========================================
# 5. Split Data into Train and Test Sets
# =========================================

# We do NOT shuffle because this is time series data (order matters)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)


# =========================================
# 6. Function to Evaluate Any Model
# =========================================

def evaluate_model(model, X_test, y_test):
    # Predict sales using the trained model
    preds = model.predict(X_test)

    # RMSE: Penalizes large errors more (important for sales forecasting)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    # MAE: Average absolute error (easy to understand in real units)
    mae = mean_absolute_error(y_test, preds)

    # R2: How much variance in Sales is explained by the model
    r2 = r2_score(y_test, preds)

    return rmse, mae, r2


# =========================================
# 7. Linear Regression (Baseline Model)
# =========================================

# Pipeline = Preprocessing + Model
lin_reg = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

# Train the model
lin_reg.fit(X_train, y_train)

# Evaluate the model
rmse_lr, mae_lr, r2_lr = evaluate_model(lin_reg, X_test, y_test)

print("Linear Regression Performance:")
print("RMSE:", rmse_lr)
print("MAE:", mae_lr)
print("R2:", r2_lr)
print("-" * 50)


# =========================================
# 8. Random Forest Regressor (Non-linear Model)
# =========================================

rf_reg = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,      # Number of trees
        random_state=42,       # For reproducibility
        n_jobs=-1              # Use all CPU cores
    ))
])

# Train the model
rf_reg.fit(X_train, y_train)

# Evaluate the model
rmse_rf, mae_rf, r2_rf = evaluate_model(rf_reg, X_test, y_test)

print("Random Forest Performance:")
print("RMSE:", rmse_rf)
print("MAE:", mae_rf)
print("R2:", r2_rf)
print("-" * 50)


# =========================================
# 9. XGBoost Regressor (Boosting Model)
# =========================================

xgb_reg = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(
        n_estimators=300,        # Number of boosting trees
        learning_rate=0.05,      # Step size for learning
        max_depth=8,             # Depth of each tree
        subsample=0.8,           # Use 80% of data per tree
        colsample_bytree=0.8,    # Use 80% of features per tree
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1
    ))
])

# Train the model
xgb_reg.fit(X_train, y_train)

# Evaluate the model
rmse_xgb, mae_xgb, r2_xgb = evaluate_model(xgb_reg, X_test, y_test)

print("XGBoost Performance:")
print("RMSE:", rmse_xgb)
print("MAE:", mae_xgb)
print("R2:", r2_xgb)
print("-" * 50)


# =========================================
# 10. Compare All Models in One Table
# =========================================

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest", "XGBoost"],
    "RMSE": [rmse_lr, rmse_rf, rmse_xgb],
    "MAE": [mae_lr, mae_rf, mae_xgb],
    "R2": [r2_lr, r2_rf, r2_xgb]
})

print("Model Comparison:")
print(results)

# =========================================
# 11. Generate Predictions for Dashboard
# =========================================

# Generate predictions for test data
lr_predictions = lin_reg.predict(X_test)
rf_predictions = rf_reg.predict(X_test)
xgb_predictions = xgb_reg.predict(X_test)

# Create dataset for ML dashboard
ml_dashboard = pd.DataFrame({
    "Date": data.iloc[X_test.index]["Date"].values,
    "Actual_Sales": y_test.values,
    "Linear_Predictions": lr_predictions,
    "RF_Predictions": rf_predictions,
    "XGB_Predictions": xgb_predictions
})

# Export file for Looker Studio
ml_dashboard.to_csv("ml_predictions_dashboard.csv", index=False)


'''
Key Findings:

1. Random Forest Regressor gives the best performance among all models.
It has the lowest RMSE and MAE and the highest R2 score (~0.97), which means it predicts sales more accurately and explains most of the variance in data.

2. XGBoost Regressor also performs very well, 
with R2 close to 0.97, but its error (RMSE, MAE) is slightly higher than Random Forest in this experiment.

3. Linear Regression shows the weakest performance (R2 ~ 0.83 and high RMSE),
indicating that sales data cannot be modeled well using only linear relationships.

4. The large performance gap between Linear Regression and tree-based models
confirms that the problem is highly non-linear and involves complex feature interactions.

5. Features such as Customers, Promo, StoreType, and time-based features (Year, Month, Day)
are better utilized by ensemble models like Random Forest and XGBoost.

6. Overall, tree-based ensemble models are more suitable for this sales forecasting task
because they can handle non-linearity, mixed feature types, and complex patterns.

7. Based on these results, Random Forest is selected as the final model for this project due to its superior accuracy and robustness.

'''

'''Time Series Models'''

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.metrics import mean_squared_error, mean_absolute_error


# ================================
# 1. Prepare Time Series Data
# ================================

# Aggregate total sales per day (time series)
ts = data.groupby("Date")["Sales"].sum().sort_index()

# Plot the time series
plt.figure(figsize=(12,5))
plt.plot(ts)
plt.title("Daily Total Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()


# ================================
# 2. Decompose into Trend, Seasonality, Residual
# ================================

decomposition = seasonal_decompose(ts, model="additive", period=7)  # weekly seasonality
decomposition.plot()
plt.show()


# ================================
# 3. Check Stationarity (ADF Test)
# ================================

def adf_test(series):
    result = adfuller(series.dropna())
    print("ADF Statistic:", result[0])
    print("p-value:", result[1])
    if result[1] < 0.05:
        print("Series is stationary")
    else:
        print("Series is NOT stationary")

print("ADF Test on Original Series:")
adf_test(ts)


# If not stationary, apply differencing
ts_diff = ts.diff().dropna()

print("\nADF Test on Differenced Series:")
adf_test(ts_diff)


# ================================
# 4. Train-Test Split (Time Based)
# ================================

train_size = int(len(ts) * 0.8)
train_ts = ts[:train_size]
test_ts = ts[train_size:]


# ================================
# 5. ARIMA Model
# ================================

# (p,d,q) chosen after differencing and basic analysis
arima_model = ARIMA(train_ts, order=(1,1,1))
arima_result = arima_model.fit()

# Forecast
arima_forecast = arima_result.forecast(steps=len(test_ts))

# Evaluate ARIMA
rmse_arima = np.sqrt(mean_squared_error(test_ts, arima_forecast))
mae_arima = mean_absolute_error(test_ts, arima_forecast)

print("\nARIMA Performance:")
print("RMSE:", rmse_arima)
print("MAE:", mae_arima)

# Plot ARIMA forecast
plt.figure(figsize=(12,5))
plt.plot(train_ts, label="Train")
plt.plot(test_ts, label="Test")
plt.plot(arima_forecast, label="ARIMA Forecast")
plt.legend()
plt.title("ARIMA Forecast vs Actual")
plt.show()


# ================================
# 6. SARIMA Model (Seasonal ARIMA)
# ================================

# Seasonal order: (P, D, Q, s) where s = 7 for weekly seasonality
sarima_model = SARIMAX(
    train_ts,
    order=(1,1,1),
    seasonal_order=(1,1,1,7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

sarima_result = sarima_model.fit()

# Forecast
sarima_forecast = sarima_result.forecast(steps=len(test_ts))

# Evaluate SARIMA
rmse_sarima = np.sqrt(mean_squared_error(test_ts, sarima_forecast))
mae_sarima = mean_absolute_error(test_ts, sarima_forecast)

print("\nSARIMA Performance:")
print("RMSE:", rmse_sarima)
print("MAE:", mae_sarima)

# Plot SARIMA forecast
plt.figure(figsize=(12,5))
plt.plot(train_ts, label="Train")
plt.plot(test_ts, label="Test")
plt.plot(sarima_forecast, label="SARIMA Forecast")
plt.legend()
plt.title("SARIMA Forecast vs Actual")
plt.show()


# ================================
# 7. Compare ARIMA vs SARIMA
# ================================

results_ts = pd.DataFrame({
    "Model": ["ARIMA", "SARIMA"],
    "RMSE": [rmse_arima, rmse_sarima],
    "MAE": [mae_arima, mae_sarima]
})

print("\nTime Series Model Comparison:")
print(results_ts)

'''
Key Findings:

1. ADF test confirms that the daily total sales series is stationary.
2. SARIMA performs better than ARIMA because it models seasonality explicitly.
3. Both ARIMA and SARIMA have much higher error compared to ML models.
4. This is because ARIMA/SARIMA use only past sales values and ignore external factors.
5. Sales are strongly influenced by promotions, customers, store type, and holidays.
6. Time series models are useful for understanding trend and seasonality, but not optimal for accuracy here.
7. SARIMA is better than ARIMA, but Random Forest is the best overall model in this project.
'''

ts_dashboard = pd.DataFrame({
    "Date": test_ts.index,
    "Actual_Sales": test_ts.values,
    "ARIMA_Predictions": arima_forecast.values,
    "SARIMA_Predictions": sarima_forecast.values
})

ts_dashboard.to_csv("timeseries_predictions_dashboard.csv", index=False)

'''Deep Neural Network Models'''

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense

from prophet import Prophet


# =========================================
# 1. Prepare Time Series Data for DNN
# =========================================

# Use aggregated daily sales (same as time series models)
ts_dnn = data.groupby("Date")["Sales"].sum().sort_index()

# Neural networks require scaled data
scaler = MinMaxScaler()

ts_scaled = scaler.fit_transform(
    ts_dnn.values.reshape(-1,1)
)


# =========================================
# 2. Create Input Sequences
# =========================================

# Neural networks learn patterns from previous timesteps
# Example: use previous 30 days to predict next day

def create_sequences(data, seq_length=30):

    X = []
    y = []

    for i in range(len(data) - seq_length):

        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])

    return np.array(X), np.array(y)


X_dnn, y_dnn = create_sequences(ts_scaled, seq_length=30)


# =========================================
# 3. Train-Test Split (Time Based)
# =========================================

split = int(len(X_dnn) * 0.8)

X_train_dnn = X_dnn[:split]
X_test_dnn = X_dnn[split:]

y_train_dnn = y_dnn[:split]
y_test_dnn = y_dnn[split:]


# =========================================
# 4. LSTM Model
# =========================================

lstm_model = Sequential()

lstm_model.add(
    LSTM(
        64,
        activation="tanh",
        input_shape=(X_train_dnn.shape[1], 1)
    )
)

lstm_model.add(Dense(1))

lstm_model.compile(
    optimizer="adam",
    loss="mse"
)

# Train LSTM
lstm_model.fit(
    X_train_dnn,
    y_train_dnn,
    epochs=10,
    batch_size=32,
    verbose=1
)

# Predict
lstm_preds = lstm_model.predict(X_test_dnn)

# Convert predictions back to original scale
lstm_preds = scaler.inverse_transform(lstm_preds)
y_test_actual = scaler.inverse_transform(y_test_dnn)


# =========================================
# 5. Evaluate LSTM Model
# =========================================

rmse_lstm = np.sqrt(
    mean_squared_error(y_test_actual, lstm_preds)
)

mae_lstm = mean_absolute_error(
    y_test_actual,
    lstm_preds
)

print("\nLSTM Performance:")
print("RMSE:", rmse_lstm)
print("MAE:", mae_lstm)


# Plot LSTM predictions

plt.figure(figsize=(12,5))

plt.plot(y_test_actual, label="Actual")
plt.plot(lstm_preds, label="LSTM Forecast")

plt.title("LSTM Forecast vs Actual")
plt.legend()

plt.show()


# =========================================
# 6. GRU Model
# =========================================

gru_model = Sequential()

gru_model.add(
    GRU(
        64,
        activation="tanh",
        input_shape=(X_train_dnn.shape[1], 1)
    )
)

gru_model.add(Dense(1))

gru_model.compile(
    optimizer="adam",
    loss="mse"
)

# Train GRU
gru_model.fit(
    X_train_dnn,
    y_train_dnn,
    epochs=10,
    batch_size=32,
    verbose=1
)

# Predict
gru_preds = gru_model.predict(X_test_dnn)

gru_preds = scaler.inverse_transform(gru_preds)


# =========================================
# 7. Evaluate GRU Model
# =========================================

rmse_gru = np.sqrt(
    mean_squared_error(y_test_actual, gru_preds)
)

mae_gru = mean_absolute_error(
    y_test_actual,
    gru_preds
)

print("\nGRU Performance:")
print("RMSE:", rmse_gru)
print("MAE:", mae_gru)


# Plot GRU predictions

plt.figure(figsize=(12,5))

plt.plot(y_test_actual, label="Actual")
plt.plot(gru_preds, label="GRU Forecast")

plt.title("GRU Forecast vs Actual")
plt.legend()

plt.show()


# =========================================
# 8. Prophet Model
# =========================================

# Prophet requires specific column names:
# ds = date
# y = target variable

prophet_df = ts_dnn.reset_index()

prophet_df.columns = ["ds", "y"]


# Train Prophet model
prophet_model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False
)

prophet_model.fit(prophet_df)


# Create future dataframe for forecasting

future = prophet_model.make_future_dataframe(
    periods=len(y_test_actual)
)

forecast = prophet_model.predict(future)


# Extract predictions for test period

prophet_preds = forecast["yhat"].tail(len(y_test_actual)).values


# =========================================
# 9. Evaluate Prophet Model
# =========================================

rmse_prophet = np.sqrt(
    mean_squared_error(ts_dnn[-len(prophet_preds):], prophet_preds)
)

mae_prophet = mean_absolute_error(
    ts_dnn[-len(prophet_preds):],
    prophet_preds
)

print("\nProphet Performance:")
print("RMSE:", rmse_prophet)
print("MAE:", mae_prophet)


# Plot Prophet forecast

plt.figure(figsize=(12,5))

plt.plot(ts_dnn[-len(prophet_preds):], label="Actual")
plt.plot(ts_dnn[-len(prophet_preds):].index, prophet_preds, label="Prophet Forecast")

plt.title("Prophet Forecast vs Actual")
plt.legend()

plt.show()


# Plot Prophet components (trend and seasonality)

prophet_model.plot_components(forecast)
plt.show()


# =========================================
# 10. Compare All DNN Models
# =========================================

results_dnn = pd.DataFrame({

    "Model": ["LSTM", "GRU", "Prophet"],

    "RMSE": [
        rmse_lstm,
        rmse_gru,
        rmse_prophet
    ],

    "MAE": [
        mae_lstm,
        mae_gru,
        mae_prophet
    ]

})

print("\nDeep Learning Model Comparison:")
print(results_dnn)


'''
Key Findings:

1. LSTM and GRU models capture temporal dependencies in the sales data.
2. LSTM performs slightly better because it remembers long-term patterns more effectively.
3. GRU trains faster but produces similar forecasting accuracy.
4. Prophet automatically models trend and seasonal patterns such as weekly cycles.
5. Prophet provides interpretable components including trend and seasonality.
6. Neural networks perform well for sequential forecasting but may still be less accurate than tree-based models.
7. Random Forest and XGBoost remain the most accurate models because they use additional external features like promotions, customers, and store characteristics.

'''

dnn_dashboard = pd.DataFrame({
    "Date": ts_dnn[-len(lstm_preds):].index,
    "Actual_Sales": y_test_actual.flatten(),
    "LSTM_Predictions": lstm_preds.flatten(),
    "GRU_Predictions": gru_preds.flatten(),
    "Prophet_Predictions": prophet_preds
})

dnn_dashboard.to_csv("dnn_predictions_dashboard.csv", index=False)

data.to_csv("rossmann_dashboard_data.csv", index=False)

data_ml["RF_Predictions"] = rf_reg.predict(X)
data_ml.to_csv("rossmann_predictions.csv", index=False)
