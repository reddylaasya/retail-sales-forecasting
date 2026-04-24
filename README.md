#  Retail Sales Forecasting

A data-driven machine learning and time-series forecasting project to predict retail sales using real-world data. This project combines exploratory data analysis, classical ML models, time-series techniques, and deep learning approaches.

---

##  Project Overview

This project aims to forecast daily retail sales by analyzing historical data and identifying key patterns such as seasonality, promotions, and customer behavior.

It includes:
- Exploratory Data Analysis (EDA)
- Machine Learning Models
- Time Series Forecasting
- Deep Learning Models
- Dashboard-ready predictions

---

##  Key Features

- Comprehensive EDA with insights on sales trends
- Feature engineering using time-based and categorical data
- Multiple model implementations:
  - Linear Regression
  - Random Forest (Best performing)
  - XGBoost
- Time-series models:
  - ARIMA
  - SARIMA
- Deep learning models:
  - LSTM
  - GRU
  - Prophet
- Exported predictions for visualization dashboards (Looker Studio)

---

##  Key Insights

- Sales are strongly influenced by **customer count and promotions**
- Clear **weekly and yearly seasonality**
- **Random Forest** achieved the best performance (~0.97 R²)
- Time-series models capture trends but lack external feature awareness
- Deep learning models capture temporal patterns but are less effective than ensemble ML models

---

##  Tech Stack

- **Languages:** Python  
- **Libraries:**  
  - Pandas, NumPy  
  - Scikit-learn  
  - XGBoost  
  - Statsmodels  
  - TensorFlow / Keras  
  - Prophet  
  - Matplotlib, Seaborn 
