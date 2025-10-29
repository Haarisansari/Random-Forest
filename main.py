import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import LabelEncoder
from datetime import timedelta

# Load your dataset
os.chdir('C:/Users/haaransari/OneDrive - Deloitte (O365D)/Haaris Documents/Trainings/Random Forest/venv')
print(os.getcwd())
data = pd.read_csv('sales_data.csv', parse_dates=['Date'])
print(data.head())


df = pd.DataFrame(data, columns=["Date", "Store_ID", "SKU_ID", "Sales_Quantity", "Price", "Promotion", "Stock_Level"])

# -------------------------------
# STEP 2: Feature Engineering
# -------------------------------
df.sort_values(by=["Store_ID", "SKU_ID", "Date"], inplace=True)
print(df.head())
# Lag features
df["Sales_lag_1"] = df.groupby(["Store_ID", "SKU_ID"])["Sales_Quantity"].shift(1)
df["Sales_lag_2"] = df.groupby(["Store_ID", "SKU_ID"])["Sales_Quantity"].shift(2)

# Rolling mean
df["Rolling_mean_4"] = df.groupby(["Store_ID", "SKU_ID"])["Sales_Quantity"].transform(lambda x: x.shift(1).rolling(4).mean())

# Date-based features
df["Week"] = df["Date"].dt.isocalendar().week
df["Month"] = df["Date"].dt.month
df["Day_of_Week"] = df["Date"].dt.dayofweek

# Encode categorical variables
le_store = LabelEncoder()
le_sku = LabelEncoder()
df["Store_ID_enc"] = le_store.fit_transform(df["Store_ID"])
df["SKU_ID_enc"] = le_sku.fit_transform(df["SKU_ID"])

# Drop rows with NaN values from lag features
df.dropna(inplace=True)

# -------------------------------
# STEP 3: Define Features & Target
# -------------------------------
features = ["Store_ID_enc", "SKU_ID_enc", "Sales_lag_1", "Sales_lag_2", "Rolling_mean_4",
            "Price", "Promotion", "Stock_Level", "Week", "Month", "Day_of_Week"]
target = "Sales_Quantity"

# -------------------------------
# STEP 4: Train-Test Split
# -------------------------------
max_date = df["Date"].max()
train = df[df["Date"] < max_date - timedelta(weeks=4)]
test = df[df["Date"] >= max_date - timedelta(weeks=4)]

# -------------------------------
# STEP 5: Train Random Forest Model
# -------------------------------
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(train[features], train[target])

# -------------------------------
# STEP 6: Evaluate Model
# -------------------------------
preds = rf.predict(test[features])
print("Predictions:", preds)   
mae = mean_absolute_error(test[target], preds)
rmse = root_mean_squared_error(test[target], preds)
mape = np.mean(np.abs((test[target] - preds) / test[target])) * 100

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2f}%")

# -------------------------------
# STEP 7: Forecast Next 8 Weeks
# -------------------------------
future_forecasts = []
last_known = df.groupby(["Store_ID", "SKU_ID"]).last().reset_index()

for i in range(1, 9):
    future_date = max_date + timedelta(weeks=i)
    future_week = future_date.isocalendar().week
    future_month = future_date.month
    future_day = future_date.dayofweek

    future_data = last_known.copy()
    future_data["Date"] = future_date
    future_data["Sales_lag_1"] = future_data["Sales_Quantity"]
    future_data["Sales_lag_2"] = future_data["Sales_lag_1"]
    future_data["Rolling_mean_4"] = future_data["Sales_Quantity"]
    future_data["Week"] = future_week
    future_data["Month"] = future_month
    future_data["Day_of_Week"] = future_day

    future_data["Forecasted_Sales"] = rf.predict(future_data[features])
    future_forecasts.append(future_data[["Date", "Store_ID", "SKU_ID", "Forecasted_Sales"]])

forecast_df = pd.concat(future_forecasts)
forecast_df.to_csv("forecasted_sales.csv", index=False)
print("Forecast saved as forecasted_sales.csv")