# train_rice_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import pickle

# ======================================================
# 1️⃣ Load Datasets
# ======================================================
crop_df = pd.read_csv("crop_yield.csv")
soil_df = pd.read_csv("state_soil_data.csv")
weather_df = pd.read_csv("state_weather_data_1997_2020.csv")

print("✅ Files loaded successfully")
print("Crop:", crop_df.shape)
print("Soil:", soil_df.shape)
print("Weather:", weather_df.shape)

# ======================================================
# 2️⃣ Filter for Rice Crop (or change to any crop)
# ======================================================
crop_name = "rice"
crop_df = crop_df[crop_df["crop"].str.lower() == crop_name]

# ======================================================
# 3️⃣ Merge datasets
# ======================================================
merged_df = crop_df.merge(soil_df, on="state", how="left")
merged_df = merged_df.merge(weather_df, on=["state", "year"], how="left")

print("✅ Merged dataset:", merged_df.shape)

# ======================================================
# 4️⃣ Define features and target
# ======================================================
features = [
    "area", "fertilizer", "pesticide",
    "N", "P", "K", "pH",
    "avg_temp_c", "total_rainfall_mm", "avg_humidity_percent",
    "season"
]
target = "yield"

merged_df = merged_df.dropna(subset=[target])

# One-hot encode season
merged_df = pd.get_dummies(merged_df, columns=["season"], drop_first=False)

# Final features after encoding
final_features = [col for col in merged_df.columns if col not in ["crop", "state", "year", target, "production"]]
X = merged_df[final_features]
y = merged_df[target]

print("✅ Features selected:", len(final_features))

# ======================================================
# 5️⃣ Train-test split
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ======================================================
# 6️⃣ Scale numeric features
# ======================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ======================================================
# 7️⃣ Train Linear Regression model
# ======================================================
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# ======================================================
# 8️⃣ Evaluate model
# ======================================================
y_pred = model.predict(X_test_scaled)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"✅ Model trained successfully | R²: {r2:.4f} | RMSE: {rmse:.4f}")

# ======================================================
# 9️⃣ Save model + metadata
# ======================================================
artifacts = {
    "model": model,
    "scaler": scaler,
    "features": final_features,
    "crop": crop_name
}

with open("agri_model_rice_lr.pkl", "wb") as f:
    pickle.dump(artifacts, f)

print("✅ Model saved as agri_model_rice_lr.pkl")