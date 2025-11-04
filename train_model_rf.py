import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import warnings
warnings.filterwarnings("ignore")

# ======================================================
# 1️ Load Datasets
# ======================================================
crop_df = pd.read_csv("crop_yield.csv")
soil_df = pd.read_csv("state_soil_data.csv")
weather_df = pd.read_csv("state_weather_data_1997_2020.csv")

print("✅ Files loaded successfully")
print("Crop:", crop_df.shape)
print("Soil:", soil_df.shape)
print("Weather:", weather_df.shape)

# ======================================================
# 2️ Filter for Rice Crop
# ======================================================
crop_name = "rice"
crop_df = crop_df[crop_df["crop"].str.lower() == crop_name]

# ======================================================
# 3️ Merge datasets
# ======================================================
merged_df = crop_df.merge(soil_df, on="state", how="left")
merged_df = merged_df.merge(weather_df, on=["state", "year"], how="left")
print("✅ Merged dataset:", merged_df.shape)

# ======================================================
# 4️ Handle Missing Values
# ======================================================
merged_df.fillna(merged_df.median(numeric_only=True), inplace=True)
merged_df.fillna(method="ffill", inplace=True)
merged_df.fillna(method="bfill", inplace=True)

# ======================================================
# 5️ Feature Engineering
# ======================================================
merged_df["fertilizer_per_area"] = merged_df["fertilizer"] / (merged_df["area"] + 1e-6)
merged_df["pesticide_per_area"] = merged_df["pesticide"] / (merged_df["area"] + 1e-6)
merged_df["rain_temp_ratio"] = merged_df["total_rainfall_mm"] / (merged_df["avg_temp_c"] + 1)
merged_df["fert_rain_interaction"] = merged_df["fertilizer"] * merged_df["total_rainfall_mm"]
merged_df["temp_humidity_index"] = merged_df["avg_temp_c"] * merged_df["avg_humidity_percent"]

# Derived features
merged_df["npk_ratio"] = merged_df["N"] / (merged_df["P"] + merged_df["K"] + 1)
merged_df["rainfall_log"] = np.log1p(merged_df["total_rainfall_mm"])
merged_df["fertilizer_log"] = np.log1p(merged_df["fertilizer"])

# ======================================================
# 6️ Define features and target
# ======================================================
target = "yield"
merged_df = merged_df.dropna(subset=[target])
merged_df = pd.get_dummies(merged_df, columns=["season"], drop_first=True)

drop_cols = ["crop", "state", "year", "production"]
final_features = [col for col in merged_df.columns if col not in drop_cols + [target]]
X = merged_df[final_features]
y = merged_df[target]

print("✅ Features selected:", len(final_features))

# ======================================================
# 7️ Outlier Handling
# ======================================================
for col in X.select_dtypes(include=[np.number]).columns:
    X[col] = np.clip(X[col], X[col].quantile(0.01), X[col].quantile(0.99))

# ======================================================
# 8️ Train-test split
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ======================================================
# 9️ Scale numeric features
# ======================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ======================================================
# 10 Random Forest + RandomizedSearchCV
# ======================================================
rf = RandomForestRegressor(random_state=42, n_jobs=-1)

param_dist = {
    "n_estimators": [300, 400, 500, 600],
    "max_depth": [10, 15, 20, 25],
    "min_samples_split": [2, 4, 6, 8],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None]
}

rand_search = RandomizedSearchCV(
    rf,
    param_distributions=param_dist,
    n_iter=30,
    scoring="r2",
    cv=3,
    random_state=42,
    n_jobs=-1,
    verbose=1
)
rand_search.fit(X_train_scaled, y_train)
best_rf = rand_search.best_estimator_

print(f"✅ Best Params: {rand_search.best_params_}")

# ======================================================
# 11 Optional: Blend with Gradient Boosting
# ======================================================
gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42)
voting_model = VotingRegressor([('rf', best_rf), ('gb', gb)])
voting_model.fit(X_train_scaled, y_train)

# ======================================================
# 12 Evaluate
# ======================================================
y_pred = voting_model.predict(X_test_scaled)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
cv_scores = cross_val_score(voting_model, X_train_scaled, y_train, cv=5, scoring='r2')

print(f"\n✅ Final Model Results:")
print(f"R² Score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"CV Mean R²: {cv_scores.mean():.4f}")

# ======================================================
# 1️2 Feature Importance
# ======================================================
importances = best_rf.feature_importances_
indices = np.argsort(importances)[::-1]
print("\n🔥 Top 10 Important Features:")
for i in range(10):
    print(f"{i+1}. {X.columns[indices[i]]}: {importances[indices[i]]:.4f}")

# ======================================================
# 1️4 Save model + metadata
# ======================================================
artifacts = {
    "model": voting_model,
    "scaler": scaler,
    "features": final_features,
    "crop": crop_name
}

with open("agri_model_rice_rf.pkl", "wb") as f:
    pickle.dump(artifacts, f)

print("\n✅ Model saved successfully as agri_model_rice_rf.pkl")
