"""
train_model.py
Trains a Random Forest regressor on car_data.csv and saves model.pkl
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("car_data.csv")
print(f"Loaded {len(df)} rows")

# Features / target
X = df.drop("price", axis=1)
y = df["price"]

categorical_cols = ["brand", "fuel_type", "transmission"]
numeric_cols = ["year", "km_driven", "owner", "engine_cc", "seats", "mileage"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )),
])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)
print(f"MAE: {mae:,.0f}")
print(f"R² : {r2:.3f}")

# Save model
joblib.dump(model, "model.pkl")
print("✅ Model saved -> model.pkl")