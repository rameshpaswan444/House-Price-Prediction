from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =========================
# 1. Load Dataset
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "house_data.csv"

df = pd.read_csv(DATA_PATH)


# =========================
# 2. Features and Target
# =========================

X = df.drop(columns=["Price"])
y = df["Price"]


# =========================
# 3. Train/Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# 4. Feature Types
# =========================

numerical_features = [
    "Area",
    "Bedrooms",
    "Bathrooms",
    "Age"
]

categorical_features = [
    "Location"
]


# =========================
# 5. Preprocessor
# =========================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# =========================
# 6. Random Forest
# =========================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# =========================
# 7. Pipeline
# =========================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# =========================
# 8. Train
# =========================

pipeline.fit(X_train, y_train)


# =========================
# 9. Predict
# =========================

y_pred = pipeline.predict(X_test)


# =========================
# 10. Evaluation
# =========================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)


print("===== RANDOM FOREST EVALUATION =====")

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R²  :", r2)


# =========================
# 11. Actual vs Predicted
# =========================

print("\n===== ACTUAL VS PREDICTED =====")

for actual, predicted in zip(y_test, y_pred):
    print(
        f"Actual: {actual:,.0f} | "
        f"Predicted: {predicted:,.0f}"
    )