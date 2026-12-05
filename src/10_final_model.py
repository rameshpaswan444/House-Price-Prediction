from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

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
# 4. Preprocessor
# =========================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            ["Location"]
        )
    ],
    remainder="passthrough"
)


# =========================
# 5. Final Pipeline
# =========================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)


# =========================
# 6. Train
# =========================

pipeline.fit(X_train, y_train)


# =========================
# 7. Test Prediction
# =========================

y_pred = pipeline.predict(X_test)


# =========================
# 8. Evaluation
# =========================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)


print("===== FINAL MODEL =====")

print("Model: Linear Regression")

print("\n===== TEST RESULTS =====")

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R²  :", r2)


# =========================
# 9. Predictions
# =========================

print("\n===== ACTUAL VS PREDICTED =====")

for actual, predicted in zip(y_test, y_pred):
    print(
        f"Actual: {actual:,.0f} | "
        f"Predicted: {predicted:,.0f}"
    )