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
# 6. Create Pipeline
# =========================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)


# =========================
# 7. Train Model
# =========================

pipeline.fit(X_train, y_train)


# =========================
# 8. Predictions
# =========================

y_pred = pipeline.predict(X_test)


# =========================
# 9. Evaluation
# =========================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)


print("===== MODEL EVALUATION =====")

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R²  :", r2)


# =========================
# 10. Actual vs Predicted
# =========================

print("\n===== ACTUAL VS PREDICTED =====")

for actual, predicted in zip(y_test, y_pred):
    print(
        f"Actual: {actual:,.0f} | "
        f"Predicted: {predicted:,.0f}"
    )