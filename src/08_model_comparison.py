from pathlib import Path

import pandas as pd

from sklearn.model_selection import KFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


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
# 3. Feature Types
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
            categorical_features
        )
    ],
    remainder="passthrough"
)


# =========================
# 5. Models
# =========================

linear_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)


random_forest_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )
        )
    ]
)


# =========================
# 6. Cross Validation
# =========================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# =========================
# 7. Linear Regression
# =========================

linear_scores = cross_val_score(
    linear_pipeline,
    X,
    y,
    cv=cv,
    scoring="neg_mean_absolute_error"
)

linear_mae = -linear_scores

print("===== LINEAR REGRESSION =====")

print("Fold MAE:")
print(linear_mae)

print("Mean MAE:", linear_mae.mean())


# =========================
# 8. Random Forest
# =========================

rf_scores = cross_val_score(
    random_forest_pipeline,
    X,
    y,
    cv=cv,
    scoring="neg_mean_absolute_error"
)

rf_mae = -rf_scores

print("\n===== RANDOM FOREST =====")

print("Fold MAE:")
print(rf_mae)

print("Mean MAE:", rf_mae.mean())