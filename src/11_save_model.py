from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression


# =========================
# 1. Paths
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "house_data.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "house_price_model.joblib"


# =========================
# 2. Load Dataset
# =========================

df = pd.read_csv(DATA_PATH)


# =========================
# 3. Features and Target
# =========================

X = df.drop(columns=["Price"])
y = df["Price"]


# =========================
# 4. Train/Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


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
            ["Location"]
        )
    ],
    remainder="passthrough"
)


# =========================
# 6. Pipeline
# =========================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression())
    ]
)


# =========================
# 7. Train
# =========================

pipeline.fit(X_train, y_train)


# =========================
# 8. Save Model
# =========================

joblib.dump(
    pipeline,
    MODEL_PATH
)


print("Model saved successfully!")
print("Model path:")
print(MODEL_PATH)