from pathlib import Path

import pandas as pd

from sklearn.model_selection import GridSearchCV, KFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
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

categorical_features = ["Location"]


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
# 5. Pipeline
# =========================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                random_state=42
            )
        )
    ]
)


# =========================
# 6. Parameter Grid
# =========================

param_grid = {
    "model__n_estimators": [50, 100, 200],
    "model__max_depth": [None, 3, 5, 10],
    "model__min_samples_split": [2, 4],
    "model__min_samples_leaf": [1, 2]
}


# =========================
# 7. Cross Validation
# =========================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# =========================
# 8. Grid Search
# =========================

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="neg_mean_absolute_error",
    n_jobs=-1
)


grid_search.fit(X, y)


# =========================
# 9. Results
# =========================

print("===== BEST PARAMETERS =====")
print(grid_search.best_params_)

print("\n===== BEST CV MAE =====")

best_mae = -grid_search.best_score_

print(best_mae)