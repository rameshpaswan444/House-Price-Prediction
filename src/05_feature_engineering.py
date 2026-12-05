from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


# =========================
# 1. Load Dataset
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "house_data.csv"

df = pd.read_csv(DATA_PATH)


# =========================
# 2. Separate Features
#    and Target
# =========================

X = df.drop(columns=["Price"])
y = df["Price"]


print("===== FEATURES =====")
print(X.head())

print("\n===== TARGET =====")
print(y.head())


# =========================
# 3. Train/Test Split
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\n===== DATASET SIZES =====")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)


# =========================
# 4. Define Columns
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
# 5. Create Preprocessor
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
# 6. Fit on Training Data
# =========================

X_train_transformed = preprocessor.fit_transform(X_train)

X_test_transformed = preprocessor.transform(X_test)


# =========================
# 7. Display Results
# =========================

print("\n===== TRANSFORMED DATA =====")

print("X_train transformed shape:",
      X_train_transformed.shape)

print("X_test transformed shape:",
      X_test_transformed.shape)

print("\n===== FEATURE NAMES =====")

feature_names = preprocessor.get_feature_names_out()

for name in feature_names:
    print(name)