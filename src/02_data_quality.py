from pathlib import Path
import pandas as pd

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset path
DATA_PATH = BASE_DIR / "data" / "house_data.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("===== DATASET SHAPE =====")
print(df.shape)

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATE ROWS =====")
print(df.duplicated().sum())

print("\n===== UNIQUE LOCATIONS =====")
print(df["Location"].unique())

print("\n===== NUMERICAL SUMMARY =====")
print(df.describe())